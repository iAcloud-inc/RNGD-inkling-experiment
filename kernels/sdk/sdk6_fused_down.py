from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.kernels.common.math import binary_mul, reduce_sum
from furiosa.kernels.common.tensor import typecast, table_lookup, fp4_to_fp8_lookup_table
from furiosa.kernels.common.contract import einsum_dpe_table_operation
from sdk6_fused_projection import einsum_dpe_typed
from quant_split import finish_quant

@tcl.kernel
def fused_down(x:bf16[J,D], s4:f32[J,G], i4:f32[J,G], s6:f32[J,G], i6:f32[J,G], maximum:f32[J],
               ids:i32[J], bank:u8[E,R,G,P], scale:f8_e4[E,R,G], wmax:f32[E], reciprocal:f32[E],
               T:tcl.Axis, B:tcl.Axis)->bf16[T,J,R]:
    Chip=tcl.Axis(1)
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(1)
    Inner=tcl.Axis(G.size*B.size)
    index:i32[Chip,C,Q]=tcl.reshape(ids)
    packed:f4_e2[E,R,G,B]=tcl.transmute(bank,element_type=tcl.f4_e2,output_axis=B)
    selected:f4_e2[Chip,C,Q,R,G,B]=tcl.gather(packed,index,E)
    chosen_scale:f8_e4[Chip,C,Q,R,G]=tcl.gather(scale,index,E)
    lut=fp4_to_fp8_lookup_table()
    adaptive=tcl.compiler_hints(layout={tcl.Chip:Chip},population_mode=['from_output','from_input(0)'])
    w:bf16[Chip,C,Q,R,G,B]=einsum_dpe_table_operation(selected,chosen_scale,lut,[Chip,C,Q,R,G,B],compiler_hints=adaptive)
    act,asc=finish_quant(x,s4,i4,s6,i6,maximum,B)
    xs:bf16[J,G,B]=binary_mul(act,asc)
    ww:bf16[C,Q,R,Outer,Inner]=tcl.reshape(w)
    xx:bf16[T,C,Q,Outer,Inner]=tcl.reshape(xs)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,xx,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    value:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(value)
    idx:i16[J]=typecast(ids,tcl.i16)
    wm:f32[J]=table_lookup(idx,wmax)
    inv:f32[J]=table_lookup(idx,reciprocal)
    product:f32[J]=binary_mul(maximum,wm)
    outer:f32[J]=binary_mul(product,inv)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result
