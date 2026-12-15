from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.kernels.common.math import binary_mul,reduce_sum
from furiosa.kernels.common.tensor import typecast,table_lookup
@tcl.tensor_operation
def einsum_dpe_typed(lhs,rhs,target_axes,output_type):
    result=tcl.operation.contract(lhs,rhs,to=target_axes)
    cast=tcl.commit.typecast(result,output_type)
    return tcl.commit.permute(cast,target_axes)

from furiosa.kernels.common.contract import einsum_dpe_table_operation
from furiosa.kernels.common.tensor import fp4_to_fp8_lookup_table

@tcl.kernel
def vendor_dequant_w13(act:f8_e4[T,G,B],asc:f8_e4[T,G],maximum:f32[T],
               ids:i32[J],w:u8[E,R,G,P],s:f8_e4[E,R,G],w_max:f32[E],rcp:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,C,Q]=tcl.reshape(ids)
    weight:f4_e2[E,R,G,B]=tcl.transmute(w,element_type=tcl.f4_e2,output_axis=B)
    packed:f4_e2[Chip,C,Q,R,G,B]=tcl.gather(weight,index,E)
    scale:f8_e4[Chip,C,Q,R,G]=tcl.gather(s,index,E)
    lut=fp4_to_fp8_lookup_table()
    adaptive=tcl.compiler_hints(layout={tcl.Chip:Chip},population_mode=['from_output','from_input(0)'])
    sw:bf16[Chip,C,Q,R,G,B]=einsum_dpe_table_operation(packed,scale,lut,[Chip,C,Q,R,G,B],compiler_hints=adaptive)
    sa:bf16[T,G,B]=binary_mul(act,asc)
    ww:bf16[C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,aa,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[J]=typecast(ids,tcl.i16)
    wm:f32[J]=table_lookup(idx,w_max)
    reciprocal:f32[J]=table_lookup(idx,rcp)
    product:f32[T,J]=binary_mul(maximum,wm)
    outer:f32[T,J]=binary_mul(product,reciprocal)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result



@tcl.kernel
def vendor_independent(act:f8_e4[T,J,G,B],asc:f8_e4[T,J,G],maximum:f32[T,J],
               ids:i32[J],w:u8[E,R,G,P],s:f8_e4[E,R,G],w_max:f32[E],rcp:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,C,Q]=tcl.reshape(ids)
    weight:f4_e2[E,R,G,B]=tcl.transmute(w,element_type=tcl.f4_e2,output_axis=B)
    packed:f4_e2[Chip,C,Q,R,G,B]=tcl.gather(weight,index,E)
    scale:f8_e4[Chip,C,Q,R,G]=tcl.gather(s,index,E)
    lut=fp4_to_fp8_lookup_table()
    adaptive=tcl.compiler_hints(layout={tcl.Chip:Chip},population_mode=['from_output','from_input(0)'])
    sw:bf16[Chip,C,Q,R,G,B]=einsum_dpe_table_operation(packed,scale,lut,[Chip,C,Q,R,G,B],compiler_hints=adaptive)
    sa:bf16[T,J,G,B]=binary_mul(act,asc)
    ww:bf16[C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,aa,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[J]=typecast(ids,tcl.i16)
    wm:f32[J]=table_lookup(idx,w_max)
    reciprocal:f32[J]=table_lookup(idx,rcp)
    product:f32[T,J]=binary_mul(maximum,wm)
    outer:f32[T,J]=binary_mul(product,reciprocal)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result
