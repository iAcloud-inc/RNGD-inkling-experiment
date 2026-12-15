from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.kernels.common.math import binary_mul,reduce_sum
from furiosa.kernels.common.tensor import typecast,table_lookup
from furiosa.kernels.common.contract import einsum_dpe_typed
from inkling_tile import gather_expert_grid

@tcl.kernel
def scaled_w13(act:f8_e4[T,G,B],asc:f8_e4[T,G],maximum:f32[T],
               ids:i32[J],w:u8[E,R,G,P],s:f8_e4[E,R,G],w_max:f32[E],rcp:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    decoded,sc=gather_expert_grid(ids,w,s,B,C,Q,True,False)
    sw:bf16[C,Q,R,G,B]=binary_mul(decoded,sc)
    sa:bf16[T,G,B]=binary_mul(act,asc)
    ww:bf16[C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.context(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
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
