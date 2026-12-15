from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.kernels.common.math import binary_mul
from furiosa.kernels.common.tensor import typecast,table_lookup
from inkling_tile import read_rows
@tcl.tensor_operation
def block_dot(weight,activation,weight_scale,groups,axes):
    dot=tcl.operation.contract(weight,activation,to=[*axes,groups])
    scaled=tcl.operation.mulf(dot,weight_scale)
    return tcl.commit.permute(tcl.operation.reduce(scaled,axes=[groups],op=tcl.Addf),axes)
@tcl.kernel
def fold_w2(x:f8_e4[T,J,G,B],ac:f8_e4[T,J,G],maximum:f32[T,J],ids:i32[J],w:u8[E,H,G,B,A],s:f8_e4[E,H,G,L],wm:f32[E],wr:f32[E],R:tcl.Axis)->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    weight,weight_scale=read_rows(ids,w,s,C,Q)
    scaled:bf16[T,J,G,B]=binary_mul(x,ac)
    aa:bf16[T,C,Q,G,B]=tcl.reshape(scaled)
    ww:bf16[C,Q,H,G,B,L]=typecast(weight,tcl.bf16)
    hint=tcl.context(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dot:f32[T,C,Q,H,L]=block_dot(ww,aa,weight_scale,G,[T,C,Q,H,L],compiler_hints=hint)
    flat:f32[T,J,R]=tcl.reshape(dot)
    idx:i16[J]=typecast(ids,tcl.i16)
    mx:f32[J]=table_lookup(idx,wm)
    rec:f32[J]=table_lookup(idx,wr)
    outer:f32[T,J]=binary_mul(binary_mul(maximum,mx),rec)
    out:bf16[T,J,R]=binary_mul(flat,outer)
    return out
