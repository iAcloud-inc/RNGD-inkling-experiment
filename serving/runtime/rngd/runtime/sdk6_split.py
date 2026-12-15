from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.kernels.common.tensor import typecast
from inkling_kernels.inkling_router import router_prepacked

@tcl.kernel
def route_only(x:bf16[T,D],w:bf16[C,E,U],bias:f32[E],K:tcl.Axis)->(f32[T,K],i32[K]):
    scores,ids=router_prepacked(x,w,bias,K)
    flat:i16[K]=tcl.reshape(ids)
    return scores,typecast(flat,tcl.i32)
