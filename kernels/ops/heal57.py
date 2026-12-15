from __future__ import annotations

import furiosa.tcl as tcl

@tcl.kernel
def taps(k:bf16[B,H,D],v:bf16[B,H,D],select:i32[L],
         kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]])->bf16[L,H,D]:
    a:bf16[L,H,D]=tcl.gather(k,select,B)
    b:bf16[L,H,D]=tcl.gather(v,select,B)
    kh.copy_(a)
    vh.copy_(b)
    return a

