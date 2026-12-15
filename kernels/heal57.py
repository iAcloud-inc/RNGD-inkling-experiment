from __future__ import annotations
from graph import compile,tcl,sys
@tcl.kernel
def taps(k:bf16[B,H,D],v:bf16[B,H,D],select:i32[L],
         kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]])->bf16[L,H,D]:
    a:bf16[L,H,D]=tcl.gather(k,select,B)
    b:bf16[L,H,D]=tcl.gather(v,select,B)
    kh.copy_(a)
    vh.copy_(b)
    return a
if __name__=='__main__':
    for tag in sys.argv[1:]:
        compile(tag,taps,dict(B=int(tag.split('_')[1]),H=8,D=128,L=4),{},'std')


