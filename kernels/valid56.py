from __future__ import annotations
from graph import compile,tcl,sys
from decoder_state import _causal_conv_rows
@tcl.kernel
def valid_conv(x:bf16[B,D], history:tcl.MutTensor[tcl.bf16,[H,D]], selected:i32[H])->bf16[B,H,D]:
    Rows=tcl.Axis(H.size+B.size)
    extended:bf16[Rows,D]=tcl.concat([history,x],output_axis_at=(Rows,0))
    offsets:i32[B]=tcl.arange(B)
    taps:i32[H]=tcl.arange(H)
    indices:i32[B,H]=_causal_conv_rows(offsets,taps)
    windows:bf16[B,H,D]=tcl.gather(extended,indices,Rows)
    updated:bf16[H,D]=tcl.gather(extended,selected,Rows)
    history.copy_(updated)
    return windows
if __name__=='__main__':
    for w in sys.argv[1:]:
        compile('valid56_'+w,valid_conv,dict(B=int(w),D=2304,H=3),{},'std')
