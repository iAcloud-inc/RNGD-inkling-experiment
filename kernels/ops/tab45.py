from __future__ import annotations

import furiosa.tcl as tcl

@tcl.kernel
def tabmap(pages:i32[Blocks,Sub],sel:i32[R],One:tcl.Axis)->i32[Blocks,Sub]:
    table:i32[R,One]=tcl.reshape(pages)
    mapped:i32[R,One]=tcl.gather(table,sel,R)
    out:i32[Blocks,Sub]=tcl.reshape(mapped)
    return out

@tcl.kernel
def tabvec(pages:i32[Blocks,Sub],sel:i32[S],One:tcl.Axis,R:tcl.Axis)->i32[Blocks,Sub]:
    table:i32[R,One]=tcl.reshape(pages)
    mapped:i32[S,One]=tcl.gather(table,sel,R)
    out:i32[Blocks,Sub]=tcl.reshape(mapped)
    return out

