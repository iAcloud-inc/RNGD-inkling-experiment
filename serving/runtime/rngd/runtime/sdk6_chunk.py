from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.tcl import core

@core.imperative
def _stop(pos:tcl.i32[N])->tcl.i32[N]:
    result: tcl.i32[N] = core.scratchpad()
    for n in range(N):
        v: tcl.i32 = pos[n]
        a: tcl.i32 = v + Width
        result[n] = a // Width
    return result

@core.imperative
def _stop_after(pos:tcl.i32[N], start:tcl.i32[N])->tcl.i32[N]:
    result: tcl.i32[N] = core.scratchpad()
    for n in range(N):
        v: tcl.i32 = pos[n]
        a: tcl.i32 = v + Width
        q: tcl.i32 = a // Width
        start_n: tcl.i32 = start[n]
        result[n] = q - start_n
    return result

@tcl.kernel
def chunk_stop(pos:tcl.Tensor[tcl.i32, []],width:tcl.constexpr[int])->tcl.Tensor[tcl.i32, []]:
    One=tcl.Axis(1)
    values:i32[One]=tcl.reshape(pos)
    result=core.call(_stop,values,Width=width)
    value:tcl.Tensor[tcl.i32, []]=tcl.reshape(result)
    return value

@tcl.kernel
def chunk_stop_after(pos:tcl.Tensor[tcl.i32, []],start:tcl.Tensor[tcl.i32, []],width:tcl.constexpr[int])->tcl.Tensor[tcl.i32, []]:
    One=tcl.Axis(1)
    values:i32[One]=tcl.reshape(pos)
    starts:i32[One]=tcl.reshape(start)
    result=core.call(_stop_after,values,starts,Width=width)
    value:tcl.Tensor[tcl.i32, []]=tcl.reshape(result)
    return value
