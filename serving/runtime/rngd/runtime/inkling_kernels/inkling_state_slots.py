from __future__ import annotations

import furiosa.tcl as tcl


@tcl.kernel
def active_states(
    first: tcl.f32[B,D], second: tcl.f32[B,D], third: tcl.f32[B,D], fourth: tcl.f32[B,D],
    partial: tcl.f32[B,D], N: tcl.Axis,
) -> tcl.f32[B,N,D]:
    tcl.static_assert(N.size >= 2)
    tcl.static_assert(N.size <= 5)
    completed = [first, second, third, fourth]
    active = completed[:int(N.size) - 1]
    result: tcl.f32[B,N,D] = tcl.concat([*active, partial], output_axis_at=(N, 1))
    return result
