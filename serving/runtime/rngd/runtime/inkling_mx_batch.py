from __future__ import annotations

import furiosa.tcl as tcl


@tcl.kernel
def join_mx_octet(
    row0: bf16[U,D], row1: bf16[U,D], row2: bf16[U,D], row3: bf16[U,D],
    row4: bf16[U,D], row5: bf16[U,D], row6: bf16[U,D], row7: bf16[U,D], T: tcl.Axis,
) -> bf16[T,D]:
    output: bf16[T,D] = tcl.concat(
        [row0, row1, row2, row3, row4, row5, row6, row7], output_axis_at=(T, 0),
    )
    return output
