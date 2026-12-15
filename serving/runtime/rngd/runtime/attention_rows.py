from __future__ import annotations
import furiosa.tcl as tcl


@tcl.kernel
def join_eight_attention_blocks(
    a: bf16[L,D], b: bf16[L,D], c: bf16[L,D], d: bf16[L,D],
    e: bf16[L,D], f: bf16[L,D], g: bf16[L,D], h: bf16[L,D], Total: tcl.Axis,
) -> bf16[Total,D]:
    tcl.static_assert(Total.size == 8 * L.size)
    return tcl.concat([a, b, c, d, e, f, g, h], output_axis_at=(Total, 0))


def join_attention_rows(capture, rows, join_remainder):
    blocks = list(rows)
    while len(blocks) >= 8:
        merged = []
        for start in range(0, len(blocks), 8):
            group = blocks[start:start + 8]
            if len(group) != 8 or any(row.shape != group[0].shape for row in group):
                merged.extend(group)
                continue
            length, features = group[0].shape
            output, = capture.run("join_eight_attention_blocks", join_eight_attention_blocks,
                                  dict(L=length, D=features, Total=8 * length), tuple(group))
            merged.append(output)
        if len(merged) == len(blocks):
            break
        blocks = merged
    return join_remainder(blocks)
