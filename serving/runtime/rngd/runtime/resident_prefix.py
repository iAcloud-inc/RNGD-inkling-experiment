from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.kernels.common.tensor import broadcast_to


def copy_prefix_span(source, left, right):
    """Fill a contiguous lane span using disjoint copies on the current stream."""
    for original, target in zip(source, (left, right), strict=True):
        target[0].copy_(original, non_blocking=True)
        filled = 1
        while filled < len(target):
            size = min(filled, len(target) - filled)
            target[filled:filled + size].copy_(target[:size], non_blocking=True)
            filled += size


@tcl.kernel
def fork_resident_ring(
    prefix_keys: bf16[S, H, D], prefix_values: bf16[S, H, D], zero: tcl.Tensor[tcl.i16, []], L: tcl.Axis,
) -> (bf16[L, S, H, D], bf16[L, S, H, D]):
    key_bits: i16[S, H, D] = tcl.transmute(prefix_keys, element_type=tcl.i16)
    value_bits: i16[S, H, D] = tcl.transmute(prefix_values, element_type=tcl.i16)
    key_view: i16[L, S, H, D] = broadcast_to(key_bits, [L, S, H, D])
    value_view: i16[L, S, H, D] = broadcast_to(value_bits, [L, S, H, D])

    key_rows: i16[L, S, H, D] = _copy_bits(key_view, zero)
    value_rows: i16[L, S, H, D] = _copy_bits(value_view, zero)
    keys: bf16[L, S, H, D] = tcl.transmute(key_rows, element_type=tcl.bf16)
    values: bf16[L, S, H, D] = tcl.transmute(value_rows, element_type=tcl.bf16)
    return keys, values


@tcl.tensor_operation
def _copy_bits(bits, zero):
    return tcl.operation.bit_xori(bits, zero)
