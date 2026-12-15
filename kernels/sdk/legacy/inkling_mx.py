"""Reconstructed two-dimensional router for the legacy MXFP8 input contract."""
from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.kernels.common.contract import einsum_dpe_typed, fine_grained_fp8_einsum_ve
from furiosa.kernels.common.tensor import typecast
from inkling_kernels.inkling_router import _route_logits, ordered_expert_sum
from inkling_mx import gather_mx, mx_quantize, swiglu_and_gamma


@tcl.kernel
def mx_decode(
    x: bf16[T, D], router_w: bf16[E,D], router_b: f32[E],
    w13: f8_e4[E, F2, Do, B], e13: u8[E, F2, Do],
    w2: f8_e4[E, D, Fo, B], e2: u8[E, D, Fo],
    K: tcl.Axis, F: tcl.Axis,
) -> bf16[T, D]:
    tcl.static_assert(T.size == 1)
    Pair = tcl.Axis(2)
    logits: f32[T,E] = einsum_dpe_typed(x, router_w, [T,E], tcl.f32)
    scores, expert_ids = _route_logits(logits, router_b, K)
    ids: i32[T, K] = typecast(expert_ids, tcl.i32)
    x_blocks: bf16[T, Do, B] = tcl.reshape(x)
    x8, xs = mx_quantize(x_blocks, B)
    w13sel, s13sel = gather_mx(w13, e13, ids)
    y13: bf16[T, K, F2] = fine_grained_fp8_einsum_ve(w13sel, x8, xs, s13sel, [T, K, F2, Do], [Do])
    paired: bf16[T, K, F, Pair] = tcl.reshape(y13)
    gate: bf16[T, K, F] = tcl.slice(paired, Pair, 0)
    up: bf16[T, K, F] = tcl.slice(paired, Pair, 1)
    middle: bf16[T, K, F] = swiglu_and_gamma(gate, up, scores)
    middle_blocks: bf16[T, K, Fo, B] = tcl.reshape(middle)
    middle8, middle_scale = mx_quantize(middle_blocks, B)
    w2sel, s2sel = gather_mx(w2, e2, ids)
    y2: bf16[T, K, D] = fine_grained_fp8_einsum_ve(w2sel, middle8, middle_scale, s2sel, [T, K, D, Fo], [Fo])
    final: bf16[T, D] = ordered_expert_sum(y2)
    return final
