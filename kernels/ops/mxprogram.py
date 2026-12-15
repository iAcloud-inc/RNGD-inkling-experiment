from __future__ import annotations

from mxlocal import tcl,typecast,router_prepacked,mx_quantize,gather_mx,fine_grained_fp8_einsum_ve,mx_swiglu_and_gamma,ordered_expert_sum

from route import original,compact

@tcl.kernel
def mxfast(
    x: bf16[T, D], router_w: bf16[C,E,U], router_b: f32[E],
    w13: f8_e4[E, F2, Do, B], e13: u8[E, F2, Do],
    w2: f8_e4[E, D, Fo, B], e2: u8[E, D, Fo],
    K: tcl.Axis, F: tcl.Axis,
) -> bf16[T, D]:
    Pair = tcl.Axis(2)
    scores, expert_ids = original(x, router_w, router_b, K)
    ids: i32[T, K] = typecast(expert_ids, tcl.i32)
    x_blocks: bf16[T, Do, B] = tcl.reshape(x)
    x8, xs = mx_quantize(x_blocks, B)
    w13sel, s13sel = gather_mx(w13, e13, ids)
    y13: bf16[T, K, F2] = fine_grained_fp8_einsum_ve(w13sel, x8, xs, s13sel, [T, K, F2, Do], [Do])
    paired: bf16[T, K, F, Pair] = tcl.reshape(y13)
    gate: bf16[T, K, F] = tcl.slice(paired, Pair, 0)
    up: bf16[T, K, F] = tcl.slice(paired, Pair, 1)
    middle: bf16[T, K, F] = mx_swiglu_and_gamma(gate, up, scores)
    middle_blocks: bf16[T, K, Fo, B] = tcl.reshape(middle)
    middle8, middle_scale = mx_quantize(middle_blocks, B)
    w2sel, s2sel = gather_mx(w2, e2, ids)
    y2: bf16[T, K, D] = fine_grained_fp8_einsum_ve(w2sel, middle8, middle_scale, s2sel, [T, K, D, Fo], [Fo])
    final: bf16[T, D] = ordered_expert_sum(y2)
    return final

@tcl.kernel
def mxflat(
    x: bf16[T, D], router_w: bf16[E,D], router_b: f32[E],
    w13: f8_e4[E, F2, Do, B], e13: u8[E, F2, Do],
    w2: f8_e4[E, D, Fo, B], e2: u8[E, D, Fo],
    K: tcl.Axis, F: tcl.Axis,
) -> bf16[T, D]:
    Pair = tcl.Axis(2)
    scores, expert_ids = compact(x, router_w, router_b, K)
    ids: i32[T, K] = typecast(expert_ids, tcl.i32)
    x_blocks: bf16[T, Do, B] = tcl.reshape(x)
    x8, xs = mx_quantize(x_blocks, B)
    w13sel, s13sel = gather_mx(w13, e13, ids)
    y13: bf16[T, K, F2] = fine_grained_fp8_einsum_ve(w13sel, x8, xs, s13sel, [T, K, F2, Do], [Do])
    paired: bf16[T, K, F, Pair] = tcl.reshape(y13)
    gate: bf16[T, K, F] = tcl.slice(paired, Pair, 0)
    up: bf16[T, K, F] = tcl.slice(paired, Pair, 1)
    middle: bf16[T, K, F] = mx_swiglu_and_gamma(gate, up, scores)
    middle_blocks: bf16[T, K, Fo, B] = tcl.reshape(middle)
    middle8, middle_scale = mx_quantize(middle_blocks, B)
    w2sel, s2sel = gather_mx(w2, e2, ids)
    y2: bf16[T, K, D] = fine_grained_fp8_einsum_ve(w2sel, middle8, middle_scale, s2sel, [T, K, D, Fo], [Fo])
    final: bf16[T, D] = ordered_expert_sum(y2)
    return final

@tcl.kernel
def mxraw(
    x: bf16[T, D], router_w: bf16[C,E,U], router_b: f32[E],
    w13: f8_e4[E, F2, Do, B], e13: u8[E, F2, Do],
    w2: f8_e4[E, D, Fo, B], e2: u8[E, D, Fo],
    K: tcl.Axis, F: tcl.Axis,
) -> bf16[T, D]:
    Pair = tcl.Axis(2)
    scores, expert_ids = router_prepacked(x, router_w, router_b, K)
    ids: i32[T, K] = typecast(expert_ids, tcl.i32)
    x_blocks: bf16[T, Do, B] = tcl.reshape(x)
    x8, xs = mx_quantize(x_blocks, B)
    w13sel, s13sel = gather_mx(w13, e13, ids)
    y13: bf16[T, K, F2] = fine_grained_fp8_einsum_ve(w13sel, x8, xs, s13sel, [T, K, F2, Do], [Do])
    paired: bf16[T, K, F, Pair] = tcl.reshape(y13)
    gate: bf16[T, K, F] = tcl.slice(paired, Pair, 0)
    up: bf16[T, K, F] = tcl.slice(paired, Pair, 1)
    middle: bf16[T, K, F] = mx_swiglu_and_gamma(gate, up, scores)
    middle_blocks: bf16[T, K, Fo, B] = tcl.reshape(middle)
    middle8, middle_scale = mx_quantize(middle_blocks, B)
    w2sel, s2sel = gather_mx(w2, e2, ids)
    y2: bf16[T, K, D] = fine_grained_fp8_einsum_ve(w2sel, middle8, middle_scale, s2sel, [T, K, D, Fo], [Fo])
    final: bf16[T, D] = ordered_expert_sum(y2)
    return final

