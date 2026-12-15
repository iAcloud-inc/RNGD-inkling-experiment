from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.kernels.common.activation import sigmoid

from furiosa.kernels.common.contract import fine_grained_fp8_einsum_ve

from furiosa.kernels.common.dynamic_quantization import calculate_qparam, quantize_to_f8_e4

from furiosa.kernels.common.math import binary_mul

from furiosa.kernels.common.mxfp4 import block_scale_from_u8

from furiosa.kernels.common.tensor import typecast

from inkling_kernels.inkling_router import ordered_expert_sum, router_prepacked

@tcl.tensor_operation
def softcap(value, inv_cap, cap):
    bounded = tcl.operation.tanh(tcl.operation.mulf(value, inv_cap))
    return tcl.operation.mulf(bounded, cap)

@tcl.tensor_operation
def ceil_mx_scale(raw):
    bits = tcl.operation.reinterpret_as_int(raw)
    rounded = tcl.operation.addi_sat(bits, 0x007FFFFF)
    exponent = tcl.operation.bit_andi(rounded, 0x7F800000)
    scale = tcl.operation.reinterpret_as_float(exponent)
    return tcl.commit.typecast(tcl.operation.maxf(scale, 2.0**-127), tcl.f32)

def mx_quantize(x, block):
    raw = calculate_qparam(x, [block], 448.0, 0.0, tcl.f32)
    scale = ceil_mx_scale(raw)
    encoded = quantize_to_f8_e4(x, scale)
    return encoded, scale

@tcl.kernel
def mx_swiglu_and_gamma(gate: bf16[T, K, F], up: bf16[T, K, F], scores: f32[T, K]) -> bf16[T, K, F]:
    g: f32[T, K, F] = softcap(gate, 0.25, 4.0)
    u: f32[T, K, F] = softcap(up, 0.04, 25.0)
    p: f32[T, K, F] = sigmoid(gate)
    gp: f32[T, K, F] = binary_mul(g, p)
    raw: f32[T, K, F] = binary_mul(gp, u)
    m: bf16[T, K, F] = binary_mul(raw, scores)
    return m

@tcl.kernel
def gather_mx(
    w: f8_e4[E, R, G, B], e: u8[E, R, G], ids: i32[T, K]
) -> (f8_e4[T, K, R, G, B], bf16[T, K, R, G]):
    values: f8_e4[T, K, R, G, B] = tcl.gather(w, ids, E)
    exponent_bytes: u8[T, K, R, G] = tcl.gather(e, ids, E)
    exponents: i8[T, K, R, G] = tcl.transmute(exponent_bytes, element_type=tcl.i8)
    scale32: f32[T, K, R, G] = block_scale_from_u8(exponents)
    scale: bf16[T, K, R, G] = typecast(scale32, tcl.bf16)
    return values, scale

@tcl.kernel
def mx_decode(
    x: bf16[T, D], router_w: bf16[C,E,U], router_b: f32[E],
    w13: f8_e4[E, F2, Do, B], e13: u8[E, F2, Do],
    w2: f8_e4[E, D, Fo, B], e2: u8[E, D, Fo],
    K: tcl.Axis, F: tcl.Axis,
) -> bf16[T, D]:
    tcl.static_assert(T.size == 1)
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

