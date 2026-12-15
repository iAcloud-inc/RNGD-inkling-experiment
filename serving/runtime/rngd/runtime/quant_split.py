from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.kernels.common.math import binary_mul, multiply_3
from furiosa.kernels.common.tensor import typecast
from inkling_tile import tree_grid_values
from inkling_kernels.inkling_nvfp4_activation import (
    absolute_error, block_absmax, choose, exact_candidate_inverse, pairwise_sum16,
    row_scales_rne, scale_for_limit, subtract,
)


@tcl.kernel
def prepare_amax(
    x: bf16[T,D], G: tcl.Axis, B: tcl.Axis,
) -> (f32[T,G], f32[T], f32[T]):
    blocked: bf16[T,G,B] = tcl.reshape(x)
    row_max: f32[T] = block_absmax(blocked,[G,B])
    block_max: f32[T,G] = block_absmax(blocked,[B])
    encoder, _ = row_scales_rne(row_max)
    return block_max, row_max, encoder


@tcl.kernel
def prepare_exact_scale(
    block_max: f32[T,G], row_max: f32[T], encoder: f32[T], inv: tcl.constexpr[float],
) -> (f32[T,G], f32[T,G]):
    prefactor: f32[T] = binary_mul(encoder, inv)
    small_scale: f8_e4[T,G] = scale_for_limit(block_max, prefactor)
    scale: f32[T,G] = typecast(small_scale, tcl.f32)
    reciprocal: f32[T,G] = exact_candidate_inverse(scale, row_max)
    return scale, reciprocal


@tcl.kernel
def eval_scale_candidate(
    x: bf16[T,G,B], scale: f32[T,G], coefficient: f32[T,G], outer: f32[T],
) -> (f32[T,G,B],f32[T,G]):
    scaled: f32[T,G,B] = binary_mul(x, coefficient)
    q = tree_grid_values(scaled, False)
    restored: f32[T,G,B] = multiply_3(q, scale, outer)
    error: f32[T,G,B] = absolute_error(restored, x)
    return q, pairwise_sum16(error)


@tcl.kernel
def finish_quant(
    x: bf16[T,D], scale4: f32[T,G], inv4: f32[T,G],
    scale6: f32[T,G], inv6: f32[T,G], row_max: f32[T], B: tcl.Axis,
) -> (f8_e4[T,G,B], f8_e4[T,G]):
    blocked: bf16[T,G,B] = tcl.reshape(x)
    outer: f32[T] = binary_mul(row_max, 1.0/1536.0)
    q4,e4 = eval_scale_candidate(blocked, scale4, inv4, outer)
    q6,e6 = eval_scale_candidate(blocked, scale6, inv6, outer)
    diff: f32[T,G] = subtract(e4,e6)
    values: f8_e4[T,G,B] = choose(q4,q6,diff,tcl.f8_e4)
    scales: f8_e4[T,G] = choose(scale4,scale6,diff,tcl.f8_e4)
    return values, scales
