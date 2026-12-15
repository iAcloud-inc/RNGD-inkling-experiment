from __future__ import annotations

from math import ldexp

import furiosa.tcl as tcl
from furiosa.kernels.common.math import binary_mul
from furiosa.kernels.common.tensor import table_lookup, typecast

from inkling_kernels.inkling_nvfp4_activation import (
    _ENCODER_UNIT,
    _INV_PRODUCT_BITS,
    block_absmax,
    exponent_delta,
    float32,
    float_bits,
    inverse_delta,
    inverse_row_prefix,
    inverse_scale_tail,
    inverse_table_index,
    row_scales_rne,
    scale_for_limit,
    select_zero_inverse,
)


def _subnormal_lut():
    result = []
    for encoder in _ENCODER_UNIT:
        for mantissa in range(8):
            index = len(result)
            normalized = float32(float32(1.0 / encoder) * (1.0 + mantissa / 8.0))
            base_exponent = _INV_PRODUCT_BITS[index] >> 23
            exp_zero = float_bits(float32(1.0 / ldexp(normalized, base_exponent)))
            exp_minus_one = float_bits(float32(1.0 / ldexp(normalized, base_exponent + 1)))
            carry = exp_minus_one - (exp_zero >> 1)
            assert carry in (0, 1)
            result.append(exp_zero | (carry << 24))
    return result


_SUBNORMAL_BITS = _subnormal_lut()


@tcl.tensor_operation
def _shift_with_overflow(base, delta):
    adjustment = tcl.operation.shl(delta, 23)
    return tcl.operation.mini(tcl.operation.addi_sat(base, adjustment), 0x7F7FFFFF)


@tcl.tensor_operation
def _subnormal_zero(packed):
    return tcl.operation.bit_andi(packed, 0xFFFFFF)


@tcl.tensor_operation
def _subnormal_carry(packed):
    return tcl.operation.shr_logical(packed, 24)


@tcl.tensor_operation
def _subnormal_minus_one(exponent_zero, carry):
    return tcl.operation.addi_sat(tcl.operation.shr_logical(exponent_zero, 1), carry)


@tcl.tensor_operation
def _select_exponent(ordinary, zero, minus_one):
    return tcl.operation.where(ordinary < 0, minus_one, zero)


@tcl.tensor_operation
def _repair_underflow(ordinary, subnormal):
    return tcl.operation.where(ordinary < 0x00800000, subnormal, ordinary)


@tcl.tensor_operation
def _positive_scale_bits(bits):
    return tcl.operation.bit_andi(bits, 0x7FFFFFFF)


@tcl.tensor_operation
def _select_nan_coefficient(positive_scale, subnormal):

    return tcl.operation.where(positive_scale > 0x7F800000, 0x7FC00000, subnormal)


@tcl.kernel
def inverse_from_tables(
    scale: f32[T,G], row_max: f32[T],
) -> f32[T,G]:



    Table = tcl.Axis(1024)
    normal: i32[Table] = tcl.vector(_INV_PRODUCT_BITS)
    subnormal: i32[Table] = tcl.vector(_SUBNORMAL_BITS)
    row_bits: i32[T] = tcl.transmute(row_max, element_type=tcl.i32)
    scale_bits: i32[T,G] = tcl.transmute(scale, element_type=tcl.i32)
    row_prefix: i32[T] = inverse_row_prefix(row_bits)
    scale_tail: i32[T,G] = inverse_scale_tail(scale_bits)
    index_i32: i32[T,G] = inverse_table_index(row_prefix, scale_tail, [T,G])
    index: i16[T,G] = typecast(index_i32, tcl.i16)
    row_delta: i32[T] = exponent_delta(row_bits)
    scale_delta: i32[T,G] = exponent_delta(scale_bits)
    delta: i32[T,G] = inverse_delta(row_delta, scale_delta)
    base: i32[T,G] = table_lookup(index, normal)
    fallback: i32[T,G] = table_lookup(index, subnormal)
    shifted: i32[T,G] = _shift_with_overflow(base, delta)
    under_zero: i32[T,G] = _subnormal_zero(fallback)
    under_carry: i32[T,G] = _subnormal_carry(fallback)
    under_minus_one: i32[T,G] = _subnormal_minus_one(under_zero, under_carry)
    underflow: i32[T,G] = _select_exponent(shifted, under_zero, under_minus_one)
    positive: i32[T,G] = _positive_scale_bits(scale_bits)
    underflow: i32[T,G] = _select_nan_coefficient(positive, underflow)
    corrected: i32[T,G] = _repair_underflow(shifted, underflow)
    reciprocal: f32[T,G] = tcl.transmute(corrected, element_type=tcl.f32)
    output: f32[T,G] = select_zero_inverse(scale, reciprocal)
    return output


@tcl.kernel
def _candidate_scale(
    block_max: f32[T,G], row_max: f32[T], encoder: f32[T], inv: tcl.constexpr[float],
) -> (f32[T,G], f32[T,G]):
    prefactor: f32[T] = binary_mul(encoder, inv)
    encoded: f8_e4[T,G] = scale_for_limit(block_max, prefactor)
    scale: f32[T,G] = typecast(encoded, tcl.f32)
    reciprocal: f32[T,G] = inverse_from_tables(scale, row_max)
    return scale, reciprocal


@tcl.kernel
def prepare_table_quant(
    x: bf16[T,D], G: tcl.Axis, B: tcl.Axis,
) -> (f32[T,G], f32[T,G], f32[T,G], f32[T,G], f32[T]):
    blocked: bf16[T,G,B] = tcl.reshape(x)
    block_max: f32[T,G] = block_absmax(blocked, [B])
    row_max: f32[T] = block_absmax(blocked, [G,B])
    encoder, _ = row_scales_rne(row_max)
    scale4, inv4 = _candidate_scale(block_max, row_max, encoder, 0.25)
    scale6, inv6 = _candidate_scale(block_max, row_max, encoder, 1.0 / 6.0)
    return scale4, inv4, scale6, inv6, row_max
