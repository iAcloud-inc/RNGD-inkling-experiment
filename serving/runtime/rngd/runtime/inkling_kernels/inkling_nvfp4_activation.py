from __future__ import annotations

import struct

import furiosa.tcl as tcl
from furiosa.kernels.common.math import binary_add, binary_mul, multiply_3, reduce_sum
from furiosa.kernels.common.tensor import table_lookup, typecast

FLOAT_MAX = 3.4028234663852886e38


def float32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def float_bits(value):
    return struct.unpack('<i', struct.pack('<f', value))[0]




_ENCODER_UNIT = [float32(1536.0 / (1.0 + i / 128.0)) for i in range(128)]
_ENCODER_BITS = [float_bits(value) for value in _ENCODER_UNIT]
_DECODER_BITS = [float_bits(1.0 / value) for value in _ENCODER_UNIT]


@tcl.tensor_operation
def bf16_mantissa(bits):
    field = tcl.operation.bit_andi(tcl.operation.shr_logical(bits, 16), 127)
    return tcl.commit.typecast(field, tcl.i16)


@tcl.tensor_operation
def exponent_delta(bits):
    field = tcl.operation.bit_andi(tcl.operation.shr_logical(bits, 23), 255)
    return tcl.operation.subi_sat(127, field)


@tcl.tensor_operation
def encoder_exponent(base, delta):
    adjustment = tcl.operation.shl(delta, 23)
    adjusted = tcl.operation.addi_sat(base, adjustment)
    return tcl.operation.mini(adjusted, 0x7f7fffff)


@tcl.tensor_operation
def decoder_exponent(base, delta):
    adjustment = tcl.operation.shl(delta, 23)
    return tcl.operation.subi_sat(base, adjustment)


@tcl.tensor_operation
def select_small_decoder(ordinary, slow, shifted_bits):
    return tcl.operation.where(shifted_bits < 0x00800000, slow, ordinary)


@tcl.kernel
def row_scales_rne(row_maximum: f32[T]) -> (f32[T], f32[T]):
    Lookup = tcl.Axis(128)
    enc_table: i32[Lookup] = tcl.vector(_ENCODER_BITS)
    dec_table: i32[Lookup] = tcl.vector(_DECODER_BITS)
    bits: i32[T] = tcl.transmute(row_maximum, element_type=tcl.i32)
    index: i16[T] = bf16_mantissa(bits)
    delta: i32[T] = exponent_delta(bits)
    enc_base: i32[T] = table_lookup(index, enc_table)
    dec_base: i32[T] = table_lookup(index, dec_table)
    ebits: i32[T] = encoder_exponent(enc_base, delta)
    dbits: i32[T] = decoder_exponent(dec_base, delta)
    encoder: f32[T] = tcl.transmute(ebits, element_type=tcl.f32)
    decoder_normal: f32[T] = tcl.transmute(dbits, element_type=tcl.f32)
    decoder_small: f32[T] = inverse(encoder)
    decoder: f32[T] = select_small_decoder(decoder_normal, decoder_small, dbits)
    return encoder, decoder


@tcl.tensor_operation
def block_absmax(x, axes):
    magnitude = tcl.operation.absf(x)
    return tcl.operation.reduce(magnitude, axes=axes, op=tcl.Maxf)


@tcl.tensor_operation
def inverse(x):
    ratio = tcl.operation.divf(1.0, x)
    return tcl.operation.minf(ratio, FLOAT_MAX)


@tcl.tensor_operation
def scale_for_limit(block, prefactor):
    scale = tcl.operation.mulf(block, prefactor)
    scale = tcl.operation.minf(scale, 448.0)
    return tcl.commit.typecast(scale, tcl.f8_e4)


@tcl.tensor_operation
def magnitude(x):
    return tcl.operation.absf(x)


@tcl.tensor_operation
def signed_grid(input_bits, positive, negative):
    return tcl.operation.where(input_bits < 0, negative, positive)


@tcl.tensor_operation
def grid_threshold(value, threshold: tcl.constexpr[float], increment: tcl.constexpr[float], tie_up: tcl.constexpr[bool]):
    if tie_up:
        return tcl.operation.where(value >= threshold, increment, 0.0)
    return tcl.operation.where(value > threshold, increment, 0.0)


@tcl.kernel
def e2m1_values(x: f32[T, G, B]) -> f32[T, G, B]:
    absolute: f32[T, G, B] = magnitude(x)
    a: f32[T, G, B] = grid_threshold(absolute, 0.25, 0.5, False)
    b: f32[T, G, B] = grid_threshold(absolute, 0.75, 0.5, True)
    c: f32[T, G, B] = grid_threshold(absolute, 1.25, 0.5, False)
    d: f32[T, G, B] = grid_threshold(absolute, 1.75, 0.5, True)
    e: f32[T, G, B] = grid_threshold(absolute, 2.5, 1.0, False)
    f: f32[T, G, B] = grid_threshold(absolute, 3.5, 1.0, True)
    g: f32[T, G, B] = grid_threshold(absolute, 5.0, 2.0, False)
    ab: f32[T, G, B] = binary_add(a, b)
    cd: f32[T, G, B] = binary_add(c, d)
    ef: f32[T, G, B] = binary_add(e, f)
    abcd: f32[T, G, B] = binary_add(ab, cd)
    efg: f32[T, G, B] = binary_add(ef, g)
    unsigned: f32[T, G, B] = binary_add(abcd, efg)
    negative: f32[T, G, B] = binary_mul(unsigned, -1.0)
    input_bits: i32[T, G, B] = tcl.transmute(x, element_type=tcl.i32)
    output: f32[T, G, B] = signed_grid(input_bits, unsigned, negative)
    return output


@tcl.tensor_operation
def absolute_error(restored, x):
    difference = tcl.operation.subf(restored, x)
    return tcl.operation.absf(difference)


@tcl.kernel
def pairwise_sum16(values: f32[T, G, B]) -> f32[T, G]:
    tcl.static_assert(B.size == 16)
    Pair = tcl.Axis(2)
    Eight = tcl.Axis(8)
    Four = tcl.Axis(4)
    Two = tcl.Axis(2)
    reshape_1: f32[T, G, Eight, Pair] = tcl.reshape(values)
    reduced_1: f32[T, G, Eight] = reduce_sum(reshape_1, [Pair])
    reshape_2: f32[T, G, Four, Pair] = tcl.reshape(reduced_1)
    reduced_2: f32[T, G, Four] = reduce_sum(reshape_2, [Pair])
    reshape_3: f32[T, G, Two, Pair] = tcl.reshape(reduced_2)
    reduced_3: f32[T, G, Two] = reduce_sum(reshape_3, [Pair])
    final: f32[T, G] = reduce_sum(reduced_3, [Two])
    return final


@tcl.tensor_operation
def subtract(x, y):
    return tcl.operation.subf(x, y)


@tcl.tensor_operation
def choose(x, y, error_difference, output_type):
    result = tcl.operation.where(error_difference < 0.0, x, y)
    return tcl.commit.typecast(result, output_type)


@tcl.tensor_operation
def chosen_limit(error_difference):
    return tcl.operation.where(error_difference < 0.0, 4, 6)




_INV_PRODUCT_BITS = [float_bits(1.0 / float32(float32(1.0 / enc) * (1.0 + mant / 8.0)))
                     for enc in _ENCODER_UNIT for mant in range(8)]


@tcl.tensor_operation
def inverse_row_prefix(row_bits):
    row_mantissa = tcl.operation.bit_andi(tcl.operation.shr_logical(row_bits, 16), 127)
    return tcl.operation.shl(row_mantissa, 3)


@tcl.tensor_operation
def inverse_scale_tail(scale_bits):
    return tcl.operation.bit_andi(tcl.operation.shr_logical(scale_bits, 20), 7)


@tcl.tensor_operation
def inverse_table_index(prefix, suffix, axes):
    return tcl.commit.permute(tcl.operation.bit_ori(prefix, suffix), axes)


@tcl.tensor_operation
def inverse_delta(row_delta, scale_delta):
    return tcl.operation.addi_sat(scale_delta, row_delta)


@tcl.tensor_operation
def shifted_inverse_exponent(base, delta):
    exponent = tcl.operation.bit_andi(tcl.operation.shr_logical(base, 23), 255)
    return tcl.operation.addi_sat(exponent, delta)


@tcl.tensor_operation
def inverse_normal_bits(base, exponent):
    mantissa = tcl.operation.bit_andi(base, 0x7fffff)
    clamped = tcl.operation.maxi(tcl.operation.mini(exponent, 254), 1)
    return tcl.operation.bit_ori(mantissa, tcl.operation.shl(clamped, 23))


@tcl.tensor_operation
def select_inverse_subnormal(exponent, ordinary, fallback):
    return tcl.operation.where(exponent < 1, fallback, ordinary)


@tcl.tensor_operation
def saturate_inverse(exponent, inverse):
    return tcl.operation.where(exponent > 254, FLOAT_MAX, inverse)


@tcl.tensor_operation
def select_zero_inverse(scale, selected):
    return tcl.operation.where(scale == 0.0, FLOAT_MAX, selected)


@tcl.kernel
def exact_candidate_inverse(scale: f32[T,G], row_max: f32[T]) -> f32[T,G]:
    Table = tcl.Axis(1024)
    lut: i32[Table] = tcl.vector(_INV_PRODUCT_BITS)
    row_bits: i32[T] = tcl.transmute(row_max,element_type=tcl.i32)
    s_bits: i32[T,G] = tcl.transmute(scale,element_type=tcl.i32)
    prefix: i32[T] = inverse_row_prefix(row_bits)
    suffix: i32[T,G] = inverse_scale_tail(s_bits)
    index32: i32[T,G] = inverse_table_index(prefix,suffix,[T,G])
    index: i16[T,G] = typecast(index32,tcl.i16)
    row_delta: i32[T] = exponent_delta(row_bits)
    scale_delta: i32[T,G] = exponent_delta(s_bits)
    delta: i32[T,G] = inverse_delta(row_delta,scale_delta)
    base: i32[T,G] = table_lookup(index,lut)
    exponent: i32[T,G] = shifted_inverse_exponent(base, delta)
    adjusted: i32[T,G] = inverse_normal_bits(base, exponent)
    ordinary: f32[T,G] = tcl.transmute(adjusted, element_type=tcl.f32)
    encoder, decoder = row_scales_rne(row_max)
    denominator: f32[T,G] = binary_mul(scale, decoder)
    fallback: f32[T,G] = inverse(denominator)
    with_subnormal: f32[T,G] = select_inverse_subnormal(exponent, ordinary, fallback)
    saturated: f32[T,G] = saturate_inverse(exponent, with_subnormal)
    output: f32[T,G] = select_zero_inverse(scale, saturated)
    return output


@tcl.kernel
def candidate_exact(
    x: bf16[T,G,B], block_max: f32[T,G], row_max: f32[T], encoder: f32[T], outer: f32[T],
    limit_inv: tcl.constexpr[float],
) -> (f32[T,G,B],f32[T,G],f32[T,G]):
    row_prefactor: f32[T] = binary_mul(encoder,limit_inv)
    encoded_scale: f8_e4[T,G] = scale_for_limit(block_max,row_prefactor)
    scale: f32[T,G] = typecast(encoded_scale,tcl.f32)
    multiplier: f32[T,G] = exact_candidate_inverse(scale,row_max)
    scaled: f32[T,G,B] = binary_mul(x,multiplier)
    values: f32[T,G,B] = e2m1_values(scaled)
    restored: f32[T,G,B] = multiply_3(values,scale,outer)
    errors: f32[T,G,B] = absolute_error(restored,x)
    error: f32[T,G] = pairwise_sum16(errors)
    return values, scale, error


@tcl.kernel
def fouroversix_tiles_with_amax(x: bf16[T,G,B]) -> (f8_e4[T,G,B],f8_e4[T,G],f32[T],i32[T,G]):
    tcl.static_assert(B.size==16)
    row_max: f32[T] = block_absmax(x,[G,B])
    block_max: f32[T,G] = block_absmax(x,[B])
    encoder, _ = row_scales_rne(row_max)
    outer: f32[T] = binary_mul(row_max,1.0/1536.0)
    values4, scale4, error4 = candidate_exact(x,block_max,row_max,encoder,outer,0.25)
    values6, scale6, error6 = candidate_exact(x,block_max,row_max,encoder,outer,1.0/6.0)
    diff: f32[T,G] = subtract(error4,error6)
    selected: f8_e4[T,G,B] = choose(values4,values6,diff,tcl.f8_e4)
    scale: f8_e4[T,G] = choose(scale4,scale6,diff,tcl.f8_e4)
    limits: i32[T,G] = chosen_limit(diff)
    return selected, scale, row_max, limits
