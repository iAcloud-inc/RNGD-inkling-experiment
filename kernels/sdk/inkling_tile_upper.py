"""Exact E2M1 lookup and two-cluster expert projections."""
from __future__ import annotations

import struct

import furiosa.tcl as tcl
from furiosa.kernels.common.math import binary_mul
from furiosa.kernels.common.tensor import table_lookup, typecast
from inkling_kernels.inkling_nvfp4_upper import block_grid_dot, unpack_u8

_THRESHOLDS = ((.25, .5, False), (.75, .5, True), (1.25, .5, False),
               (1.75, .5, True), (2.5, 1., False), (3.5, 1., True), (5., 2., False))


def _grid_lookup():
    values = []
    for index in range(256):
        band = (index & 127) >> 1
        bits = ((band + 999) << 20) | (index & 1)
        x = struct.unpack('<f', struct.pack('<I', bits))[0]
        value = sum(inc for point, inc, tie in _THRESHOLDS if x > point or (tie and x == point))
        values.append((-1.0 if index & 128 else 1.0) * value)
    return values


_GRID_LUT = _grid_lookup()

# E4M3 encodings for the positive E2M1 values and their signed variants.
_E2M1_E4M3 = (0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C)
_E2M1_E4M3 = _E2M1_E4M3 + tuple(value | 0x80 for value in _E2M1_E4M3)
_PAIR_RAW = tuple(_E2M1_E4M3[i & 15] | (_E2M1_E4M3[i >> 4] << 8) for i in range(256))
_PAIR_LUT = [value - 65536 if value >= 32768 else value for value in _PAIR_RAW]

@tcl.kernel
def unpack_paired_bytes(packed: u8[R,G,P], B: tcl.Axis) -> f8_e4[R,G,B]:
    Table = tcl.Axis(256)
    lookup: i16[Table] = tcl.vector(_PAIR_LUT)
    raw: f8_e4[R,G,P] = tcl.transmute(packed, element_type=tcl.f8_e4)
    both: i16[R,G,P] = table_lookup(raw, lookup)
    result: f8_e4[R,G,B] = tcl.transmute(both, element_type=tcl.f8_e4, output_axis=B)
    return result


@tcl.tensor_operation
def grid_clear_sign(bits):
    return tcl.operation.bit_andi(bits, 0x7fffffff)


@tcl.tensor_operation
def grid_clear_nan(bits):
    # Match the reference VE comparator behavior for either sign of NaN.
    return tcl.operation.where(bits > 0x7f800000, 0x40000000, bits)


@tcl.tensor_operation
def grid_band(unsigned):
    high = tcl.operation.shr_logical(unsigned, 20)
    moved = tcl.operation.subi_sat(high, 999)
    clamped = tcl.operation.maxi(tcl.operation.mini(moved, 36), 0)
    return tcl.operation.shl(clamped, 1)


@tcl.tensor_operation
def grid_sticky(unsigned):
    lower = tcl.operation.bit_andi(unsigned, (1 << 20) - 1)
    return tcl.operation.mini(lower, 1)


@tcl.tensor_operation
def grid_sign(bits):
    sign = tcl.operation.shr_logical(bits, 31)
    return tcl.operation.shl(sign, 7)


@tcl.tensor_operation
def grid_address(band, sticky, sign):
    merged = tcl.operation.bit_ori(band, sticky)
    tagged = tcl.operation.bit_ori(merged, sign)
    return tcl.commit.typecast(tagged, tcl.i16)


@tcl.kernel
def tree_grid_values(x: f32[T,G,B], native: tcl.constexpr[bool]) -> f32[T,G,B]:
    Table = tcl.Axis(256)
    lookup: f32[Table] = tcl.vector(_GRID_LUT)
    bits: i32[T,G,B] = tcl.transmute(x, element_type=tcl.i32)
    unsigned: i32[T,G,B] = grid_clear_sign(bits)
    clean: i32[T,G,B] = grid_clear_nan(unsigned)
    band: i32[T,G,B] = grid_band(clean)
    sticky: i32[T,G,B] = grid_sticky(clean)
    sign: i32[T,G,B] = grid_sign(bits)
    index: i16[T,G,B] = grid_address(band, sticky, sign)
    result: f32[T,G,B] = table_lookup(index, lookup)
    return result


@tcl.kernel
def gather_expert_grid(
    ids: i32[J], w: u8[E,R,G,P], s: f8_e4[E,R,G],
    B: tcl.Axis, C: tcl.Axis, Q: tcl.Axis,
    paired_lut: tcl.constexpr[bool] = False,
) -> (f8_e4[C,Q,R,G,B], bf16[C,Q,R,G]):
    Flat = tcl.Axis(J.size * R.size)
    per_cluster: i32[C,Q] = tcl.reshape(ids)
    hint = tcl.context(layout={tcl.Cluster: C})
    packed: u8[C,Q,R,G,P] = tcl.gather(w, per_cluster, E, compiler_hints=hint)
    scale: f8_e4[C,Q,R,G] = tcl.gather(s, per_cluster, E, compiler_hints=hint)
    flat: u8[Flat,G,P] = tcl.reshape(packed)
    if paired_lut:
        decoded = unpack_paired_bytes(flat, B)
    else:
        decoded = unpack_u8(flat, B)
    grid: f8_e4[C,Q,R,G,B] = tcl.reshape(decoded)
    return grid, typecast(scale, tcl.bf16)


@tcl.kernel
def project_grid_shared(
    act: f8_e4[T,G,B], act_scale: f8_e4[T,G], maximum: f32[T],
    ids: i32[J], w: u8[E,R,G,P], s: f8_e4[E,R,G], w_amax: f32[E], reciprocal: f32[E],
    paired_lut: tcl.constexpr[bool] = False,
) -> bf16[T,J,R]:
    C = tcl.Axis(2)
    Q = tcl.Axis(J.size.div_exact(2))
    decoded, weight_scales = gather_expert_grid(ids, w, s, B, C, Q, paired_lut)
    activation: bf16[T,G] = typecast(act_scale, tcl.bf16)
    hint = tcl.context(layout={tcl.Cluster: C, tcl.Partitioning: [Q]},
                       heuristic_hint={'broadcast_missing_partitioning_slots': True})
    grid: f32[T,C,Q,R] = block_grid_dot(decoded, act, weight_scales, activation, G, [T,C,Q,R], compiler_hints=hint)
    dots: f32[T,J,R] = tcl.reshape(grid)
    indices: i16[J] = typecast(ids, tcl.i16)
    wmax: f32[J] = table_lookup(indices, w_amax)
    wrcp: f32[J] = table_lookup(indices, reciprocal)
    product: f32[T,J] = binary_mul(maximum, wmax)
    row_scale: f32[T,J] = binary_mul(product, wrcp)
    result: bf16[T,J,R] = binary_mul(dots, row_scale)
    return result


@tcl.kernel
def project_grid_independent(
    act: f8_e4[T,J,G,B], act_scale: f8_e4[T,J,G], maximum: f32[T,J],
    ids: i32[J], w: u8[E,R,G,P], s: f8_e4[E,R,G], w_amax: f32[E], reciprocal: f32[E],
    paired_lut: tcl.constexpr[bool] = False,
) -> bf16[T,J,R]:
    C = tcl.Axis(2)
    Q = tcl.Axis(J.size.div_exact(2))
    decoded, weight_scales = gather_expert_grid(ids, w, s, B, C, Q, paired_lut)
    per_cluster: f8_e4[T,C,Q,G,B] = tcl.reshape(act)
    activation: bf16[T,C,Q,G] = tcl.reshape(typecast(act_scale, tcl.bf16))
    hint = tcl.context(layout={tcl.Cluster: C, tcl.Partitioning: [Q]},
                       heuristic_hint={'broadcast_missing_partitioning_slots': True})
    grid: f32[T,C,Q,R] = block_grid_dot(
        decoded, per_cluster, weight_scales, activation, G, [T,C,Q,R], compiler_hints=hint,
    )
    dots: f32[T,J,R] = tcl.reshape(grid)
    indices: i16[J] = typecast(ids, tcl.i16)
    wmax: f32[J] = table_lookup(indices, w_amax)
    wrcp: f32[J] = table_lookup(indices, reciprocal)
    product: f32[T,J] = binary_mul(maximum, wmax)
    row_scale: f32[T,J] = binary_mul(product, wrcp)
    result: bf16[T,J,R] = binary_mul(dots, row_scale)
    return result
