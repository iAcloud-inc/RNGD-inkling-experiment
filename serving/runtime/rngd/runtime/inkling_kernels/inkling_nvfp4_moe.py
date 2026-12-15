from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.kernels.common.math import binary_mul
from furiosa.kernels.common.tensor import table_lookup, typecast

from .inkling_nvfp4_activation import fouroversix_tiles_with_amax
from rowpair_storage import decode_selected
from .inkling_router import ordered_expert_sum, swiglu_and_gamma



_E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)
_LOW = [_E2M1[code & 15] for code in range(256)]
_HIGH = [_E2M1[code >> 4] for code in range(256)]


@tcl.kernel
def unpack_u8(packed: u8[R,G,P], B: tcl.Axis) -> f8_e4[R,G,B]:
    Table = tcl.Axis(256)
    Pair = tcl.Axis(2)
    low: f8_e4[Table] = tcl.vector(_LOW)
    high: f8_e4[Table] = tcl.vector(_HIGH)

    bytes_as_fp8: f8_e4[R,G,P] = tcl.transmute(packed, element_type=tcl.f8_e4)
    p0: f8_e4[R,G,P] = table_lookup(bytes_as_fp8, low)
    p1: f8_e4[R,G,P] = table_lookup(bytes_as_fp8, high)
    joined: f8_e4[R,G,P,Pair] = tcl.concat([p0, p1], output_axis_at=(Pair, 3))
    unpacked: f8_e4[R,G,B] = tcl.reshape(joined)
    return unpacked


@tcl.tensor_operation
def block_grid_dot(weight, activation, weight_scale, act_scale, block_axis, axes):
    dot = tcl.operation.contract(weight, activation, to=[*axes, block_axis])
    by_weight = tcl.operation.mulf(dot, weight_scale)
    by_activation = tcl.operation.mulf(by_weight, act_scale)
    return tcl.commit.permute(tcl.operation.reduce(by_activation, axes=[block_axis], op=tcl.Addf), axes)


@tcl.kernel
def _packed_expert_slots(
    ids: i32[J], weight: u8[E,R,G,P], scale: f8_e4[E,R,G], B: tcl.Axis, row_pair:tcl.constexpr[bool]=False,
) -> (f8_e4[J,R,G,B], bf16[J,R,G]):
    Flat = tcl.Axis(J.size * R.size)
    selected: u8[J,R,G,P] = tcl.gather(weight, ids, E)
    if row_pair:
        selected_sc: f8_e4[J,R,G] = tcl.gather(scale,ids,E)
        decoded,restored_sc=decode_selected(selected,selected_sc,B)
        return decoded,restored_sc
    packed: u8[Flat,G,P] = tcl.reshape(selected)
    flat: f8_e4[Flat,G,B] = unpack_u8(packed, B)
    values: f8_e4[J,R,G,B] = tcl.reshape(flat)
    scales: f8_e4[J,R,G] = tcl.gather(scale, ids, E)
    return values, typecast(scales, tcl.bf16)


@tcl.kernel
def _scale_expert_slots(
    dot: f32[J,R], maximum: f32[J], ids: i32[J], w_amax: f32[E], reciprocal: f32[E],
) -> bf16[J,R]:
    indices: i16[J] = typecast(ids, tcl.i16)
    expert_max: f32[J] = table_lookup(indices, w_amax)
    expert_rcp: f32[J] = table_lookup(indices, reciprocal)
    product: f32[J] = binary_mul(maximum, expert_max)
    row_scale: f32[J] = binary_mul(product, expert_rcp)
    output: bf16[J,R] = binary_mul(dot, row_scale)
    return output


@tcl.kernel
def project_shared_slots(
    act: f8_e4[T,G,B], act_scale: f8_e4[T,G], maximum: f32[T],
    ids: i32[J], weight: u8[E,R,G,P], scale: f8_e4[E,R,G], w_amax: f32[E], reciprocal: f32[E],
) -> bf16[J,R]:
    tcl.static_assert(T.size == 1)
    selected, weight_scales = _packed_expert_slots(ids, weight, scale, B,False)
    row: f8_e4[G,B] = tcl.reshape(act)
    row_scale: bf16[G] = tcl.reshape(typecast(act_scale, tcl.bf16))
    summed: f32[J,R] = block_grid_dot(selected, row, weight_scales, row_scale, G, [J,R])
    maximum_scalar: tcl.Tensor[tcl.f32, []] = tcl.reshape(maximum)
    indices: i16[J] = typecast(ids, tcl.i16)
    expert_max: f32[J] = table_lookup(indices, w_amax)
    expert_rcp: f32[J] = table_lookup(indices, reciprocal)
    product: f32[J] = binary_mul(maximum_scalar, expert_max)
    outer: f32[J] = binary_mul(product, expert_rcp)
    output: bf16[J,R] = binary_mul(summed, outer)
    return output


@tcl.kernel
def project_independent_slots(
    act: f8_e4[J,G,B], act_scale: f8_e4[J,G], maximum: f32[J],
    ids: i32[J], weight: u8[E,R,G,P], scale: f8_e4[E,R,G], w_amax: f32[E], reciprocal: f32[E],
) -> bf16[J,R]:
    selected, weight_scales = _packed_expert_slots(ids, weight, scale, B,True)
    row_scale: bf16[J,G] = typecast(act_scale, tcl.bf16)
    summed: f32[J,R] = block_grid_dot(selected, act, weight_scales, row_scale, G, [J,R])
    return _scale_expert_slots(summed, maximum, ids, w_amax, reciprocal)


@tcl.kernel
def nvfp4_quantize_input(x: bf16[T,D], G: tcl.Axis, B: tcl.Axis) -> (f8_e4[T,G,B], f8_e4[T,G], f32[T]):
    blocked: bf16[T,G,B] = tcl.reshape(x)
    values, scales, maxima, _ = fouroversix_tiles_with_amax(blocked)
    return values, scales, maxima


@tcl.kernel
def nvfp4_swiglu(packed: bf16[T,K,R], scores: f32[T,K], F: tcl.Axis) -> bf16[T,K,F]:
    Pair = tcl.Axis(2)
    paired: bf16[T,K,F,Pair] = tcl.reshape(packed)
    gate: bf16[T,K,F] = tcl.slice(paired, Pair, 0)
    up: bf16[T,K,F] = tcl.slice(paired, Pair, 1)
    return swiglu_and_gamma(gate, up, scores)


@tcl.kernel
def nvfp4_slots_swiglu(
    p0: bf16[T,R], p1: bf16[T,R], p2: bf16[T,R], p3: bf16[T,R],
    p4: bf16[T,R], p5: bf16[T,R], p6: bf16[T,R], p7: bf16[T,R],
    scores: f32[T,K], F: tcl.Axis,
) -> bf16[T,K,F]:
    packed: bf16[T,K,R] = tcl.concat([p0, p1, p2, p3, p4, p5, p6, p7], output_axis_at=(K, 1))
    return nvfp4_swiglu(packed, scores, F)


@tcl.kernel
def nvfp4_slots_sum(
    p0: bf16[T,D], p1: bf16[T,D], p2: bf16[T,D], p3: bf16[T,D],
    p4: bf16[T,D], p5: bf16[T,D], p6: bf16[T,D], p7: bf16[T,D], K: tcl.Axis,
) -> bf16[T,D]:
    projected: bf16[T,K,D] = tcl.concat([p0, p1, p2, p3, p4, p5, p6, p7], output_axis_at=(K, 1))
    return ordered_expert_sum(projected)
