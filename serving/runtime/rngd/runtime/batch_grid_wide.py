from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.tcl import core, i32
from furiosa.kernels.common.math import binary_mul
from furiosa.kernels.common.tensor import table_lookup, typecast
from inkling_kernels.inkling_nvfp4_moe import block_grid_dot
from inkling_kernels.inkling_router import ordered_expert_sum
from inkling_tile import gather_expert_grid, project_grid_independent, project_grid_shared

@core.imperative
def _grid_limit_core(count: Tensor[i32, []]) -> Tensor[i32, []]:
    limit: Tensor[i32, []] = core.scratchpad()
    n: i32 = count[()]
    width: i32 = J
    tail: i32 = width - 1
    wide: i32 = n + tail
    limit[()] = wide // width
    return limit


@tcl.kernel
def grid_limit(count: tcl.Tensor[tcl.i32, []], J: tcl.Axis) -> tcl.Tensor[tcl.i32, []]:
    limit = core.call(_grid_limit_core, count, J=J.size)
    return limit


@tcl.tensor_operation
def _transpose(x, axes):
    return tcl.commit.permute(tcl.fetch(x), axes)


@tcl.tensor_operation
def _token_from_top8_slot(slots):
    return tcl.operation.shr_logical(slots, 3)


@tcl.kernel
def grid_w13_wide(
    activation: f8_e4[T,G,B], activation_scale: f8_e4[T,G], maximum: f32[T],
    order: i32[N], count: tcl.Tensor[tcl.i32, []], forward: i32[T,K],
    packed: u8[E,R,G,P], scales: f8_e4[E,R,G], w_amax: f32[E], reciprocal: f32[E],
    J: tcl.Axis, paired_lut: tcl.constexpr[bool],
) -> bf16[T,K,R]:
    Chunks = tcl.Axis(N.size.div_exact(J.size))
    Gather = tcl.Axis(T.size * N.size)
    groups: i32[Chunks,J] = tcl.reshape(order)
    result: tcl.MutTensor[bf16, [Chunks,J,T,R]] = tcl.scratchpad()
    limit = grid_limit(count, J)
    for index in tcl.range(0, limit):
        ids = tcl.index_read(groups, index, axis=Chunks)
        pair = project_grid_shared(
            activation, activation_scale, maximum, ids, packed, scales, w_amax, reciprocal, paired_lut,
        )
        slotted: bf16[J,T,R] = _transpose(pair, [J,T,R])
        tcl.index_write(result, index, slotted, axis=Chunks)
    flat: bf16[Gather,R] = tcl.reshape(result)
    output: bf16[T,K,R] = tcl.gather(flat, forward, Gather)
    return output


@tcl.kernel
def grid_w2_wide(
    activation: f8_e4[T,K,G,B], activation_scale: f8_e4[T,K,G], maximum: f32[T,K],
    order: i32[N], count: tcl.Tensor[tcl.i32, []], forward: i32[T,K], reverse: i32[N,T],
    packed: u8[E,R,G,P], scales: f8_e4[E,R,G], w_amax: f32[E], reciprocal: f32[E],
    J: tcl.Axis, paired_lut: tcl.constexpr[bool],
) -> bf16[T,R]:
    Chunks = tcl.Axis(N.size.div_exact(J.size))
    InputSlots = tcl.Axis(T.size * K.size)
    Gather = tcl.Axis(T.size * N.size)
    groups: i32[Chunks,J] = tcl.reshape(order)
    reverse_pairs: i32[Chunks,J,T] = tcl.reshape(reverse)
    selection: i32[Chunks,T,J] = _transpose(reverse_pairs, [Chunks,T,J])
    data: f8_e4[InputSlots,G,B] = tcl.reshape(activation)
    compact: f8_e4[InputSlots,G] = tcl.reshape(activation_scale)
    maxima: f32[InputSlots] = tcl.reshape(maximum)
    all_act: f8_e4[Chunks,T,J,G,B] = tcl.gather(data, selection, InputSlots)
    all_scale: f8_e4[Chunks,T,J,G] = tcl.gather(compact, selection, InputSlots)
    lookup: i16[Chunks,T,J] = typecast(selection, tcl.i16)
    all_amax: f32[Chunks,T,J] = table_lookup(lookup, maxima)
    result: tcl.MutTensor[bf16, [Chunks,J,T,R]] = tcl.scratchpad()
    limit = grid_limit(count, J)
    for index in tcl.range(0, limit):
        ids = tcl.index_read(groups, index, axis=Chunks)
        unit_act = tcl.index_read(all_act, index, axis=Chunks)
        unit_scale = tcl.index_read(all_scale, index, axis=Chunks)
        unit_amax = tcl.index_read(all_amax, index, axis=Chunks)
        pair = project_grid_independent(
            unit_act, unit_scale, unit_amax, ids, packed, scales, w_amax, reciprocal, paired_lut, True,False,
        )
        slotted: bf16[J,T,R] = _transpose(pair, [J,T,R])
        tcl.index_write(result, index, slotted, axis=Chunks)
    flat: bf16[Gather,R] = tcl.reshape(result)
    slots: bf16[T,K,R] = tcl.gather(flat, forward, Gather)
    return ordered_expert_sum(slots)


@tcl.kernel
def _four_route_projection(
    act: f8_e4[Rows,J,G,B], act_scale: f8_e4[Rows,J,G], maximum: f32[Rows,J],
    decoded: f8_e4[C,Q,R,G,B], weight_scales: bf16[C,Q,R,G], wmax: f32[J], wrcp: f32[J],
) -> bf16[Rows,J,R]:
    tcl.static_assert(Rows.size == 4)
    per_cluster: f8_e4[Rows,C,Q,G,B] = tcl.reshape(act)
    activation: bf16[Rows,C,Q,G] = tcl.reshape(typecast(act_scale, tcl.bf16))
    hint = tcl.context(layout={tcl.Cluster: C, tcl.Partitioning: [Q]},
                       heuristic_hint={"broadcast_missing_partitioning_slots": True})
    grid: f32[Rows,C,Q,R] = block_grid_dot(
        decoded, per_cluster, weight_scales, activation, G, [Rows,C,Q,R], compiler_hints=hint,
    )
    dots: f32[Rows,J,R] = tcl.reshape(grid)
    product: f32[Rows,J] = binary_mul(maximum, wmax)
    row_scale: f32[Rows,J] = binary_mul(product, wrcp)
    result: bf16[Rows,J,R] = binary_mul(dots, row_scale)
    return result


@tcl.kernel
def _reuse_four_route_projections(
    act: f8_e4[Pair,J,G,B], scale: f8_e4[Pair,J,G], amax: f32[Pair,J], ids: i32[J],
    packed: u8[E,R,G,P], scales: f8_e4[E,R,G], w_amax: f32[E], reciprocal: f32[E], row_pair:tcl.constexpr[bool],
) -> bf16[Pair,J,R]:
    tcl.static_assert(Pair.size == 8)
    Rows = tcl.Axis(4)
    C = tcl.Axis(2)
    Q = tcl.Axis(J.size.div_exact(2))
    decoded, weight_scales = gather_expert_grid(ids, packed, scales, B, C, Q, True,row_pair)
    lookup: i16[J] = typecast(ids, tcl.i16)
    wmax: f32[J] = table_lookup(lookup, w_amax)
    wrcp: f32[J] = table_lookup(lookup, reciprocal)
    act0: f8_e4[Rows,J,G,B] = tcl.slice(act, Pair, 0, output_axis=Rows)
    act1: f8_e4[Rows,J,G,B] = tcl.slice(act, Pair, 4, output_axis=Rows)
    scale0: f8_e4[Rows,J,G] = tcl.slice(scale, Pair, 0, output_axis=Rows)
    scale1: f8_e4[Rows,J,G] = tcl.slice(scale, Pair, 4, output_axis=Rows)
    max0: f32[Rows,J] = tcl.slice(amax, Pair, 0, output_axis=Rows)
    max1: f32[Rows,J] = tcl.slice(amax, Pair, 4, output_axis=Rows)
    first = _four_route_projection(act0, scale0, max0, decoded, weight_scales, wmax, wrcp)
    second = _four_route_projection(act1, scale1, max1, decoded, weight_scales, wmax, wrcp)
    result: bf16[Pair,J,R] = tcl.concat([first, second], output_axis_at=(Pair, 0))
    return result


@tcl.kernel
def grid_paired_slots(
    activation: f8_e4[I,G,B], activation_scale: f8_e4[I,G], maximum: f32[I],
    order: i32[N], count: tcl.Tensor[tcl.i32, []], forward: i32[T,K], reverse: i32[N,Pair],
    packed: u8[E,R,G,P], scales: f8_e4[E,R,G], w_amax: f32[E], reciprocal: f32[E],
    J: tcl.Axis, pad_lookup: tcl.constexpr[bool], input_tokens: tcl.constexpr[bool] = False,
    reuse_four_rows: tcl.constexpr[bool] = False,
) -> bf16[T,K,R]:
    Chunks = tcl.Axis(N.size.div_exact(J.size))
    Gather = tcl.Axis(N.size * Pair.size)
    groups: i32[Chunks,J] = tcl.reshape(order)
    reverse_pairs: i32[Chunks,J,Pair] = tcl.reshape(reverse)
    slots: i32[Chunks,Pair,J] = _transpose(reverse_pairs, [Chunks,Pair,J])
    if input_tokens:
        tcl.static_assert(K.size == 8)
        selection: i32[Chunks,Pair,J] = _token_from_top8_slot(slots)
    else:
        selection = slots
    if pad_lookup:
        tcl.static_assert(I.size == 8)
        Missing = tcl.Axis(8)
        Lookup = tcl.Axis(16)
        zeros: f32[Missing] = tcl.full(0.0)
        maxima: f32[Lookup] = tcl.concat([maximum, zeros], output_axis_at=(Lookup, 0))
    else:
        maxima = maximum
    result: tcl.MutTensor[bf16, [Chunks,J,Pair,R]] = tcl.scratchpad()
    limit = grid_limit(count, J)
    for index in tcl.range(0, limit):
        ids = tcl.index_read(groups, index, axis=Chunks)
        route_rows = tcl.index_read(selection, index, axis=Chunks)
        act: f8_e4[Pair,J,G,B] = tcl.gather(activation, route_rows, I)
        scale: f8_e4[Pair,J,G] = tcl.gather(activation_scale, route_rows, I)
        lookup: i16[Pair,J] = typecast(route_rows, tcl.i16)
        amax: f32[Pair,J] = table_lookup(lookup, maxima)
        if reuse_four_rows:
            projected = _reuse_four_route_projections(act, scale, amax, ids, packed, scales, w_amax, reciprocal,not input_tokens)
        else:
            projected = project_grid_independent(act, scale, amax, ids, packed, scales, w_amax, reciprocal, True,not input_tokens,False)
        slotted: bf16[J,Pair,R] = _transpose(projected, [J,Pair,R])
        tcl.index_write(result, index, slotted, axis=Chunks)
    flat: bf16[Gather,R] = tcl.reshape(result)
    output: bf16[T,K,R] = tcl.gather(flat, forward, Gather)
    return output


@tcl.kernel
def sum_paired_slots(slots: bf16[T,K,R]) -> bf16[T,R]:
    return ordered_expert_sum(slots)
