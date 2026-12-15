from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.kernels.common.tensor import typecast
from furiosa.tcl import core, i32
from inkling_kernels.inkling_router import _route_logits


@tcl.kernel
def route_scores(logits: f32[T,E], bias: f32[E], K: tcl.Axis) -> (f32[T,K], i16[T,K]):
    scores, ids = _route_logits(logits, bias, K)
    return scores, ids


@tcl.kernel
def join_routes(a: f32[L, K], ai: i16[L, K], b: f32[R, K], bi: i16[R, K], T: tcl.Axis) -> (f32[T, K], i16[T, K]):
    scores: f32[T, K] = tcl.concat([a, b], output_axis_at=(T, 0))
    ids: i16[T, K] = tcl.concat([ai, bi], output_axis_at=(T, 0))
    return scores, ids


@core.imperative
def _paired_expert_ids(order: i32[N], forward: i32[U, K]) -> i32[U, K]:
    ids: i32[U, K] = core.scratchpad()
    rows: i32 = U
    width: i32 = K
    pair: i32 = Pair
    zero: i32 = 0
    for row in range(zero, rows):
        for slot in range(zero, width):
            flat_slot: i32 = forward[row, slot]
            job: i32 = flat_slot // pair
            expert: i32 = order[job]
            ids[row, slot] = expert
    return ids


@tcl.kernel
def join_paired_routes(
    left_scores: f32[U, K], left_order: i32[N], left_forward: i32[U, K],
    right_scores: f32[U, K], right_order: i32[N], right_forward: i32[U, K],
    T: tcl.Axis, Pair: tcl.Axis,
) -> (f32[T, K], i16[T, K]):
    left_ids = core.call(_paired_expert_ids, left_order, left_forward, N=N, U=U, K=K, Pair=Pair.size)
    right_ids = core.call(_paired_expert_ids, right_order, right_forward, N=N, U=U, K=K, Pair=Pair.size)
    joined: i32[T, K] = tcl.concat([left_ids, right_ids], output_axis_at=(T, 0))
    scores: f32[T, K] = tcl.concat([left_scores, right_scores], output_axis_at=(T, 0))
    ids: i16[T, K] = typecast(joined, tcl.i16)
    return scores, ids


@core.imperative
def _assign_expert_band(routes: i32[T,K], first: Tensor[i32, []]) -> (
    i32[N], Tensor[i32, []], i32[N,Pair],
):
    experts: i32[N] = core.scratchpad()
    count: Tensor[i32, []] = core.scratchpad()
    reverse: i32[N,Pair] = core.scratchpad()
    slots: i32[Band] = core.scratchpad()
    zero: i32 = 0
    one: i32 = 1
    width: i32 = Pair
    capacity: i32 = N
    band: i32 = Band
    tokens: i32 = T
    top: i32 = K
    lo: i32 = first[()]
    hi: i32 = lo + band
    closed: i32 = capacity * width
    for expert in range(zero, band):
        slots[expert] = closed
    for job in range(zero, capacity):
        experts[job] = lo
        for cell in range(zero, width):
            reverse[job, cell] = zero
    used: i32 = zero
    for token in range(zero, tokens):
        token_offset: i32 = token * top
        for rank in range(zero, top):
            expert_id: i32 = routes[token, rank]
            if expert_id >= lo:
                if expert_id < hi:
                    local: i32 = expert_id - lo
                    flat: i32 = slots[local]
                    if flat == closed:
                        flat = used * width
                        experts[used] = expert_id
                        used = used + one
                    job_id: i32 = flat // width
                    job_offset: i32 = job_id * width
                    cell_id: i32 = flat - job_offset
                    slot_id: i32 = token_offset + rank
                    reverse[job_id, cell_id] = slot_id + one
                    next_cell: i32 = cell_id + one
                    if next_cell == width:
                        slots[local] = closed
                    else:
                        slots[local] = flat + one
    if used == zero:
        used = one
    count[()] = used
    return experts, count, reverse


@tcl.tensor_operation
def _decode_reverse(encoded):
    return tcl.operation.maxi(tcl.operation.addi(encoded, -1), 0)


@tcl.kernel
def assign_expert_band(
    ids: i16[T,K], first: tcl.Tensor[tcl.i32, []], N: tcl.Axis, Pair: tcl.Axis, Band: tcl.Axis,
) -> (i32[N], tcl.Tensor[tcl.i32, []], i32[N,Pair]):
    routes: i32[T,K] = typecast(ids, tcl.i32)
    order, count, encoded = core.call(_assign_expert_band, routes, first, T=T, K=K, N=N, Band=Band.size, Pair=Pair)
    return order, count, encoded


@core.imperative
def _invert_expert_band(encoded: i32[Flat]) -> i32[Actual]:
    index: i32[Actual] = core.scratchpad()
    zero: i32 = 0
    one: i32 = 1
    slots: i32 = Actual
    entries: i32 = Flat
    for i in range(zero, slots):
        index[i] = zero
    for i in range(zero, entries):
        slot: i32 = encoded[i]
        if slot > zero:
            original: i32 = slot - one
            index[original] = i
    return index


@tcl.kernel
def materialize_band_indices(encoded: i32[N,Pair], T: tcl.Axis, K: tcl.Axis) -> (i32[T,K], i32[N,Pair]):
    Flat = tcl.Axis(N.size * Pair.size)
    Actual = tcl.Axis(T.size * K.size)
    entries: i32[Flat] = tcl.reshape(encoded)
    logical: i32[Actual] = core.call(_invert_expert_band, entries, Flat=Flat, Actual=Actual)
    forward: i32[T,K] = tcl.reshape(logical)
    reverse: i32[N,Pair] = _decode_reverse(encoded)
    return forward, reverse


@tcl.tensor_operation
def _choose_expert_band(low, high, ids):
    return tcl.commit.typecast(tcl.operation.where(ids < 64, low, high), tcl.bf16)


@tcl.kernel
def choose_expert_band(low: bf16[T,K,R], high: bf16[T,K,R], ids: i16[T,K]) -> bf16[T,K,R]:
    selected: bf16[T,K,R] = _choose_expert_band(low, high, ids)
    return selected
