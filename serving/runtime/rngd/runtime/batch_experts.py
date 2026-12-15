from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.tcl import core, i32
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.math import binary_add
from furiosa.kernels.common.tensor import typecast
from inkling_kernels.inkling_nvfp4_moe import nvfp4_swiglu
from inkling_kernels.inkling_router import _route_logits

@core.imperative
def _batch_plan_core(
    routes: i32[T,K],
) -> (i32[N], Tensor[i32, []], i32[T,K], i32[N,T]):
    order: i32[N] = core.scratchpad()
    count: Tensor[i32, []] = core.scratchpad()
    forward: i32[T,K] = core.scratchpad()
    reverse: i32[N,T] = core.scratchpad()
    zero: i32 = 0
    one: i32 = 1
    two: i32 = 2
    slots: i32 = K
    capacity: i32 = N
    first_expert: i32 = routes[zero, zero]
    for expert_index in range(zero, capacity):
        order[expert_index] = first_expert
        reverse[expert_index, zero] = zero
        reverse[expert_index, one] = slots
    for slot in range(zero, slots):
        expert: i32 = routes[zero, slot]
        order[slot] = expert
        reverse[slot, zero] = slot
        offset: i32 = slot * two
        forward[zero, slot] = offset
    used: i32 = slots
    for slot in range(zero, slots):
        expert: i32 = routes[one, slot]
        matching: i32 = slots
        for first_slot in range(zero, slots):
            first_expert: i32 = routes[zero, first_slot]
            if expert == first_expert:
                matching = first_slot
        if matching == slots:
            matching = used
            order[matching] = expert
            used = used + one
        reverse_index: i32 = slots + slot
        reverse[matching, one] = reverse_index
        result_index: i32 = matching * two
        result_index = result_index + one
        forward[one, slot] = result_index
    count[()] = used
    return order, count, forward, reverse


@tcl.kernel
def batch_plan(
    ids: i16[T,K], N: tcl.Axis, E: tcl.Axis,
) -> (i32[N], tcl.Tensor[tcl.i32, []], i32[T,K], i32[N,T]):
    tcl.static_assert(T.size == 2)
    tcl.static_assert(N.size == T.size * K.size)
    routes: i32[T,K] = typecast(ids, tcl.i32)
    order, count, forward, reverse = core.call(_batch_plan_core, routes, T=T, K=K, N=N)
    return order, count, forward, reverse


@tcl.kernel
def batch_router_projection(x: bf16[T,D], w: bf16[C,E,U]) -> f32[T,E]:
    Tail = tcl.Axis(256)
    Pad = tcl.Axis(768)
    x0: bf16[T,U] = tcl.slice(x, D, 0, output_axis=U)
    x1: bf16[T,U] = tcl.slice(x, D, 1024, output_axis=U)
    x2: bf16[T,Tail] = tcl.slice(x, D, 2048, output_axis=Tail)
    zeros: bf16[T,Pad] = tcl.full(0.0)
    tail: bf16[T,U] = tcl.concat([x2, zeros], output_axis_at=(U, 1))
    blocks: bf16[T,C,U] = tcl.concat([x0, x1, tail], output_axis_at=(C, 1))
    products: f32[T,C,E] = einsum_dpe_typed(blocks, w, [T,C,E], tcl.f32)
    p0: f32[T,E] = tcl.slice(products, C, 0)
    p1: f32[T,E] = tcl.slice(products, C, 1)
    p2: f32[T,E] = tcl.slice(products, C, 2)
    first: f32[T,E] = binary_add(p0, p1)
    logits: f32[T,E] = binary_add(first, p2)
    return logits


@tcl.kernel
def batch_router_plan(
    logits: f32[T,E], bias: f32[E], K: tcl.Axis, N: tcl.Axis,
) -> (f32[T,K], i16[T,K], i32[N], tcl.Tensor[tcl.i32, []], i32[T,K], i32[N,T]):
    scores, ids = _route_logits(logits, bias, K)
    order, count, forward, reverse = batch_plan(ids, N, E)
    return scores, ids, order, count, forward, reverse


@tcl.kernel
def batch_middle(packed: bf16[T,K,R], scores: f32[T,K], F: tcl.Axis) -> bf16[T,K,F]:
    return nvfp4_swiglu(packed, scores, F)


@core.imperative
def _general_plan_core(
    routes: i32[T,K],
) -> (i32[N], Tensor[i32, []], i32[T,K], i32[N,T]):
    order: i32[N] = core.scratchpad()
    span: Tensor[i32, []] = core.scratchpad()
    forward: i32[T,K] = core.scratchpad()
    reverse: i32[N,T] = core.scratchpad()
    positions: i32[E] = core.scratchpad()
    zero: i32 = 0
    batch: i32 = T
    slots: i32 = K
    capacity: i32 = N
    experts: i32 = E
    first: i32 = routes[zero, zero]
    for expert_index in range(zero, experts):
        positions[expert_index] = capacity
    for position in range(zero, capacity):
        order[position] = first
        for lane in range(zero, batch):
            flat: i32 = lane * slots
            reverse[position, lane] = flat
    used: i32 = 0
    for lane in range(zero, batch):
        lane_offset: i32 = lane * slots
        for slot in range(zero, slots):
            expert: i32 = routes[lane, slot]
            match: i32 = positions[expert]
            if match == capacity:
                match = used
                order[match] = expert
                positions[expert] = match
                used = used + 1
            flat_expert: i32 = match * batch
            out_index: i32 = flat_expert + lane
            flat_slot: i32 = lane_offset + slot
            forward[lane, slot] = out_index
            reverse[match, lane] = flat_slot
    span[()] = used
    return order, span, forward, reverse


@tcl.kernel
def general_plan(ids: i16[T,K], N: tcl.Axis, E: tcl.Axis) -> (
    i32[N], tcl.Tensor[tcl.i32, []], i32[T,K], i32[N,T],
):
    tcl.static_assert(N.size == T.size * K.size)
    routes: i32[T,K] = typecast(ids, tcl.i32)
    order, count, forward, reverse = core.call(_general_plan_core, routes, T=T, K=K, N=N, E=E.size)
    return order, count, forward, reverse


@tcl.kernel
def general_rank_plan(logits: f32[T,E], bias: f32[E], K: tcl.Axis, N: tcl.Axis) -> (
    f32[T,K], i16[T,K], i32[N], tcl.Tensor[tcl.i32, []], i32[T,K], i32[N,T],
):
    scores, ids = _route_logits(logits, bias, K)
    order, count, forward, reverse = general_plan(ids, N, E)
    return scores, ids, order, count, forward, reverse


@core.imperative
def _paired_plan_core(routes: i32[T,K]) -> (
    i32[N], Tensor[i32, []], i32[T,K], i32[N,Pair],
):
    experts: i32[N] = core.scratchpad()
    count: Tensor[i32, []] = core.scratchpad()
    forward: i32[T,K] = core.scratchpad()
    slots: i32[N,Pair] = core.scratchpad()
    open_job: i32[E] = core.scratchpad()
    open_cell: i32[E] = core.scratchpad()
    zero: i32 = 0
    one: i32 = 1
    pair: i32 = Pair
    capacity: i32 = N
    token_count: i32 = T
    per_token: i32 = K
    expert_count: i32 = E
    first_expert: i32 = routes[zero, zero]
    for expert in range(zero, expert_count):
        open_job[expert] = capacity
        open_cell[expert] = zero
    for job in range(zero, capacity):
        experts[job] = first_expert
        for cell in range(zero, pair):
            slots[job, cell] = zero
    used: i32 = 0
    for token in range(zero, token_count):
        token_offset: i32 = token * per_token
        for slot in range(zero, per_token):
            expert_id: i32 = routes[token, slot]
            job_id: i32 = open_job[expert_id]
            cell_id: i32 = open_cell[expert_id]
            if job_id == capacity:
                job_id = used
                used = used + one
                open_job[expert_id] = job_id
                experts[job_id] = expert_id
            next_cell: i32 = cell_id + one
            if next_cell == pair:
                open_job[expert_id] = capacity
                open_cell[expert_id] = zero
            else:
                open_cell[expert_id] = next_cell
            flat_slot: i32 = token_offset + slot
            job_offset: i32 = job_id * pair
            flat_job: i32 = job_offset + cell_id
            slots[job_id, cell_id] = flat_slot
            forward[token, slot] = flat_job
    count[()] = used
    return experts, count, forward, slots


@tcl.kernel
def paired_rank_plan(logits: f32[T,E], bias: f32[E], K: tcl.Axis, N: tcl.Axis, Pair: tcl.Axis) -> (
    f32[T,K], i32[N], tcl.Tensor[tcl.i32, []], i32[T,K], i32[N,Pair],
):
    tcl.static_assert(N.size == T.size * K.size)
    scores, ids = _route_logits(logits, bias, K)
    routes: i32[T,K] = typecast(ids, tcl.i32)
    order, count, forward, slots = core.call(_paired_plan_core, routes, T=T, K=K, N=N, E=E.size, Pair=Pair)
    return scores, order, count, forward, slots
