from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.kernels.common.blockwise_moe_index import (
    compute_activation_scatter_index_naive,
    compute_gather_scatter_index_naive,
    moe_weight_gather_index_compute_core,
    sort_token_index_per_expert_naive,
)
from furiosa.kernels.common.tensor import typecast


def wide_plan_jobs(width, pair=4):
    if pair not in (4, 8):
        raise ValueError("wide expert tiles must have four or eight routes")

    worst_case = (width * 8 + 128 * (pair - 1)) // pair
    return ((worst_case + 63) // 64) * 64


def wide_plan_uses_core(width, pair):

    return width > 64 or pair == 8


@tcl.tensor_operation
def _job_count(blocks, axis):
    return tcl.operation.reduce(blocks, axes=[axis], op=tcl.Addi)


@tcl.tensor_operation
def _route_blocks(tokens, pair, log_pair):
    return tcl.operation.shr_arith(tcl.operation.addi(tokens, pair - 1), log_pair)


@tcl.kernel
def _invert_wide_plan(forward: i32[T,K], N: tcl.Axis, Pair: tcl.Axis) -> i32[N,Pair]:
    Routes = tcl.Axis(T.size * K.size)
    Cells = tcl.Axis(N.size * Pair.size)
    flat: i32[Routes] = tcl.reshape(forward)
    logical: i32[Routes] = tcl.arange(Routes)
    padding: i32[Cells] = tcl.full(0)
    reverse_flat: i32[Cells] = tcl.scatter(logical, flat, Cells, init=padding)
    reverse: i32[N,Pair] = tcl.reshape(reverse_flat)
    return reverse


@tcl.kernel
def _wide_core_from_sorted(
    ids: i16[T,K], sorted_index: i32[T,K], tokens: i32[E], N: tcl.Axis, Pair: tcl.Axis,
) -> (i32[N], tcl.Tensor[tcl.i32, []], i32[T,K], i32[N,Pair]):
    Log = tcl.Axis(Pair.size.div_exact(4) + 1)
    blocks: i32[E] = _route_blocks(tokens, Pair.size, Log)
    forward = compute_activation_scatter_index_naive(sorted_index, ids, blocks, Pair)
    JobsPerLaunch = tcl.Axis(8)
    order, _ = moe_weight_gather_index_compute_core(N, JobsPerLaunch, blocks)
    count: tcl.Tensor[tcl.i32, []] = _job_count(blocks, E)
    reverse = _invert_wide_plan(forward, N, Pair)
    return order, count, forward, reverse


@tcl.kernel
def assign_wide_experts(
    ids: i16[T,K], N: tcl.Axis, Pair: tcl.Axis, E: tcl.Axis, compact_on_core: tcl.constexpr[bool] = False,
) -> (i32[N], tcl.Tensor[tcl.i32, []], i32[T,K], i32[N,Pair]):
    tcl.static_assert(K.size == 8)
    tcl.static_assert((Pair.size - 4) * (Pair.size - 8) == 0)
    Log = tcl.Axis(Pair.size.div_exact(4) + 1)
    Routes = tcl.Axis(T.size * K.size)
    Cells = tcl.Axis(N.size * Pair.size)
    if compact_on_core:
        sorted_index, tokens = sort_token_index_per_expert_naive(ids, E)
        blocks: i32[E] = _route_blocks(tokens, Pair.size, Log)
        forward = compute_activation_scatter_index_naive(sorted_index, ids, blocks, Pair)
        JobsPerLaunch = tcl.Axis(8)
        order, _ = moe_weight_gather_index_compute_core(N, JobsPerLaunch, blocks)
    else:
        forward, expert_ids, blocks = compute_gather_scatter_index_naive(ids, Pair, N, E, Log)
        order: i32[N] = typecast(expert_ids, tcl.i32)
    count: tcl.Tensor[tcl.i32, []] = _job_count(blocks, E)
    flat: i32[Routes] = tcl.reshape(forward)
    logical: i32[Routes] = tcl.arange(Routes)
    padding: i32[Cells] = tcl.full(0)
    reverse_flat: i32[Cells] = tcl.scatter(logical, flat, Cells, init=padding)
    reverse: i32[N,Pair] = tcl.reshape(reverse_flat)
    return order, count, forward, reverse


@tcl.kernel
def assign_wide_experts_4_and_8(
    ids: i16[T,K], N4: tcl.Axis, N8: tcl.Axis, E: tcl.Axis, Four: tcl.Axis, Eight: tcl.Axis,
) -> (i32[N4], tcl.Tensor[tcl.i32, []], i32[T,K], i32[N4,Four],
      i32[N8], tcl.Tensor[tcl.i32, []], i32[T,K], i32[N8,Eight]):
    tcl.static_assert(K.size == 8)
    tcl.static_assert(Four.size == 4)
    tcl.static_assert(Eight.size == 8)
    sorted_index, tokens = sort_token_index_per_expert_naive(ids, E)
    order4, count4, forward4, reverse4 = _wide_core_from_sorted(ids, sorted_index, tokens, N4, Four)
    order8, count8, forward8, reverse8 = _wide_core_from_sorted(ids, sorted_index, tokens, N8, Eight)
    return order4, count4, forward4, reverse4, order8, count8, forward8, reverse8
