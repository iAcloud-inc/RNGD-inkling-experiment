from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.kernels.common.attention.flash_attention import interleaving_rescale_and_add
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.math import (
    binary_add, binary_div, elementwise_exp_diff, elementwise_max, elementwise_rescale_and_add, reduce_max, reduce_sum,
)
from furiosa.kernels.common.tensor import broadcast_to, typecast

from device_attention import _ages, _attention_scores, _relative_indices
from paged_attention import _packed_tile_with_ages, _token_positions


@tcl.kernel
def _tail_scores(
    qk: f32[B, H, G, S], relative: bf16[B, H, G, R], bank: bf16[E, R], positions: i32[B],
    origin: tcl.Tensor[tcl.i32, []], offsets: i32[S],
) -> f32[B, H, G, S]:
    tokens: i32[S] = _token_positions(origin, offsets)
    position_grid: i32[B, S] = broadcast_to(positions, [B, S])
    ages: i32[B, S] = _ages(position_grid, tokens)
    indices: i32[B, S] = _relative_indices(ages, False, 0)
    bias_vectors: bf16[B, S, R] = tcl.gather(bank, indices, E)
    bias = einsum_dpe_typed(relative, bias_vectors, [B, H, G, S], tcl.bf16)
    scores: f32[B, H, G, S] = _attention_scores(qk, bias, ages)
    return scores


@tcl.kernel
def tail_probabilities(
    query: bf16[B, H, G, D], relative: bf16[B, H, G, R], relative_bank: bf16[E, R],
    positions: i32[B], origin_row: i32[T], private_pages: i32[B], shared_keys: KVType[S, H, D],
    keys: KVType[N, A, H, D], maximum: f32[B, H, G], normalizer: f32[B, H, G],
    KVType: tcl.ElementType,
) -> (bf16[B, H, G, S], bf16[B, H, G, A], f32[B, H, G], f32[B, H, G]):
    tcl.static_assert(T.size == 1)
    Cluster = tcl.Axis(2)
    Head = tcl.Axis(H.size.div_exact(2))
    rem_keys: KVType[B, A, H, D] = tcl.gather(keys, private_pages, N)
    key_common: bf16[S, H, D] = typecast(shared_keys, tcl.bf16)
    key_private: bf16[B, A, H, D] = typecast(rem_keys, tcl.bf16)

    split_q: bf16[B, Cluster, Head, G, D] = tcl.reshape(query)
    split_shared_key: bf16[S, Cluster, Head, D] = tcl.reshape(key_common)
    split_private_key: bf16[B, A, Cluster, Head, D] = tcl.reshape(key_private)
    layout = tcl.context(layout={tcl.Cluster: Cluster})
    shared_qk = einsum_dpe_typed(split_q, split_shared_key, [B, Cluster, Head, G, S],
                                tcl.f32, compiler_hints=layout)
    private_qk = einsum_dpe_typed(split_q, split_private_key, [B, Cluster, Head, G, A],
                                 tcl.f32, compiler_hints=layout)
    raw_common: f32[B, H, G, S] = tcl.reshape(shared_qk)
    raw_private: f32[B, H, G, A] = tcl.reshape(private_qk)
    origin: tcl.Tensor[tcl.i32, []] = tcl.reshape(origin_row)
    common_offsets: i32[S] = tcl.arange(S)
    private_offsets: i32[A] = tcl.arange(S.size, S.size + A.size, output_axis=A)
    common_scores = _tail_scores(raw_common, relative, relative_bank, positions, origin, common_offsets)
    private_scores = _tail_scores(raw_private, relative, relative_bank, positions, origin, private_offsets)
    common_max: f32[B, H, G] = reduce_max(common_scores, [S], output_type=tcl.f32)
    private_max: f32[B, H, G] = reduce_max(private_scores, [A], output_type=tcl.f32)
    tile_max: f32[B, H, G] = elementwise_max(common_max, private_max, output_type=tcl.f32)
    updated_max: f32[B, H, G] = elementwise_max(maximum, tile_max, output_type=tcl.f32)
    decay: f32[B, H, G] = elementwise_exp_diff(maximum, updated_max, output_type=tcl.f32)
    exp_shared: f32[B, H, G, S] = elementwise_exp_diff(common_scores, updated_max, output_type=tcl.f32)
    exp_lane: f32[B, H, G, A] = elementwise_exp_diff(private_scores, updated_max, output_type=tcl.f32)
    common_sum: f32[B, H, G] = reduce_sum(exp_shared, [S], output_type=tcl.f32)
    private_sum: f32[B, H, G] = reduce_sum(exp_lane, [A], output_type=tcl.f32)
    tile_sum: f32[B, H, G] = binary_add(common_sum, private_sum, output_type=tcl.f32)
    denominator: f32[B, H, G] = elementwise_rescale_and_add(normalizer, decay, tile_sum, output_type=tcl.f32)
    prob_common: bf16[B, H, G, S] = typecast(exp_shared, tcl.bf16)
    prob_private: bf16[B, H, G, A] = typecast(exp_lane, tcl.bf16)
    return prob_common, prob_private, decay, denominator


@tcl.kernel
def tail_weighted_value(
    prob_common: bf16[B, H, G, S], prob_private: bf16[B, H, G, A],
    decay: f32[B, H, G], denominator: f32[B, H, G], private_pages: i32[B],
    shared_values: KVType[S, H, D], values: KVType[N, A, H, D], weighted: f32[B, H, G, D],
    KVType: tcl.ElementType,
) -> bf16[B, H, G, D]:
    Cluster = tcl.Axis(2)
    Head = tcl.Axis(H.size.div_exact(2))
    layout = tcl.context(layout={tcl.Cluster: Cluster})
    rem_values: KVType[B, A, H, D] = tcl.gather(values, private_pages, N)
    value_common: bf16[S, H, D] = typecast(shared_values, tcl.bf16)
    value_private: bf16[B, A, H, D] = typecast(rem_values, tcl.bf16)
    exp_common: bf16[B, Cluster, Head, G, S] = tcl.reshape(prob_common)
    exp_private: bf16[B, Cluster, Head, G, A] = tcl.reshape(prob_private)
    split_common_val: bf16[S, Cluster, Head, D] = tcl.reshape(value_common)
    split_private_val: bf16[B, A, Cluster, Head, D] = tcl.reshape(value_private)
    common_result = einsum_dpe_typed(exp_common, split_common_val, [B, Cluster, Head, G, D],
                                     tcl.f32, compiler_hints=layout)
    private_result = einsum_dpe_typed(exp_private, split_private_val, [B, Cluster, Head, G, D],
                                      tcl.f32, compiler_hints=layout)
    common_weighted: f32[B, H, G, D] = tcl.reshape(common_result)
    private_weighted: f32[B, H, G, D] = tcl.reshape(private_result)
    tile_weighted: f32[B, H, G, D] = binary_add(common_weighted, private_weighted, output_type=tcl.f32)
    numerator: f32[B, H, G, D] = interleaving_rescale_and_add(weighted, tile_weighted, decay, output_type=tcl.f32)
    denom: f32[B, H, G, D] = broadcast_to(denominator, [B, H, G, D])
    return binary_div(numerator, denom, output_type=tcl.bf16)


@tcl.kernel
def shared_partial_tail(
    query: bf16[B, H, G, D], relative: bf16[B, H, G, R], relative_bank: bf16[E, R],
    positions: i32[B], origin_row: i32[T], private_pages: i32[B], shared_keys: KVType[S, H, D],
    shared_values: KVType[S, H, D], keys: KVType[N, A, H, D], values: KVType[N, A, H, D],
    maximum: f32[B, H, G], normalizer: f32[B, H, G], weighted: f32[B, H, G, D],
    KVType: tcl.ElementType,
) -> bf16[B, H, G, D]:
    p, r, decay, denominator = tail_probabilities(query, relative, relative_bank, positions, origin_row,
                                                   private_pages, shared_keys, keys, maximum, normalizer, KVType)
    return tail_weighted_value(p, r, decay, denominator, private_pages, shared_values, values, weighted, KVType)


@tcl.kernel
def shared_partial_tail_serial_fp8(
    query: bf16[B,H,G,D], relative: bf16[B,H,G,R], relative_bank: bf16[E,R],
    offsets: i32[B,Pad], private_pages: i32[B], shared_keys: KVType[S,H,D],
    shared_values: KVType[S,H,D], keys: KVType[N,A,H,D], values: KVType[N,A,H,D],
    maximum: f32[B,H,G], normalizer: f32[B,H,G], weighted: f32[B,H,G,D],
    T: tcl.Axis, KVType: tcl.ElementType,
) -> bf16[B,H,G,D]:
    """Share physical FP8 pages and use the scalar tail's exact score and PV reductions."""
    tcl.static_assert(T.size == 1)
    tcl.static_assert(Pad.size == 64)
    Total = tcl.Axis(S.size + A.size)
    private_keys: KVType[B,A,H,D] = tcl.gather(keys, private_pages, N)
    private_values: KVType[B,A,H,D] = tcl.gather(values, private_pages, N)
    indices: i32[Total] = tcl.arange(Total)
    output: tcl.MutTensor[tcl.bf16,[B,H,G,D]] = tcl.scratchpad()
    for lane in tcl.range(0, B.size):
        lane_keys = tcl.index_read(private_keys, lane, axis=B)
        lane_values = tcl.index_read(private_values, lane, axis=B)
        packed_keys: KVType[Total,H,D] = tcl.concat([shared_keys, lane_keys], output_axis_at=(Total, 0))
        packed_values: KVType[Total,H,D] = tcl.concat([shared_values, lane_values], output_axis_at=(Total, 0))
        aligned = tcl.index_read(offsets, lane, axis=B)
        offset: i32[T] = tcl.slice(aligned, Pad, 0)
        ages_grid: i32[T,Total] = _ages(offset, indices)
        ages: i32[Total] = tcl.reshape(ages_grid)
        q = tcl.index_read(query, lane, axis=B)
        rel = tcl.index_read(relative, lane, axis=B)
        m = tcl.index_read(maximum, lane, axis=B)
        z = tcl.index_read(normalizer, lane, axis=B)
        w = tcl.index_read(weighted, lane, axis=B)
        _, new_sum, new_value = _packed_tile_with_ages(
            q, rel, relative_bank, ages, packed_keys, packed_values, m, z, w, KVType, True,
        )
        denominator: f32[H,G,D] = broadcast_to(new_sum, [H,G,D])
        result: bf16[H,G,D] = binary_div(new_value, denominator, output_type=tcl.bf16)
        tcl.index_write(output, lane, result, axis=B)
    return output
