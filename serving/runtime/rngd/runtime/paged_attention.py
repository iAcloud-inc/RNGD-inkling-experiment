from __future__ import annotations

import furiosa.tcl as tcl
from sdk6_chunk import chunk_stop,chunk_stop_after
from furiosa.kernels.common.attention.flash_attention import interleaving_rescale_and_add
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.math import (
    binary_div, elementwise_exp_diff, elementwise_max, elementwise_rescale_and_add, reduce_max, reduce_sum,
)
from furiosa.kernels.common.tensor import broadcast_to, typecast
from furiosa.tcl import core

from device_attention import SCALE, _ages, _attention_scores, _relative_indices


@tcl.tensor_operation
def _token_positions(offset, indices):
    return tcl.operation.addi(offset, indices)


@tcl.tensor_operation
def _aged_scores(qk):
    return tcl.operation.mulf(qk, SCALE)


@tcl.tensor_operation
def _quantize(tensor):
    value = tcl.fetch.typecast(tensor, tcl.f32)
    return tcl.commit.typecast(value, tcl.f8_e4)


@tcl.kernel
def _merge_attention_tile(
    masked: f32[H,G,S], values: bf16[S,H,D], max_state: f32[H,G], sum_state: f32[H,G],
    val_state: f32[H,G,D],
    split_heads: tcl.constexpr[bool],
) -> (f32[H,G], f32[H,G], f32[H,G,D]):
    current_max: f32[H,G] = reduce_max(masked, [S], output_type=tcl.f32)
    new_max: f32[H,G] = elementwise_max(max_state, current_max, output_type=tcl.f32)
    decay: f32[H,G] = elementwise_exp_diff(max_state, new_max, output_type=tcl.f32)
    exp: f32[H,G,S] = elementwise_exp_diff(masked, new_max, output_type=tcl.f32)
    current_sum: f32[H,G] = reduce_sum(exp, [S], output_type=tcl.f32)
    new_sum: f32[H,G] = elementwise_rescale_and_add(sum_state, decay, current_sum, output_type=tcl.f32)

    exp_bf16: bf16[H,G,S] = typecast(exp, tcl.bf16)
    if split_heads:
        Cluster = tcl.Axis(2)
        Head = tcl.Axis(H.size.div_exact(2))
        probs: bf16[Cluster,Head,G,S] = tcl.reshape(exp_bf16)
        split_value: bf16[S,Cluster,Head,D] = tcl.reshape(values)
        layout = tcl.context(layout={tcl.Cluster: Cluster})
        split_weighted = einsum_dpe_typed(probs, split_value, [Cluster,Head,G,D], tcl.f32, compiler_hints=layout)
        weighted: f32[H,G,D] = tcl.reshape(split_weighted)
    else:
        weighted = einsum_dpe_typed(exp_bf16, values, [H,G,D], tcl.f32)
    new_value: f32[H,G,D] = interleaving_rescale_and_add(val_state, weighted, decay, output_type=tcl.f32)
    return new_max, new_sum, new_value


@tcl.kernel
def _paged_tile(
    q: bf16[H, G, D], relative: bf16[H, G, R], relative_bank: bf16[E, R],
    query_pos: tcl.Tensor[tcl.i32, []], origin: tcl.Tensor[tcl.i32, []], page_ids: i32[P],
    k_cache: KVType[N, A, H, D], v_cache: KVType[N, A, H, D],
    m: f32[H, G], z: f32[H, G], numerator: f32[H, G, D],
    KVType: tcl.ElementType, split_heads: tcl.constexpr[bool],
) -> (f32[H, G], f32[H, G], f32[H, G, D]):
    S = tcl.Axis(P.size * A.size)
    k_pages: KVType[P, A, H, D] = tcl.gather(k_cache, page_ids, N)
    v_pages: KVType[P, A, H, D] = tcl.gather(v_cache, page_ids, N)
    k_packed: KVType[S, H, D] = tcl.reshape(k_pages)
    v_packed: KVType[S, H, D] = tcl.reshape(v_pages)
    new_max, new_z, updated = _packed_tile(q, relative, relative_bank, query_pos, origin, k_packed, v_packed,
                                             m, z, numerator, KVType, split_heads)
    return new_max, new_z, updated


@tcl.kernel
def _packed_tile(
    q: bf16[H, G, D], relative: bf16[H, G, R], relative_bank: bf16[E, R],
    query_pos: tcl.Tensor[tcl.i32, []], origin: tcl.Tensor[tcl.i32, []],
    k_packed: KVType[S, H, D], v_packed: KVType[S, H, D],
    m: f32[H, G], z: f32[H, G], numerator: f32[H, G, D],
    KVType: tcl.ElementType, split_heads: tcl.constexpr[bool],
) -> (f32[H, G], f32[H, G], f32[H, G, D]):
    offsets: i32[S] = tcl.arange(S)
    positions: i32[S] = _token_positions(origin, offsets)
    ages: i32[S] = _ages(query_pos, positions)
    new_max, new_z, updated = _packed_tile_with_ages(q, relative, relative_bank, ages, k_packed, v_packed,
                                                       m, z, numerator, KVType, split_heads)
    return new_max, new_z, updated


@tcl.kernel
def _packed_tile_with_ages(
    q: bf16[H,G,D], relative: bf16[H,G,R], bank: bf16[E,R], ages: i32[S],
    k_packed: KVType[S,H,D], v_packed: KVType[S,H,D], m: f32[H,G], z: f32[H,G], numerator: f32[H,G,D],
    KVType: tcl.ElementType, split_heads: tcl.constexpr[bool],
) -> (f32[H,G], f32[H,G], f32[H,G,D]):
    k: bf16[S,H,D] = typecast(k_packed, tcl.bf16)
    v: bf16[S,H,D] = typecast(v_packed, tcl.bf16)
    index: i32[S] = _relative_indices(ages, False, 0)
    profile: bf16[S, R] = tcl.gather(bank, index, E)
    if split_heads:
        Cluster = tcl.Axis(2)
        Head = tcl.Axis(H.size.div_exact(2))
        split_q: bf16[Cluster, Head, G, D] = tcl.reshape(q)
        split_k: bf16[S, Cluster, Head, D] = tcl.reshape(k)
        layout = tcl.context(layout={tcl.Cluster: Cluster})
        split_qk = einsum_dpe_typed(split_q, split_k, [Cluster, Head, G, S], tcl.f32, compiler_hints=layout)
        qk: f32[H, G, S] = tcl.reshape(split_qk)
    else:
        qk = einsum_dpe_typed(q, k, [H, G, S], tcl.f32)
    bias = einsum_dpe_typed(relative, profile, [H, G, S], tcl.bf16)
    masked: f32[H, G, S] = _attention_scores(qk, bias, ages)
    new_max, new_z, updated = _merge_attention_tile(masked, v, m, z, numerator, split_heads)
    return new_max, new_z, updated


@tcl.kernel
def paged_gqa(
    q: bf16[H, G, D], relative: bf16[H, G, R], sink: bf16[H, G], relative_bank: bf16[E, R],
    position: i32[T], page_table: i32[C, P], chunk_origins: i32[C],
    k_cache: KVType[N, A, H, D], v_cache: KVType[N, A, H, D], KVType: tcl.ElementType,
    chunk_size: tcl.constexpr[int], chunk_count: tcl.constexpr[int], split_heads: tcl.constexpr[bool] = False,
) -> bf16[H, G, D]:
    tcl.static_assert(T.size == 1)
    tcl.static_assert(C.size == chunk_count)
    tcl.static_assert(P.size * A.size == chunk_size)
    pos: tcl.Tensor[tcl.i32, []] = tcl.reshape(position)
    stop: tcl.Tensor[tcl.i32, []] = chunk_stop(pos,chunk_size)
    m: tcl.MutTensor[tcl.f32, [H, G]] = typecast(sink, tcl.f32)
    z: tcl.MutTensor[tcl.f32, [H, G]] = tcl.full(1.0)
    numerator: tcl.MutTensor[tcl.f32, [H, G, D]] = tcl.full(0.0)
    for i in tcl.range(0, stop):
        pages = tcl.index_read(page_table, i, axis=C)
        origin = tcl.index_read(chunk_origins, i, axis=C)
        new_max, new_z, updated = _paged_tile(q, relative, relative_bank, pos, origin, pages, k_cache, v_cache,
                                              m, z, numerator, KVType, split_heads)
        m.copy_(new_max)
        z.copy_(new_z)
        numerator.copy_(updated)
    denominator: f32[H, G, D] = broadcast_to(z, [H, G, D])
    return binary_div(numerator, denominator, output_type=tcl.bf16)


@tcl.kernel
def paged_gqa_tail(
    q: bf16[H, G, D], relative: bf16[H, G, R], relative_bank: bf16[E, R], position: i32[T],
    pages: i32[P], origin_row: i32[T],
    k_cache: KVType[N, A, H, D], v_cache: KVType[N, A, H, D],
    maximum: f32[H, G], normalizer: f32[H, G], weighted_value: f32[H, G, D],
    KVType: tcl.ElementType, chunk_size: tcl.constexpr[int], split_heads: tcl.constexpr[bool],
) -> bf16[H, G, D]:
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size * A.size == chunk_size)
    pos: tcl.Tensor[tcl.i32, []] = tcl.reshape(position)
    origin: tcl.Tensor[tcl.i32, []] = tcl.reshape(origin_row)
    _, new_z, updated = _paged_tile(q, relative, relative_bank, pos, origin, pages, k_cache, v_cache,
                                    maximum, normalizer, weighted_value, KVType, split_heads)
    denominator: f32[H, G, D] = broadcast_to(new_z, [H, G, D])
    return binary_div(updated, denominator, output_type=tcl.bf16)


@tcl.kernel
def paged_gqa_tail_offset_vector(
    q: bf16[H,G,D], relative: bf16[H,G,R], bank: bf16[E,R], offset: i32[T],
    pages: i32[P], k_cache: KVType[N,A,H,D], v_cache: KVType[N,A,H,D],
    maximum: f32[H,G], normalizer: f32[H,G], weighted: f32[H,G,D], KVType: tcl.ElementType,
    split_heads: tcl.constexpr[bool],
) -> bf16[H,G,D]:
    tcl.static_assert(T.size == 1)
    S = tcl.Axis(P.size * A.size)
    indices: i32[S] = tcl.arange(S)
    tiled_ages: i32[T,S] = _ages(offset, indices)
    ages: i32[S] = tcl.reshape(tiled_ages)
    return paged_gqa_tail_prepared_ages(q, relative, bank, ages, pages, k_cache, v_cache,
                                         maximum, normalizer, weighted, KVType, split_heads)


@tcl.kernel
def paged_gqa_tail_prepared_ages(
    q: bf16[H,G,D], relative: bf16[H,G,R], bank: bf16[E,R], ages: i32[S],
    pages: i32[P], k_cache: KVType[N,A,H,D], v_cache: KVType[N,A,H,D],
    maximum: f32[H,G], normalizer: f32[H,G], weighted: f32[H,G,D], KVType: tcl.ElementType,
    split_heads: tcl.constexpr[bool],
) -> bf16[H,G,D]:
    tcl.static_assert(S.size == P.size * A.size)
    key_pages: KVType[P,A,H,D] = tcl.gather(k_cache, pages, N)
    val_pages: KVType[P,A,H,D] = tcl.gather(v_cache, pages, N)
    keys: KVType[S,H,D] = tcl.reshape(key_pages)
    values: KVType[S,H,D] = tcl.reshape(val_pages)
    _, new_z, updated = _packed_tile_with_ages(q, relative, bank, ages, keys, values,
                                               maximum, normalizer, weighted, KVType, split_heads)
    denominator: f32[H,G,D] = broadcast_to(new_z, [H,G,D])
    return binary_div(updated, denominator, output_type=tcl.bf16)


@tcl.kernel
def paged_gqa_tail_vector_ages(
    q: bf16[H,G,D], relative: bf16[H,G,R], bank: bf16[E,R], position: i32[T],
    pages: i32[P], origin: i32[T], k_cache: KVType[N,A,H,D], v_cache: KVType[N,A,H,D],
    maximum: f32[H,G], normalizer: f32[H,G], weighted: f32[H,G,D], KVType: tcl.ElementType,
    split_heads: tcl.constexpr[bool],
) -> bf16[H,G,D]:
    offset: i32[T] = _ages(position, origin)
    return paged_gqa_tail_offset_vector(q, relative, bank, offset, pages, k_cache, v_cache,
                                       maximum, normalizer, weighted, KVType, split_heads)


@tcl.kernel
def paged_gqa_tail_fresh(
    q: bf16[H,G,D], relative: bf16[H,G,R], bank: bf16[E,R], position: i32[T],
    pages: i32[P], origin_row: i32[T], k_cache: KVType[N,A,H,D], v_cache: KVType[N,A,H,D],
    maximum: f32[H,G], normalizer: f32[H,G], weighted: f32[H,G,D],
    fresh_key: KVType[T,H,D], fresh_value: KVType[T,H,D], KVType: tcl.ElementType,
    split_heads: tcl.constexpr[bool],
) -> bf16[H,G,D]:
    tcl.static_assert(T.size == 1)
    S = tcl.Axis(P.size * A.size)
    key_pages: KVType[P,A,H,D] = tcl.gather(k_cache, pages, N)
    val_pages: KVType[P,A,H,D] = tcl.gather(v_cache, pages, N)
    gathered_keys: KVType[S,H,D] = tcl.reshape(key_pages)
    gathered_vals: KVType[S,H,D] = tcl.reshape(val_pages)
    offset: i32[T] = _ages(position, origin_row)

    keys = tcl.scatter(fresh_key, offset, S, init=gathered_keys)
    values = tcl.scatter(fresh_value, offset, S, init=gathered_vals)
    pos: tcl.Tensor[tcl.i32, []] = tcl.reshape(position)
    origin: tcl.Tensor[tcl.i32, []] = tcl.reshape(origin_row)
    _, new_z, updated = _packed_tile(q, relative, bank, pos, origin, keys, values,
                                    maximum, normalizer, weighted, KVType, split_heads)
    denominator: f32[H,G,D] = broadcast_to(new_z, [H,G,D])
    return binary_div(updated, denominator, output_type=tcl.bf16)


@tcl.kernel
def paged_gqa_tail_grouped(
    q: bf16[B,H,G,D], relative: bf16[B,H,G,R], bank: bf16[E,R], positions: i32[B],
    pages: i32[B,P], origin_row: i32[T], k_cache: KVType[N,A,H,D], v_cache: KVType[N,A,H,D],
    maximum: f32[B,H,G], normalizer: f32[B,H,G], weighted: f32[B,H,G,D],
    KVType: tcl.ElementType, split_heads: tcl.constexpr[bool],
) -> bf16[B,H,G,D]:
    tcl.static_assert(T.size == 1)
    origin: tcl.Tensor[tcl.i32, []] = tcl.reshape(origin_row)
    out: tcl.MutTensor[tcl.bf16, [B,H,G,D]] = tcl.scratchpad()
    for lane in tcl.range(0, B.size):
        pos = tcl.index_read(positions, lane, axis=B)
        lane_pages = tcl.index_read(pages, lane, axis=B)
        query = tcl.index_read(q, lane, axis=B)
        rel = tcl.index_read(relative, lane, axis=B)
        m = tcl.index_read(maximum, lane, axis=B)
        z = tcl.index_read(normalizer, lane, axis=B)
        w = tcl.index_read(weighted, lane, axis=B)
        _, new_z, updated = _paged_tile(query, rel, bank, pos, origin, lane_pages, k_cache, v_cache,
                                        m, z, w, KVType, split_heads)
        denominator: f32[H,G,D] = broadcast_to(new_z, [H,G,D])
        result: bf16[H,G,D] = binary_div(updated, denominator, output_type=tcl.bf16)
        tcl.index_write(out, lane, result, axis=B)
    return out


@tcl.kernel
def paged_gqa_continue(
    q: bf16[H,G,D], relative: bf16[H,G,R], relative_bank: bf16[E,R],
    position: i32[T], shared_chunks: i32[T], page_table: i32[C,P], chunk_origins: i32[C],
    k_cache: KVType[N,A,H,D], v_cache: KVType[N,A,H,D],
    maximum: f32[H,G], normalizer: f32[H,G], weighted_value: f32[H,G,D],
    KVType: tcl.ElementType, chunk_size: tcl.constexpr[int], split_heads: tcl.constexpr[bool],
) -> bf16[H,G,D]:
    """Finish each lane's private chunks using the shared online-softmax state."""
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size * A.size == chunk_size)
    pos: tcl.Tensor[tcl.i32, []] = tcl.reshape(position)
    start: tcl.Tensor[tcl.i32, []] = tcl.reshape(shared_chunks)
    count: tcl.Tensor[tcl.i32, []] = chunk_stop_after(pos,start,chunk_size)
    m: tcl.MutTensor[tcl.f32,[H,G]] = tcl.scratchpad()
    z: tcl.MutTensor[tcl.f32,[H,G]] = tcl.scratchpad()
    numerator: tcl.MutTensor[tcl.f32,[H,G,D]] = tcl.scratchpad()
    m.copy_(maximum)
    z.copy_(normalizer)
    numerator.copy_(weighted_value)
    for i in tcl.range(0, count):
        pages = tcl.index_read(page_table, i, axis=C)
        origin = tcl.index_read(chunk_origins, i, axis=C)
        new_max, new_z, updated = _paged_tile(q, relative, relative_bank, pos, origin, pages, k_cache, v_cache,
                                              m, z, numerator, KVType, split_heads)
        m.copy_(new_max)
        z.copy_(new_z)
        numerator.copy_(updated)
    denominator: f32[H,G,D] = broadcast_to(z, [H,G,D])
    return binary_div(numerator, denominator, output_type=tcl.bf16)


@tcl.kernel
def _contiguous_single_tile(
    q: bf16[H, G, D], relative: bf16[H, G, R], bank: bf16[E, R],
    position: tcl.Tensor[tcl.i32, []], origin: tcl.Tensor[tcl.i32, []],
    key_bytes: KVType[S, H, D], value_bytes: KVType[S, H, D],
    maximum: f32[H, G], normalizer: f32[H, G], numerator: f32[H, G, D], KVType: tcl.ElementType,
) -> (f32[H, G], f32[H, G], f32[H, G, D]):
    Cluster = tcl.Axis(2)
    Head = tcl.Axis(H.size.div_exact(2))
    keys: bf16[S, H, D] = typecast(key_bytes, tcl.bf16)
    values: bf16[S, H, D] = typecast(value_bytes, tcl.bf16)
    offsets: i32[S] = tcl.arange(S)
    tokens: i32[S] = _token_positions(origin, offsets)
    ages: i32[S] = _ages(position, tokens)
    indices: i32[S] = _relative_indices(ages, False, 0)
    bias_vectors: bf16[S, R] = tcl.gather(bank, indices, E)
    q_shards: bf16[Cluster, Head, G, D] = tcl.reshape(q)
    k_shards: bf16[S, Cluster, Head, D] = tcl.reshape(keys)
    layout = tcl.context(layout={tcl.Cluster: Cluster})
    projected = einsum_dpe_typed(q_shards, k_shards, [Cluster, Head, G, S], tcl.f32, compiler_hints=layout)
    qk: f32[H, G, S] = tcl.reshape(projected)
    bias = einsum_dpe_typed(relative, bias_vectors, [H, G, S], tcl.bf16)
    scores: f32[H, G, S] = _attention_scores(qk, bias, ages)
    new_max, new_sum, new_value = _merge_attention_tile(scores, values, maximum, normalizer, numerator, True)
    return new_max, new_sum, new_value


@tcl.kernel
def contiguous_single_prefix(
    q: bf16[H, G, D], relative: bf16[H, G, R], sink: bf16[H, G], bank: bf16[E, R],
    position: i32[T], contiguous_count: i32[T], origins: i32[C],
    keys: KVType[C, S, H, D], values: KVType[C, S, H, D], KVType: tcl.ElementType,
) -> (f32[H, G], f32[H, G], f32[H, G, D]):
    """Read sealed contiguous tiles with the one-request paged GQA arithmetic."""
    tcl.static_assert(T.size == 1)
    pos: tcl.Tensor[tcl.i32, []] = tcl.reshape(position)
    count: tcl.Tensor[tcl.i32, []] = tcl.reshape(contiguous_count)
    maximum: tcl.MutTensor[tcl.f32, [H, G]] = typecast(sink, tcl.f32)
    normalizer: tcl.MutTensor[tcl.f32, [H, G]] = tcl.full(1.0)
    numerator: tcl.MutTensor[tcl.f32, [H, G, D]] = tcl.full(0.0)
    for index in tcl.range(0, count):
        key_tile = tcl.index_read(keys, index, axis=C)
        value_tile = tcl.index_read(values, index, axis=C)
        origin = tcl.index_read(origins, index, axis=C)
        m, z, v = _contiguous_single_tile(q, relative, bank, pos, origin, key_tile, value_tile,
                                          maximum, normalizer, numerator, KVType)
        maximum.copy_(m)
        normalizer.copy_(z)
        numerator.copy_(v)
    return maximum, normalizer, numerator


@tcl.kernel
def _shared_attention_tile(
    q: bf16[B,H,G,D], relative: bf16[B,H,G,R], relative_bank: bf16[E,R],
    query_pos: tcl.Tensor[tcl.i32, []], origin: tcl.Tensor[tcl.i32, []],
    k_packed: KVType[S,H,D], v_packed: KVType[S,H,D],
    m: f32[B,H,G], z: f32[B,H,G], numerator: f32[B,H,G,D],
    KVType: tcl.ElementType, old_prefix: tcl.constexpr[bool],
) -> (f32[B,H,G], f32[B,H,G], f32[B,H,G,D]):
    Cluster = tcl.Axis(2)
    Head = tcl.Axis(H.size.div_exact(2))
    q_split: bf16[B,Cluster,Head,G,D] = tcl.reshape(q)
    layout = tcl.context(layout={tcl.Cluster: Cluster})
    raw_k: KVType[S,Cluster,Head,D] = tcl.reshape(k_packed)
    raw_v: KVType[S,Cluster,Head,D] = tcl.reshape(v_packed)
    k: bf16[S,Cluster,Head,D] = typecast(raw_k, tcl.bf16)
    v: bf16[S,Cluster,Head,D] = typecast(raw_v, tcl.bf16)
    split_qk = einsum_dpe_typed(q_split, k, [B,Cluster,Head,G,S], tcl.f32, compiler_hints=layout)
    qk: f32[B,H,G,S] = tcl.reshape(split_qk)
    if old_prefix:

        masked: f32[B,H,G,S] = _aged_scores(qk)
    else:
        offsets: i32[S] = tcl.arange(S)
        positions: i32[S] = _token_positions(origin, offsets)
        ages: i32[S] = _ages(query_pos, positions)
        index: i32[S] = _relative_indices(ages, False, 0)
        profile: bf16[S,R] = tcl.gather(relative_bank, index, E)
        bias = einsum_dpe_typed(relative, profile, [B,H,G,S], tcl.bf16)
        masked: f32[B,H,G,S] = _attention_scores(qk, bias, ages)
    current_max: f32[B,H,G] = reduce_max(masked, [S], output_type=tcl.f32)
    new_max: f32[B,H,G] = elementwise_max(m, current_max, output_type=tcl.f32)
    decay: f32[B,H,G] = elementwise_exp_diff(m, new_max, output_type=tcl.f32)
    exp: f32[B,H,G,S] = elementwise_exp_diff(masked, new_max, output_type=tcl.f32)
    current_sum: f32[B,H,G] = reduce_sum(exp, [S], output_type=tcl.f32)
    new_sum: f32[B,H,G] = elementwise_rescale_and_add(z, decay, current_sum, output_type=tcl.f32)
    exp_bf16: bf16[B,H,G,S] = typecast(exp, tcl.bf16)
    probs: bf16[B,Cluster,Head,G,S] = tcl.reshape(exp_bf16)
    split_weighted = einsum_dpe_typed(probs, v, [B,Cluster,Head,G,D], tcl.f32, compiler_hints=layout)
    weighted: f32[B,H,G,D] = tcl.reshape(split_weighted)
    updated: f32[B,H,G,D] = interleaving_rescale_and_add(numerator, weighted, decay, output_type=tcl.f32)
    return new_max, new_sum, updated


@tcl.kernel
def paged_shared_prefix(
    q: bf16[B,H,G,D], relative: bf16[B,H,G,R], sink: bf16[B,H,G], relative_bank: bf16[E,R],
    position: i32[T], shared_chunks: i32[T], page_table: i32[C,P], chunk_origins: i32[C],
    k_cache: KVType[N,A,H,D], v_cache: KVType[N,A,H,D], KVType: tcl.ElementType,
) -> (f32[B,H,G], f32[B,H,G], f32[B,H,G,D]):
    """Read each shared KV tile once and return the state for each lane's private tail."""
    tcl.static_assert(T.size == 1)
    S = tcl.Axis(P.size * A.size)
    query_pos: tcl.Tensor[tcl.i32, []] = tcl.reshape(position)
    stop: tcl.Tensor[tcl.i32, []] = tcl.reshape(shared_chunks)
    m: tcl.MutTensor[tcl.f32,[B,H,G]] = typecast(sink, tcl.f32)
    z: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.full(1.0)
    numerator: tcl.MutTensor[tcl.f32,[B,H,G,D]] = tcl.full(0.0)
    for i in tcl.range(0, stop):
        page_ids = tcl.index_read(page_table, i, axis=C)
        k_pages: KVType[P,A,H,D] = tcl.gather(k_cache, page_ids, N)
        v_pages: KVType[P,A,H,D] = tcl.gather(v_cache, page_ids, N)
        keys: KVType[S,H,D] = tcl.reshape(k_pages)
        values: KVType[S,H,D] = tcl.reshape(v_pages)
        origin = tcl.index_read(chunk_origins, i, axis=C)
        new_max, new_z, updated = _shared_attention_tile(q, relative, relative_bank, query_pos, origin,
                                                        keys, values, m, z, numerator, KVType, False)
        m.copy_(new_max)
        z.copy_(new_z)
        numerator.copy_(updated)
    return m, z, numerator


@tcl.kernel
def contiguous_gqa_prefix(
    q: bf16[B,H,G,D], relative: bf16[B,H,G,R], sink: bf16[B,H,G], relative_bank: bf16[E,R],
    position: i32[T], complete_chunks: i32[T], chunk_origins: i32[C],
    k_cache: KVType[C,S,H,D], v_cache: KVType[C,S,H,D], KVType: tcl.ElementType,
    old_prefix: tcl.constexpr[bool] = False,
) -> (f32[B,H,G], f32[B,H,G], f32[B,H,G,D]):
    """Stream an ordered run of complete physical tiles before applying the paged tail."""
    tcl.static_assert(T.size == 1)
    query_pos: tcl.Tensor[tcl.i32, []] = tcl.reshape(position)
    stop: tcl.Tensor[tcl.i32, []] = tcl.reshape(complete_chunks)
    m: tcl.MutTensor[tcl.f32,[B,H,G]] = typecast(sink, tcl.f32)
    z: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.full(1.0)
    numerator: tcl.MutTensor[tcl.f32,[B,H,G,D]] = tcl.full(0.0)
    for i in tcl.range(0, stop):
        keys = tcl.index_read(k_cache, i, axis=C)
        values = tcl.index_read(v_cache, i, axis=C)
        origin = tcl.index_read(chunk_origins, i, axis=C)
        new_max, new_z, updated = _shared_attention_tile(q, relative, relative_bank, query_pos, origin,
                                                        keys, values, m, z, numerator, KVType, old_prefix)
        m.copy_(new_max)
        z.copy_(new_z)
        numerator.copy_(updated)
    return m, z, numerator


from device_attention import _gate_output
@tcl.kernel
def _mega_finish(x:bf16[H,G,D],gate:bf16[H,G,D],w:bf16[X,H,G,D])->bf16[X]:
    gated:bf16[H,G,D]=_gate_output(x,gate)
    return einsum_dpe_typed(gated,w,[X],tcl.bf16)
@tcl.kernel
def full_finish(q: bf16[H,G,D], rel: bf16[H,G,R], sink: bf16[H,G], bank: bf16[E,R],
                pos:i32[T],table:i32[C,P],origins:i32[C],keys: KVType[N,A,H,D],values: KVType[N,A,H,D],
                gate:bf16[H,G,D],w:bf16[X,H,G,D], KVType:tcl.ElementType,
                chunk:tcl.constexpr[int],chunks:tcl.constexpr[int])->bf16[X]:
    x:bf16[H,G,D]=paged_gqa(q,rel,sink,bank,pos,table,origins,keys,values,KVType,chunk,chunks,True)
    return _mega_finish(x,gate,w)
