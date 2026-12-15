from __future__ import annotations

import furiosa.tcl as tcl
from sdk6_chunk import chunk_stop,chunk_stop_after
from furiosa.tcl import core
from furiosa.kernels.common.attention.flash_attention import interleaving_rescale_and_add
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.math import (
    binary_div, elementwise_exp_diff, elementwise_max, elementwise_rescale_and_add, reduce_max, reduce_sum,
)
from furiosa.kernels.common.tensor import broadcast_to, typecast

from paged_partial_tail import _tail_scores


@tcl.kernel
def causal_prefill_gqa(
    query: bf16[B,H,G,D], relative: bf16[B,H,G,R], sink: bf16[B,H,G], bank: bf16[E,R],
    positions: i32[B], last_position: i32[T], page_table: i32[C,P], origins: i32[C],
    keys: KVType[N,A,H,D], values: KVType[N,A,H,D], KVType: tcl.ElementType, chunk_size: tcl.constexpr[int],
) -> bf16[B,H,G,D]:
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size * A.size == chunk_size)
    S = tcl.Axis(P.size * A.size)
    Cluster = tcl.Axis(2)
    Head = tcl.Axis(H.size.div_exact(2))
    layout = tcl.context(layout={tcl.Cluster: Cluster})
    last: tcl.Tensor[tcl.i32, []] = tcl.reshape(last_position)
    stop: tcl.Tensor[tcl.i32, []] = chunk_stop(last,chunk_size)
    offsets: i32[S] = tcl.arange(S)
    q: bf16[B,Cluster,Head,G,D] = tcl.reshape(query)
    maximum: tcl.MutTensor[tcl.f32,[B,H,G]] = typecast(sink,tcl.f32)
    denominator: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.full(1.0)
    numerator: tcl.MutTensor[tcl.f32,[B,H,G,D]] = tcl.full(0.0)
    for tile in tcl.range(0,stop):
        pages = tcl.index_read(page_table,tile,axis=C)
        origin = tcl.index_read(origins,tile,axis=C)
        packed_k: KVType[P,A,H,D] = tcl.gather(keys,pages,N)
        packed_v: KVType[P,A,H,D] = tcl.gather(values,pages,N)
        key: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_k,tcl.bf16))
        value: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_v,tcl.bf16))
        product = einsum_dpe_typed(q,key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        raw: f32[B,H,G,S] = tcl.reshape(product)
        scores = _tail_scores(raw,relative,bank,positions,origin,offsets)
        tile_max = reduce_max(scores,[S],output_type=tcl.f32)
        new_max = elementwise_max(maximum,tile_max,output_type=tcl.f32)
        rescale = elementwise_exp_diff(maximum,new_max,output_type=tcl.f32)
        prob = elementwise_exp_diff(scores,new_max,output_type=tcl.f32)
        subtotal = reduce_sum(prob,[S],output_type=tcl.f32)
        p: bf16[B,Cluster,Head,G,S] = tcl.reshape(typecast(prob,tcl.bf16))
        tile_value = einsum_dpe_typed(p,value,[B,Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
        weighted: f32[B,H,G,D] = tcl.reshape(tile_value)
        new_denominator = elementwise_rescale_and_add(denominator,rescale,subtotal,output_type=tcl.f32)
        new_numerator = interleaving_rescale_and_add(numerator,weighted,rescale,output_type=tcl.f32)
        maximum.copy_(new_max)
        denominator.copy_(new_denominator)
        numerator.copy_(new_numerator)
    expanded: f32[B,H,G,D] = broadcast_to(denominator,[B,H,G,D])
    return binary_div(numerator,expanded,output_type=tcl.bf16)
