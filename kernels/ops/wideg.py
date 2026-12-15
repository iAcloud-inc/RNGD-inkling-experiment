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

from fastg import _offset,_limit,_token_positions,_ages,_attention_scores

from paged_attention import _aged_scores

@core.imperative
def _cutoff(at:tcl.i32[N])->tcl.i32[N]:
    cut:tcl.i32[N]=core.scratchpad()
    for n in range(N):
        p:tcl.i32=at[n]
        end:tcl.i32=p-1023
        if end<0:end=0
        cut[n]=end//Step
    return cut

@tcl.kernel
def tiled_scores(qk:f32[B,H,G,S],rel:bf16[B,H,G,R],bank:bf16[E,W,R],positions:i32[B],
                 origin:tcl.Tensor[tcl.i32,[]],offsets:i32[S])->f32[B,H,G,S]:
    Group=tcl.Axis(S.size.div_exact(W.size))
    base:i32[S]=_token_positions(origin,offsets)
    ages:i32[B,S]=_ages(positions,base)
    blocks:i32[B,Group,W]=tcl.reshape(ages)
    first:i32[B,Group]=tcl.slice(blocks,W,0)
    idx:i32[B,Group]=_limit(first,E.size-1)
    rows:bf16[B,Group,W,R]=tcl.gather(bank,idx,E)
    profile:bf16[B,S,R]=tcl.reshape(rows)
    logits:bf16[B,H,G,S]=einsum_dpe_typed(rel,profile,[B,H,G,S],tcl.bf16)
    masked:f32[B,H,G,S]=_attention_scores(qk,logits,ages)
    return masked

@tcl.kernel
def unified(
    query: bf16[B,H,G,D], relative: bf16[B,H,G,R], sink: bf16[B,H,G], bank: bf16[E,W,R],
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
    first_b:i32[T]=tcl.slice(positions,B,0,output_axis=T)
    stop_vec=core.call(_cutoff,first_b,Step=chunk_size)
    older:tcl.Tensor[tcl.i32,[]]=tcl.reshape(stop_vec)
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
        scores = tiled_scores(raw,relative,bank,positions,origin,offsets)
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

@tcl.kernel
def grouped(
    query: bf16[B,H,G,D], relative: bf16[B,H,G,R], sink: bf16[B,H,G], bank: bf16[E,W,R],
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
    first_b:i32[T]=tcl.slice(positions,B,0,output_axis=T)
    stop_vec=core.call(_cutoff,first_b,Step=chunk_size)
    older:tcl.Tensor[tcl.i32,[]]=tcl.reshape(stop_vec)
    offsets: i32[S] = tcl.arange(S)
    q: bf16[B,Cluster,Head,G,D] = tcl.reshape(query)
    maximum: tcl.MutTensor[tcl.f32,[B,H,G]] = typecast(sink,tcl.f32)
    denominator: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.full(1.0)
    numerator: tcl.MutTensor[tcl.f32,[B,H,G,D]] = tcl.full(0.0)
    for tile in tcl.range(0,older):
        pages = tcl.index_read(page_table,tile,axis=C)
        origin = tcl.index_read(origins,tile,axis=C)
        packed_k: KVType[P,A,H,D] = tcl.gather(keys,pages,N)
        packed_v: KVType[P,A,H,D] = tcl.gather(values,pages,N)
        key: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_k,tcl.bf16))
        value: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_v,tcl.bf16))
        product = einsum_dpe_typed(q,key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        raw: f32[B,H,G,S] = tcl.reshape(product)
        scores:f32[B,H,G,S]=_aged_scores(raw)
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
    count_after:tcl.Tensor[tcl.i32,[]]=chunk_stop_after(last,older,chunk_size)
    for j in tcl.range(0,count_after,static_limit=3):
        posvec=core.call(_offset,stop_vec,j)
        tile:tcl.Tensor[tcl.i32,[]]=tcl.reshape(posvec)
        pages = tcl.index_read(page_table,tile,axis=C)
        origin = tcl.index_read(origins,tile,axis=C)
        packed_k: KVType[P,A,H,D] = tcl.gather(keys,pages,N)
        packed_v: KVType[P,A,H,D] = tcl.gather(values,pages,N)
        key: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_k,tcl.bf16))
        value: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_v,tcl.bf16))
        product = einsum_dpe_typed(q,key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        raw: f32[B,H,G,S] = tcl.reshape(product)
        scores = tiled_scores(raw,relative,bank,positions,origin,offsets)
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

@tcl.kernel
def oldbatch(
    query: bf16[B,H,G,D], sink: bf16[B,H,G], 
    first_position: i32[T], page_table: i32[C,P], 
    keys: KVType[N,A,H,D], values: KVType[N,A,H,D], KVType: tcl.ElementType, chunk_size: tcl.constexpr[int],
) -> (f32[B,H,G],f32[B,H,G],f32[B,H,G,D]):
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size * A.size == chunk_size)
    S = tcl.Axis(P.size * A.size)
    Cluster = tcl.Axis(2)
    Head = tcl.Axis(H.size.div_exact(2))
    layout = tcl.context(layout={tcl.Cluster: Cluster})
    stop_vec=core.call(_cutoff,first_position,Step=chunk_size)
    older:tcl.Tensor[tcl.i32,[]]=tcl.reshape(stop_vec)
    q: bf16[B,Cluster,Head,G,D] = tcl.reshape(query)
    maximum: tcl.MutTensor[tcl.f32,[B,H,G]] = typecast(sink,tcl.f32)
    denominator: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.full(1.0)
    numerator: tcl.MutTensor[tcl.f32,[B,H,G,D]] = tcl.full(0.0)
    for tile in tcl.range(0,older):
        pages = tcl.index_read(page_table,tile,axis=C)
        packed_k: KVType[P,A,H,D] = tcl.gather(keys,pages,N)
        packed_v: KVType[P,A,H,D] = tcl.gather(values,pages,N)
        key: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_k,tcl.bf16))
        value: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_v,tcl.bf16))
        product = einsum_dpe_typed(q,key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        raw: f32[B,H,G,S] = tcl.reshape(product)
        scores:f32[B,H,G,S]=_aged_scores(raw)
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
    return maximum,denominator,numerator

@tcl.kernel
def tailbatch(
    query: bf16[B,H,G,D], relative: bf16[B,H,G,R], bank: bf16[E,W,R],
    positions: i32[B], last_position: i32[T], page_table: i32[C,P], origins: i32[C],
    keys: KVType[N,A,H,D], values: KVType[N,A,H,D], m0:f32[B,H,G],z0:f32[B,H,G],n0:f32[B,H,G,D],KVType: tcl.ElementType, chunk_size: tcl.constexpr[int],
) -> bf16[B,H,G,D]:
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size * A.size == chunk_size)
    S = tcl.Axis(P.size * A.size)
    Cluster = tcl.Axis(2)
    Head = tcl.Axis(H.size.div_exact(2))
    layout = tcl.context(layout={tcl.Cluster: Cluster})
    last: tcl.Tensor[tcl.i32, []] = tcl.reshape(last_position)
    stop: tcl.Tensor[tcl.i32, []] = chunk_stop(last,chunk_size)
    first_b:i32[T]=tcl.slice(positions,B,0,output_axis=T)
    stop_vec=core.call(_cutoff,first_b,Step=chunk_size)
    older:tcl.Tensor[tcl.i32,[]]=tcl.reshape(stop_vec)
    offsets: i32[S] = tcl.arange(S)
    q: bf16[B,Cluster,Head,G,D] = tcl.reshape(query)
    maximum: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.scratchpad()
    denominator: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.scratchpad()
    numerator: tcl.MutTensor[tcl.f32,[B,H,G,D]] = tcl.scratchpad()
    maximum.copy_(m0)
    denominator.copy_(z0)
    numerator.copy_(n0)
    count_after:tcl.Tensor[tcl.i32,[]]=chunk_stop_after(last,older,chunk_size)
    for j in tcl.range(0,count_after,static_limit=3):
        posvec=core.call(_offset,stop_vec,j)
        tile:tcl.Tensor[tcl.i32,[]]=tcl.reshape(posvec)
        pages = tcl.index_read(page_table,tile,axis=C)
        origin = tcl.index_read(origins,tile,axis=C)
        packed_k: KVType[P,A,H,D] = tcl.gather(keys,pages,N)
        packed_v: KVType[P,A,H,D] = tcl.gather(values,pages,N)
        key: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_k,tcl.bf16))
        value: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_v,tcl.bf16))
        product = einsum_dpe_typed(q,key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        raw: f32[B,H,G,S] = tcl.reshape(product)
        scores = tiled_scores(raw,relative,bank,positions,origin,offsets)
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

