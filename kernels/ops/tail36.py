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

from phaseg import _quant,small,merge

@core.imperative
def from_tile(tile:tcl.i32[N])->tcl.i32[N]:
    result:tcl.i32[N]=core.scratchpad()
    for n in range(N):
        i:tcl.i32=tile[n]
        result[n]=i*Width
    return result

@core.imperative
def older_start(pos:tcl.i32[N])->tcl.i32[N]:
    result:tcl.i32[N]=core.scratchpad()
    for n in range(N):
        i:tcl.i32=pos[n]
        available:tcl.i32=i-1023
        if available<0:
            available=0
        group:tcl.i32=available//4096
        result[n]=group*Parts
    return result

@core.imperative
def mid_count(first:tcl.i32[N])->tcl.i32[N]:
    result:tcl.i32[N]=core.scratchpad()
    for n in range(N):
        start:tcl.i32=first[n]
        use:tcl.i32=start-1023
        if use<0:use=0
        older:tcl.i32=use//4096
        already:tcl.i32=older*4096
        end:tcl.i32=use-already
        result[n]=end//Width
    return result

from pv35 import probability35,undo35

@tcl.kernel
def edgevpa(
    query: bf16[B,H,G,D], relative: bf16[B,H,G,R], bank: bf16[E,W,R],
    positions: i32[B], last_position: i32[T], page_table: i32[C,P], origins: i32[C],
    keys: KVType[N,A,H,D], values: KVType[N,A,H,D], m0:f32[B,H,G],z0:f32[B,H,G],n0:f32[B,H,G,D],KVType: tcl.ElementType, chunk_size: tcl.constexpr[int],
) -> bf16[B,H,G,D]:
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size * A.size == chunk_size)
    C0=tcl.Axis(512)
    P0=tcl.Axis(1)
    ids:i32[C0,P0]=tcl.reshape(page_table)
    S = tcl.Axis(256)
    Cluster = tcl.Axis(2)
    Head = tcl.Axis(H.size.div_exact(2))
    layout = tcl.context(layout={tcl.Cluster: Cluster})
    last: tcl.Tensor[tcl.i32, []] = tcl.reshape(last_position)
    stop: tcl.Tensor[tcl.i32, []] = chunk_stop(last,chunk_size)
    first_b:i32[T]=tcl.slice(positions,B,0,output_axis=T)
    stop_vec=core.call(older_start,first_b,Parts=16)
    v2=core.call(_cutoff,first_b,Step=256)
    step_mid=core.call(mid_count,first_b,Width=256)
    limit_mid:tcl.Tensor[tcl.i32,[]]=tcl.reshape(step_mid)
    older:tcl.Tensor[tcl.i32,[]]=tcl.reshape(v2)
    offsets: i32[S] = tcl.arange(S)
    q: bf16[B,Cluster,Head,G,D] = tcl.reshape(query)
    maximum: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.scratchpad()
    denominator: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.scratchpad()
    numerator: tcl.MutTensor[tcl.f32,[B,H,G,D]] = tcl.scratchpad()
    maximum.copy_(m0)
    denominator.copy_(z0)
    numerator.copy_(n0)
    count_after:tcl.Tensor[tcl.i32,[]]=chunk_stop_after(last,older,256)
    for jj in tcl.range(0,limit_mid,static_limit=16):
        mid_posvec=core.call(_offset,stop_vec,jj)
        mid_tile:tcl.Tensor[tcl.i32,[]]=tcl.reshape(mid_posvec)
        mid_pages = tcl.index_read(ids,mid_tile,axis=C0)
        mid_packed_k: KVType[P0,A,H,D] = tcl.gather(keys,mid_pages,N)
        mid_packed_v: KVType[P0,A,H,D] = tcl.gather(values,mid_pages,N)
        mid_key: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(mid_packed_k,tcl.bf16))
        mid_value: f8_e4[S,Cluster,Head,D] = tcl.reshape(mid_packed_v)
        mid_product = einsum_dpe_typed(q,mid_key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        mid_raw: f32[B,H,G,S] = tcl.reshape(mid_product)
        mid_scores:f32[B,H,G,S]=_aged_scores(mid_raw)
        mid_tile_max = reduce_max(mid_scores,[S],output_type=tcl.f32)
        mid_new_max = elementwise_max(maximum,mid_tile_max,output_type=tcl.f32)
        mid_rescale = elementwise_exp_diff(maximum,mid_new_max,output_type=tcl.f32)
        mid_prob = elementwise_exp_diff(mid_scores,mid_new_max,output_type=tcl.f32)
        mid_subtotal = reduce_sum(mid_prob,[S],output_type=tcl.f32)
        mid_p: f8_e4[B,Cluster,Head,G,S] = tcl.reshape(probability35(mid_prob))
        mid_tile_value = einsum_dpe_typed(mid_p,mid_value,[B,Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
        mid_before: f32[B,H,G,D] = tcl.reshape(mid_tile_value)
        mid_weighted: f32[B,H,G,D] = undo35(mid_before)
        mid_new_denominator = elementwise_rescale_and_add(denominator,mid_rescale,mid_subtotal,output_type=tcl.f32)
        mid_new_numerator = interleaving_rescale_and_add(numerator,mid_weighted,mid_rescale,output_type=tcl.f32)
        maximum.copy_(mid_new_max)
        denominator.copy_(mid_new_denominator)
        numerator.copy_(mid_new_numerator)

    for j in tcl.range(0,count_after,static_limit=6):
        posvec=core.call(_offset,v2,j)
        tile:tcl.Tensor[tcl.i32,[]]=tcl.reshape(posvec)
        pages = tcl.index_read(ids,tile,axis=C0)
        origin_v=core.call(from_tile,posvec,Width=256)
        origin:tcl.Tensor[tcl.i32,[]]=tcl.reshape(origin_v)
        packed_k: KVType[P0,A,H,D] = tcl.gather(keys,pages,N)
        packed_v: KVType[P0,A,H,D] = tcl.gather(values,pages,N)
        key: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_k,tcl.bf16))
        value: f8_e4[S,Cluster,Head,D] = tcl.reshape(packed_v)
        product = einsum_dpe_typed(q,key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        raw: f32[B,H,G,S] = tcl.reshape(product)
        scores = tiled_scores(raw,relative,bank,positions,origin,offsets)
        tile_max = reduce_max(scores,[S],output_type=tcl.f32)
        new_max = elementwise_max(maximum,tile_max,output_type=tcl.f32)
        rescale = elementwise_exp_diff(maximum,new_max,output_type=tcl.f32)
        prob = elementwise_exp_diff(scores,new_max,output_type=tcl.f32)
        subtotal = reduce_sum(prob,[S],output_type=tcl.f32)
        p: f8_e4[B,Cluster,Head,G,S] = tcl.reshape(probability35(prob))
        tile_value = einsum_dpe_typed(p,value,[B,Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
        before: f32[B,H,G,D] = tcl.reshape(tile_value)
        weighted: f32[B,H,G,D] = undo35(before)
        new_denominator = elementwise_rescale_and_add(denominator,rescale,subtotal,output_type=tcl.f32)
        new_numerator = interleaving_rescale_and_add(numerator,weighted,rescale,output_type=tcl.f32)
        maximum.copy_(new_max)
        denominator.copy_(new_denominator)
        numerator.copy_(new_numerator)
    expanded: f32[B,H,G,D] = broadcast_to(denominator,[B,H,G,D])
    return binary_div(numerator,expanded,output_type=tcl.bf16)

@tcl.kernel
def edgevpb(
    query: bf16[B,H,G,D], relative: bf16[B,H,G,R], bank: bf16[E,W,R],
    positions: i32[B], last_position: i32[T], page_table: i32[C,P], origins: i32[C],
    keys: KVType[N,A,H,D], values: KVType[N,A,H,D], m0:f32[B,H,G],z0:f32[B,H,G],n0:f32[B,H,G,D],KVType: tcl.ElementType, chunk_size: tcl.constexpr[int],
) -> bf16[B,H,G,D]:
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size * A.size == chunk_size)
    C0=tcl.Axis(512)
    P0=tcl.Axis(1)
    ids:i32[C0,P0]=tcl.reshape(page_table)
    S = tcl.Axis(256)
    Cluster = tcl.Axis(2)
    Head = tcl.Axis(H.size.div_exact(2))
    layout = tcl.context(layout={tcl.Cluster: Cluster})
    last: tcl.Tensor[tcl.i32, []] = tcl.reshape(last_position)
    stop: tcl.Tensor[tcl.i32, []] = chunk_stop(last,chunk_size)
    first_b:i32[T]=tcl.slice(positions,B,0,output_axis=T)
    stop_vec=core.call(older_start,first_b,Parts=16)
    v2=core.call(_cutoff,first_b,Step=256)
    step_mid=core.call(mid_count,first_b,Width=256)
    limit_mid:tcl.Tensor[tcl.i32,[]]=tcl.reshape(step_mid)
    older:tcl.Tensor[tcl.i32,[]]=tcl.reshape(v2)
    offsets: i32[S] = tcl.arange(S)
    q: bf16[B,Cluster,Head,G,D] = tcl.reshape(query)
    q8: f8_e4[B,Cluster,Head,G,D] = tcl.reshape(_quant(query))
    maximum: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.scratchpad()
    denominator: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.scratchpad()
    numerator: tcl.MutTensor[tcl.f32,[B,H,G,D]] = tcl.scratchpad()
    maximum.copy_(m0)
    denominator.copy_(z0)
    numerator.copy_(n0)
    count_after:tcl.Tensor[tcl.i32,[]]=chunk_stop_after(last,older,256)
    for jj in tcl.range(0,limit_mid,static_limit=16):
        mid_posvec=core.call(_offset,stop_vec,jj)
        mid_tile:tcl.Tensor[tcl.i32,[]]=tcl.reshape(mid_posvec)
        mid_pages = tcl.index_read(ids,mid_tile,axis=C0)
        mid_packed_k: KVType[P0,A,H,D] = tcl.gather(keys,mid_pages,N)
        mid_packed_v: KVType[P0,A,H,D] = tcl.gather(values,mid_pages,N)
        mid_key: f8_e4[S,Cluster,Head,D] = tcl.reshape(mid_packed_k)
        mid_value: f8_e4[S,Cluster,Head,D] = tcl.reshape(mid_packed_v)
        mid_product = einsum_dpe_typed(q8,mid_key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        mid_raw: f32[B,H,G,S] = tcl.reshape(mid_product)
        mid_scores:f32[B,H,G,S]=_aged_scores(mid_raw)
        mid_tile_max = reduce_max(mid_scores,[S],output_type=tcl.f32)
        mid_new_max = elementwise_max(maximum,mid_tile_max,output_type=tcl.f32)
        mid_rescale = elementwise_exp_diff(maximum,mid_new_max,output_type=tcl.f32)
        mid_prob = elementwise_exp_diff(mid_scores,mid_new_max,output_type=tcl.f32)
        mid_subtotal = reduce_sum(mid_prob,[S],output_type=tcl.f32)
        mid_p: f8_e4[B,Cluster,Head,G,S] = tcl.reshape(probability35(mid_prob))
        mid_tile_value = einsum_dpe_typed(mid_p,mid_value,[B,Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
        mid_before: f32[B,H,G,D] = tcl.reshape(mid_tile_value)
        mid_weighted: f32[B,H,G,D] = undo35(mid_before)
        mid_new_denominator = elementwise_rescale_and_add(denominator,mid_rescale,mid_subtotal,output_type=tcl.f32)
        mid_new_numerator = interleaving_rescale_and_add(numerator,mid_weighted,mid_rescale,output_type=tcl.f32)
        maximum.copy_(mid_new_max)
        denominator.copy_(mid_new_denominator)
        numerator.copy_(mid_new_numerator)

    for j in tcl.range(0,count_after,static_limit=6):
        posvec=core.call(_offset,v2,j)
        tile:tcl.Tensor[tcl.i32,[]]=tcl.reshape(posvec)
        pages = tcl.index_read(ids,tile,axis=C0)
        origin_v=core.call(from_tile,posvec,Width=256)
        origin:tcl.Tensor[tcl.i32,[]]=tcl.reshape(origin_v)
        packed_k: KVType[P0,A,H,D] = tcl.gather(keys,pages,N)
        packed_v: KVType[P0,A,H,D] = tcl.gather(values,pages,N)
        key: f8_e4[S,Cluster,Head,D] = tcl.reshape(packed_k)
        value: f8_e4[S,Cluster,Head,D] = tcl.reshape(packed_v)
        product = einsum_dpe_typed(q8,key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        raw: f32[B,H,G,S] = tcl.reshape(product)
        scores = tiled_scores(raw,relative,bank,positions,origin,offsets)
        tile_max = reduce_max(scores,[S],output_type=tcl.f32)
        new_max = elementwise_max(maximum,tile_max,output_type=tcl.f32)
        rescale = elementwise_exp_diff(maximum,new_max,output_type=tcl.f32)
        prob = elementwise_exp_diff(scores,new_max,output_type=tcl.f32)
        subtotal = reduce_sum(prob,[S],output_type=tcl.f32)
        p: f8_e4[B,Cluster,Head,G,S] = tcl.reshape(probability35(prob))
        tile_value = einsum_dpe_typed(p,value,[B,Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
        before: f32[B,H,G,D] = tcl.reshape(tile_value)
        weighted: f32[B,H,G,D] = undo35(before)
        new_denominator = elementwise_rescale_and_add(denominator,rescale,subtotal,output_type=tcl.f32)
        new_numerator = interleaving_rescale_and_add(numerator,weighted,rescale,output_type=tcl.f32)
        maximum.copy_(new_max)
        denominator.copy_(new_denominator)
        numerator.copy_(new_numerator)
    expanded: f32[B,H,G,D] = broadcast_to(denominator,[B,H,G,D])
    return binary_div(numerator,expanded,output_type=tcl.bf16)

@tcl.kernel
def edgevpm(
    query: bf16[B,H,G,D], relative: bf16[B,H,G,R], bank: bf16[E,W,R],
    positions: i32[B], last_position: i32[T], page_table: i32[C,P], origins: i32[C],
    keys: KVType[N,A,H,D], values: KVType[N,A,H,D], m0:f32[B,H,G],z0:f32[B,H,G],n0:f32[B,H,G,D],KVType: tcl.ElementType, chunk_size: tcl.constexpr[int],
) -> bf16[B,H,G,D]:
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size * A.size == chunk_size)
    C0=tcl.Axis(512)
    P0=tcl.Axis(1)
    ids:i32[C0,P0]=tcl.reshape(page_table)
    S = tcl.Axis(256)
    Cluster = tcl.Axis(2)
    Head = tcl.Axis(H.size.div_exact(2))
    layout = tcl.context(layout={tcl.Cluster: Cluster})
    last: tcl.Tensor[tcl.i32, []] = tcl.reshape(last_position)
    stop: tcl.Tensor[tcl.i32, []] = chunk_stop(last,chunk_size)
    first_b:i32[T]=tcl.slice(positions,B,0,output_axis=T)
    stop_vec=core.call(older_start,first_b,Parts=16)
    v2=core.call(_cutoff,first_b,Step=256)
    step_mid=core.call(mid_count,first_b,Width=256)
    limit_mid:tcl.Tensor[tcl.i32,[]]=tcl.reshape(step_mid)
    older:tcl.Tensor[tcl.i32,[]]=tcl.reshape(v2)
    offsets: i32[S] = tcl.arange(S)
    q: bf16[B,Cluster,Head,G,D] = tcl.reshape(query)
    q8: f8_e4[B,Cluster,Head,G,D] = tcl.reshape(_quant(query))
    maximum: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.scratchpad()
    denominator: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.scratchpad()
    numerator: tcl.MutTensor[tcl.f32,[B,H,G,D]] = tcl.scratchpad()
    maximum.copy_(m0)
    denominator.copy_(z0)
    numerator.copy_(n0)
    count_after:tcl.Tensor[tcl.i32,[]]=chunk_stop_after(last,older,256)
    for jj in tcl.range(0,limit_mid,static_limit=16):
        mid_posvec=core.call(_offset,stop_vec,jj)
        mid_tile:tcl.Tensor[tcl.i32,[]]=tcl.reshape(mid_posvec)
        mid_pages = tcl.index_read(ids,mid_tile,axis=C0)
        mid_packed_k: KVType[P0,A,H,D] = tcl.gather(keys,mid_pages,N)
        mid_packed_v: KVType[P0,A,H,D] = tcl.gather(values,mid_pages,N)
        mid_key: f8_e4[S,Cluster,Head,D] = tcl.reshape(mid_packed_k)
        mid_value: f8_e4[S,Cluster,Head,D] = tcl.reshape(mid_packed_v)
        mid_product = einsum_dpe_typed(q8,mid_key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        mid_raw: f32[B,H,G,S] = tcl.reshape(mid_product)
        mid_scores:f32[B,H,G,S]=_aged_scores(mid_raw)
        mid_tile_max = reduce_max(mid_scores,[S],output_type=tcl.f32)
        mid_new_max = elementwise_max(maximum,mid_tile_max,output_type=tcl.f32)
        mid_rescale = elementwise_exp_diff(maximum,mid_new_max,output_type=tcl.f32)
        mid_prob = elementwise_exp_diff(mid_scores,mid_new_max,output_type=tcl.f32)
        mid_subtotal = reduce_sum(mid_prob,[S],output_type=tcl.f32)
        mid_p: f8_e4[B,Cluster,Head,G,S] = tcl.reshape(probability35(mid_prob))
        mid_tile_value = einsum_dpe_typed(mid_p,mid_value,[B,Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
        mid_before: f32[B,H,G,D] = tcl.reshape(mid_tile_value)
        mid_weighted: f32[B,H,G,D] = undo35(mid_before)
        mid_new_denominator = elementwise_rescale_and_add(denominator,mid_rescale,mid_subtotal,output_type=tcl.f32)
        mid_new_numerator = interleaving_rescale_and_add(numerator,mid_weighted,mid_rescale,output_type=tcl.f32)
        maximum.copy_(mid_new_max)
        denominator.copy_(mid_new_denominator)
        numerator.copy_(mid_new_numerator)

    for j in tcl.range(0,count_after,static_limit=6):
        posvec=core.call(_offset,v2,j)
        tile:tcl.Tensor[tcl.i32,[]]=tcl.reshape(posvec)
        pages = tcl.index_read(ids,tile,axis=C0)
        origin_v=core.call(from_tile,posvec,Width=256)
        origin:tcl.Tensor[tcl.i32,[]]=tcl.reshape(origin_v)
        packed_k: KVType[P0,A,H,D] = tcl.gather(keys,pages,N)
        packed_v: KVType[P0,A,H,D] = tcl.gather(values,pages,N)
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
def edgevpk(
    query: bf16[B,H,G,D], relative: bf16[B,H,G,R], bank: bf16[E,W,R],
    positions: i32[B], last_position: i32[T], page_table: i32[C,P], origins: i32[C],
    keys: KVType[N,A,H,D], values: KVType[N,A,H,D], m0:f32[B,H,G],z0:f32[B,H,G],n0:f32[B,H,G,D],KVType: tcl.ElementType, chunk_size: tcl.constexpr[int],
) -> bf16[B,H,G,D]:
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size * A.size == chunk_size)
    C0=tcl.Axis(512)
    P0=tcl.Axis(1)
    ids:i32[C0,P0]=tcl.reshape(page_table)
    S = tcl.Axis(256)
    Cluster = tcl.Axis(2)
    Head = tcl.Axis(H.size.div_exact(2))
    layout = tcl.context(layout={tcl.Cluster: Cluster})
    last: tcl.Tensor[tcl.i32, []] = tcl.reshape(last_position)
    stop: tcl.Tensor[tcl.i32, []] = chunk_stop(last,chunk_size)
    first_b:i32[T]=tcl.slice(positions,B,0,output_axis=T)
    stop_vec=core.call(older_start,first_b,Parts=16)
    v2=core.call(_cutoff,first_b,Step=256)
    step_mid=core.call(mid_count,first_b,Width=256)
    limit_mid:tcl.Tensor[tcl.i32,[]]=tcl.reshape(step_mid)
    older:tcl.Tensor[tcl.i32,[]]=tcl.reshape(v2)
    offsets: i32[S] = tcl.arange(S)
    q: bf16[B,Cluster,Head,G,D] = tcl.reshape(query)
    q8: f8_e4[B,Cluster,Head,G,D] = tcl.reshape(_quant(query))
    maximum: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.scratchpad()
    denominator: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.scratchpad()
    numerator: tcl.MutTensor[tcl.f32,[B,H,G,D]] = tcl.scratchpad()
    maximum.copy_(m0)
    denominator.copy_(z0)
    numerator.copy_(n0)
    count_after:tcl.Tensor[tcl.i32,[]]=chunk_stop_after(last,older,256)
    for jj in tcl.range(0,limit_mid,static_limit=16):
        mid_posvec=core.call(_offset,stop_vec,jj)
        mid_tile:tcl.Tensor[tcl.i32,[]]=tcl.reshape(mid_posvec)
        mid_pages = tcl.index_read(ids,mid_tile,axis=C0)
        mid_packed_k: KVType[P0,A,H,D] = tcl.gather(keys,mid_pages,N)
        mid_packed_v: KVType[P0,A,H,D] = tcl.gather(values,mid_pages,N)
        mid_key: f8_e4[S,Cluster,Head,D] = tcl.reshape(mid_packed_k)
        mid_value: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(mid_packed_v,tcl.bf16))
        mid_product = einsum_dpe_typed(q8,mid_key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        mid_raw: f32[B,H,G,S] = tcl.reshape(mid_product)
        mid_scores:f32[B,H,G,S]=_aged_scores(mid_raw)
        mid_tile_max = reduce_max(mid_scores,[S],output_type=tcl.f32)
        mid_new_max = elementwise_max(maximum,mid_tile_max,output_type=tcl.f32)
        mid_rescale = elementwise_exp_diff(maximum,mid_new_max,output_type=tcl.f32)
        mid_prob = elementwise_exp_diff(mid_scores,mid_new_max,output_type=tcl.f32)
        mid_subtotal = reduce_sum(mid_prob,[S],output_type=tcl.f32)
        mid_p: bf16[B,Cluster,Head,G,S] = tcl.reshape(typecast(mid_prob,tcl.bf16))
        mid_tile_value = einsum_dpe_typed(mid_p,mid_value,[B,Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
        mid_weighted: f32[B,H,G,D] = tcl.reshape(mid_tile_value)
        mid_new_denominator = elementwise_rescale_and_add(denominator,mid_rescale,mid_subtotal,output_type=tcl.f32)
        mid_new_numerator = interleaving_rescale_and_add(numerator,mid_weighted,mid_rescale,output_type=tcl.f32)
        maximum.copy_(mid_new_max)
        denominator.copy_(mid_new_denominator)
        numerator.copy_(mid_new_numerator)

    for j in tcl.range(0,count_after,static_limit=6):
        posvec=core.call(_offset,v2,j)
        tile:tcl.Tensor[tcl.i32,[]]=tcl.reshape(posvec)
        pages = tcl.index_read(ids,tile,axis=C0)
        origin_v=core.call(from_tile,posvec,Width=256)
        origin:tcl.Tensor[tcl.i32,[]]=tcl.reshape(origin_v)
        packed_k: KVType[P0,A,H,D] = tcl.gather(keys,pages,N)
        packed_v: KVType[P0,A,H,D] = tcl.gather(values,pages,N)
        key: f8_e4[S,Cluster,Head,D] = tcl.reshape(packed_k)
        value: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_v,tcl.bf16))
        product = einsum_dpe_typed(q8,key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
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
def edgevpn(
    query: bf16[B,H,G,D], relative: bf16[B,H,G,R], bank: bf16[E,W,R],
    positions: i32[B], last_position: i32[T], page_table: i32[C,P], origins: i32[C],
    keys: KVType[N,A,H,D], values: KVType[N,A,H,D], m0:f32[B,H,G],z0:f32[B,H,G],n0:f32[B,H,G,D],KVType: tcl.ElementType, chunk_size: tcl.constexpr[int],
) -> bf16[B,H,G,D]:
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size * A.size == chunk_size)
    C0=tcl.Axis(512)
    P0=tcl.Axis(1)
    ids:i32[C0,P0]=tcl.reshape(page_table)
    S = tcl.Axis(256)
    Cluster = tcl.Axis(2)
    Head = tcl.Axis(H.size.div_exact(2))
    layout = tcl.context(layout={tcl.Cluster: Cluster})
    last: tcl.Tensor[tcl.i32, []] = tcl.reshape(last_position)
    stop: tcl.Tensor[tcl.i32, []] = chunk_stop(last,chunk_size)
    first_b:i32[T]=tcl.slice(positions,B,0,output_axis=T)
    stop_vec=core.call(older_start,first_b,Parts=16)
    v2=core.call(_cutoff,first_b,Step=256)
    step_mid=core.call(mid_count,first_b,Width=256)
    limit_mid:tcl.Tensor[tcl.i32,[]]=tcl.reshape(step_mid)
    older:tcl.Tensor[tcl.i32,[]]=tcl.reshape(v2)
    offsets: i32[S] = tcl.arange(S)
    q: bf16[B,Cluster,Head,G,D] = tcl.reshape(query)
    q8: f8_e4[B,Cluster,Head,G,D] = tcl.reshape(_quant(query))
    maximum: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.scratchpad()
    denominator: tcl.MutTensor[tcl.f32,[B,H,G]] = tcl.scratchpad()
    numerator: tcl.MutTensor[tcl.f32,[B,H,G,D]] = tcl.scratchpad()
    maximum.copy_(m0)
    denominator.copy_(z0)
    numerator.copy_(n0)
    count_after:tcl.Tensor[tcl.i32,[]]=chunk_stop_after(last,older,256)
    for jj in tcl.range(0,limit_mid,static_limit=16):
        mid_posvec=core.call(_offset,stop_vec,jj)
        mid_tile:tcl.Tensor[tcl.i32,[]]=tcl.reshape(mid_posvec)
        mid_pages = tcl.index_read(ids,mid_tile,axis=C0)
        mid_packed_k: KVType[P0,A,H,D] = tcl.gather(keys,mid_pages,N)
        mid_packed_v: KVType[P0,A,H,D] = tcl.gather(values,mid_pages,N)
        mid_key: f8_e4[S,Cluster,Head,D] = tcl.reshape(mid_packed_k)
        mid_value: f8_e4[S,Cluster,Head,D] = tcl.reshape(mid_packed_v)
        mid_product = einsum_dpe_typed(q8,mid_key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        mid_raw: f32[B,H,G,S] = tcl.reshape(mid_product)
        mid_scores:f32[B,H,G,S]=_aged_scores(mid_raw)
        mid_tile_max = reduce_max(mid_scores,[S],output_type=tcl.f32)
        mid_new_max = elementwise_max(maximum,mid_tile_max,output_type=tcl.f32)
        mid_rescale = elementwise_exp_diff(maximum,mid_new_max,output_type=tcl.f32)
        mid_prob = elementwise_exp_diff(mid_scores,mid_new_max,output_type=tcl.f32)
        mid_subtotal = reduce_sum(mid_prob,[S],output_type=tcl.f32)
        mid_p: f8_e4[B,Cluster,Head,G,S] = tcl.reshape(probability35(mid_prob))
        mid_tile_value = einsum_dpe_typed(mid_p,mid_value,[B,Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
        mid_before: f32[B,H,G,D] = tcl.reshape(mid_tile_value)
        mid_weighted: f32[B,H,G,D] = undo35(mid_before)
        mid_new_denominator = elementwise_rescale_and_add(denominator,mid_rescale,mid_subtotal,output_type=tcl.f32)
        mid_new_numerator = interleaving_rescale_and_add(numerator,mid_weighted,mid_rescale,output_type=tcl.f32)
        maximum.copy_(mid_new_max)
        denominator.copy_(mid_new_denominator)
        numerator.copy_(mid_new_numerator)

    for j in tcl.range(0,count_after,static_limit=6):
        posvec=core.call(_offset,v2,j)
        tile:tcl.Tensor[tcl.i32,[]]=tcl.reshape(posvec)
        pages = tcl.index_read(ids,tile,axis=C0)
        origin_v=core.call(from_tile,posvec,Width=256)
        origin:tcl.Tensor[tcl.i32,[]]=tcl.reshape(origin_v)
        packed_k: KVType[P0,A,H,D] = tcl.gather(keys,pages,N)
        packed_v: KVType[P0,A,H,D] = tcl.gather(values,pages,N)
        key: f8_e4[S,Cluster,Head,D] = tcl.reshape(packed_k)
        value: bf16[S,Cluster,Head,D] = tcl.reshape(typecast(packed_v,tcl.bf16))
        product = einsum_dpe_typed(q8,key,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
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

