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

from fastg import _spans

from screened_head_kernels import _quant

from paged_attention import _aged_scores,_merge_attention_tile

@tcl.tensor_operation
def prob8(x):
    boosted=tcl.operation.mulf(x,256.)
    return tcl.commit.typecast(boosted,tcl.f8_e4)

@tcl.tensor_operation
def correct8(value):
    return tcl.operation.mulf(value,0.00390625)

from correctop import small,merge

@tcl.tensor_operation
def stable(x):
    return tcl.operation.mulf(x,256.)

@tcl.kernel
def pids(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
              table:i32[C,P],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->(f32[H,G],f32[H,G],f32[H,G,D]):
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    n0:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)
    for i in tcl.range(0,n0):
        with tcl.prefetch():
            ids=tcl.index_read(pages,i,axis=Big)
        S=tcl.Axis(Rows.size*A.size)
        packed_k: KVType[Rows,A,H,D]=tcl.gather(k,ids,N)
        packed_v: KVType[Rows,A,H,D]=tcl.gather(v,ids,N)
        flat_k: KVType[S,H,D]=tcl.reshape(packed_k)
        flat_v: KVType[S,H,D]=tcl.reshape(packed_v)
        widek: bf16[S,H,D]=typecast(flat_k,tcl.bf16)
        widev: bf16[S,H,D]=typecast(flat_v,tcl.bf16)
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: bf16[Cluster,Head,G,D]=tcl.reshape(q)
        split_k: bf16[S,Cluster,Head,D]=tcl.reshape(widek)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        split_qk=einsum_dpe_typed(split_q,split_k,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk: f32[H,G,S]=tcl.reshape(split_qk)
        scored: f32[H,G,S]=_aged_scores(qk)
        a,b,c=_merge_attention_tile(scored,widev,m,z,num,True)
        m.copy_(a)
        z.copy_(b)
        num.copy_(c)
    return m,z,num

@tcl.kernel
def pkey(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
              table:i32[C,P],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->(f32[H,G],f32[H,G],f32[H,G,D]):
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    n0:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)
    for i in tcl.range(0,n0):
        with tcl.prefetch():
            ids=tcl.index_read(pages,i,axis=Big)
            S=tcl.Axis(Rows.size*A.size)
            packed_k: KVType[Rows,A,H,D]=tcl.gather(k,ids,N)
        packed_v: KVType[Rows,A,H,D]=tcl.gather(v,ids,N)
        flat_k: KVType[S,H,D]=tcl.reshape(packed_k)
        flat_v: KVType[S,H,D]=tcl.reshape(packed_v)
        widek: bf16[S,H,D]=typecast(flat_k,tcl.bf16)
        widev: bf16[S,H,D]=typecast(flat_v,tcl.bf16)
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: bf16[Cluster,Head,G,D]=tcl.reshape(q)
        split_k: bf16[S,Cluster,Head,D]=tcl.reshape(widek)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        split_qk=einsum_dpe_typed(split_q,split_k,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk: f32[H,G,S]=tcl.reshape(split_qk)
        scored: f32[H,G,S]=_aged_scores(qk)
        a,b,c=_merge_attention_tile(scored,widev,m,z,num,True)
        m.copy_(a)
        z.copy_(b)
        num.copy_(c)
    return m,z,num

@tcl.kernel
def praw(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
              table:i32[C,P],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->(f32[H,G],f32[H,G],f32[H,G,D]):
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    n0:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)
    for i in tcl.range(0,n0):
        with tcl.prefetch():
            ids=tcl.index_read(pages,i,axis=Big)
            S=tcl.Axis(Rows.size*A.size)
            packed_k: KVType[Rows,A,H,D]=tcl.gather(k,ids,N)
            packed_v: KVType[Rows,A,H,D]=tcl.gather(v,ids,N)
        flat_k: KVType[S,H,D]=tcl.reshape(packed_k)
        flat_v: KVType[S,H,D]=tcl.reshape(packed_v)
        widek: bf16[S,H,D]=typecast(flat_k,tcl.bf16)
        widev: bf16[S,H,D]=typecast(flat_v,tcl.bf16)
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: bf16[Cluster,Head,G,D]=tcl.reshape(q)
        split_k: bf16[S,Cluster,Head,D]=tcl.reshape(widek)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        split_qk=einsum_dpe_typed(split_q,split_k,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk: f32[H,G,S]=tcl.reshape(split_qk)
        scored: f32[H,G,S]=_aged_scores(qk)
        a,b,c=_merge_attention_tile(scored,widev,m,z,num,True)
        m.copy_(a)
        z.copy_(b)
        num.copy_(c)
    return m,z,num

@tcl.kernel
def pcast(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
              table:i32[C,P],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->(f32[H,G],f32[H,G],f32[H,G,D]):
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    n0:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)
    for i in tcl.range(0,n0):
        with tcl.prefetch():
            ids=tcl.index_read(pages,i,axis=Big)
            S=tcl.Axis(Rows.size*A.size)
            packed_k: KVType[Rows,A,H,D]=tcl.gather(k,ids,N)
            packed_v: KVType[Rows,A,H,D]=tcl.gather(v,ids,N)
            flat_k: KVType[S,H,D]=tcl.reshape(packed_k)
            flat_v: KVType[S,H,D]=tcl.reshape(packed_v)
            widek: bf16[S,H,D]=typecast(flat_k,tcl.bf16)
            widev: bf16[S,H,D]=typecast(flat_v,tcl.bf16)
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: bf16[Cluster,Head,G,D]=tcl.reshape(q)
        split_k: bf16[S,Cluster,Head,D]=tcl.reshape(widek)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        split_qk=einsum_dpe_typed(split_q,split_k,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk: f32[H,G,S]=tcl.reshape(split_qk)
        scored: f32[H,G,S]=_aged_scores(qk)
        a,b,c=_merge_attention_tile(scored,widev,m,z,num,True)
        m.copy_(a)
        z.copy_(b)
        num.copy_(c)
    return m,z,num

@tcl.kernel
def _merge_prec(
    masked: f32[H,G,S], values: f8_e4[S,H,D], max_state: f32[H,G], sum_state: f32[H,G],
    val_state: f32[H,G,D],
    split_heads: tcl.constexpr[bool],
) -> (f32[H,G], f32[H,G], f32[H,G,D]):
    current_max: f32[H,G] = reduce_max(masked, [S], output_type=tcl.f32)
    new_max: f32[H,G] = elementwise_max(max_state, current_max, output_type=tcl.f32)
    decay: f32[H,G] = elementwise_exp_diff(max_state, new_max, output_type=tcl.f32)
    exp: f32[H,G,S] = elementwise_exp_diff(masked, new_max, output_type=tcl.f32)
    current_sum: f32[H,G] = reduce_sum(exp, [S], output_type=tcl.f32)
    new_sum: f32[H,G] = elementwise_rescale_and_add(sum_state, decay, current_sum, output_type=tcl.f32)

    Two=tcl.Axis(2)
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    shi:f8_e4[H,G,S]=prob8(exp)
    sx:f32[H,G,S]=stable(exp)
    slo:f8_e4[H,G,S]=small(sx,shi)
    stack:f8_e4[Two,H,G,S]=tcl.concat([shi,slo],output_axis_at=(Two,0))
    probs:f8_e4[Two,Cluster,Head,G,S]=tcl.reshape(stack)
    split_value:f8_e4[S,Cluster,Head,D]=tcl.reshape(values)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    weighted=einsum_dpe_typed(probs,split_value,[Two,Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
    pair:f32[Two,H,G,D]=tcl.reshape(weighted)
    first:f32[H,G,D]=tcl.slice(pair,Two,0)
    second:f32[H,G,D]=tcl.slice(pair,Two,1)
    fixed:f32[H,G,D]=merge(first,second)
    adjusted:f32[H,G,D]=correct8(fixed)
    new_value: f32[H,G,D] = interleaving_rescale_and_add(val_state, adjusted, decay, output_type=tcl.f32)
    return new_max, new_sum, new_value

@tcl.kernel
def recover_tile(q: bf16[H,G,D],ids: i32[P],keys: KVType[N,A,H,D],values: KVType[N,A,H,D],
             m: f32[H,G],z: f32[H,G],num: f32[H,G,D],KVType: tcl.ElementType,
             split_heads: tcl.constexpr[bool]) -> (f32[H,G],f32[H,G],f32[H,G,D]):
    S=tcl.Axis(P.size*A.size)
    packed_k: KVType[P,A,H,D]=tcl.gather(keys,ids,N)
    packed_v: KVType[P,A,H,D]=tcl.gather(values,ids,N)
    flat_k: KVType[S,H,D]=tcl.reshape(packed_k)
    flat_v: KVType[S,H,D]=tcl.reshape(packed_v)
    k:f8_e4[S,H,D]=flat_k
    Two=tcl.Axis(2)
    hi:f8_e4[H,G,D]=_quant(q)
    lo:f8_e4[H,G,D]=small(q,hi)
    q8:f8_e4[Two,H,G,D]=tcl.concat([hi,lo],output_axis_at=(Two,0))
    v: bf16[S,H,D]=typecast(flat_v,tcl.bf16)
    if split_heads:
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: f8_e4[Two,Cluster,Head,G,D]=tcl.reshape(q8)
        split_k: f8_e4[S,Cluster,Head,D]=tcl.reshape(k)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        split_qk=einsum_dpe_typed(split_q,split_k,[Two,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        pair:f32[Two,H,G,S]=tcl.reshape(split_qk)
        dot0:f32[H,G,S]=tcl.slice(pair,Two,0)
        dot1:f32[H,G,S]=tcl.slice(pair,Two,1)
        qk:f32[H,G,S]=merge(dot0,dot1)
    else:
        qk=einsum_dpe_typed(q8,k,[H,G,S],tcl.f32)
    scored: f32[H,G,S]=_aged_scores(qk)
    new_m,new_z,new_n=_merge_attention_tile(scored,v,m,z,num,split_heads)
    return new_m,new_z,new_n

@tcl.kernel
def recover(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
              table:i32[C,P],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->(f32[H,G],f32[H,G],f32[H,G,D]):
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    n0:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)
    for i in tcl.range(0,n0):
        ids=tcl.index_read(pages,i,axis=Big)
        a,b,c=recover_tile(q,ids,k,v,m,z,num,KVType,True)
        m.copy_(a)
        z.copy_(b)
        num.copy_(c)
    return m,z,num

@tcl.kernel
def twov_tile(q: bf16[H,G,D],ids: i32[P],keys: KVType[N,A,H,D],values: KVType[N,A,H,D],
             m: f32[H,G],z: f32[H,G],num: f32[H,G,D],KVType: tcl.ElementType,
             split_heads: tcl.constexpr[bool]) -> (f32[H,G],f32[H,G],f32[H,G,D]):
    S=tcl.Axis(P.size*A.size)
    packed_k: KVType[P,A,H,D]=tcl.gather(keys,ids,N)
    packed_v: KVType[P,A,H,D]=tcl.gather(values,ids,N)
    flat_k: KVType[S,H,D]=tcl.reshape(packed_k)
    flat_v: KVType[S,H,D]=tcl.reshape(packed_v)
    k: bf16[S,H,D]=typecast(flat_k,tcl.bf16)
    v:f8_e4[S,H,D]=flat_v
    if split_heads:
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: bf16[Cluster,Head,G,D]=tcl.reshape(q)
        split_k: bf16[S,Cluster,Head,D]=tcl.reshape(k)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        split_qk=einsum_dpe_typed(split_q,split_k,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk: f32[H,G,S]=tcl.reshape(split_qk)
    else:
        qk=einsum_dpe_typed(q,k,[H,G,S],tcl.f32)
    scored: f32[H,G,S]=_aged_scores(qk)
    new_m,new_z,new_n=_merge_prec(scored,v,m,z,num,split_heads)
    return new_m,new_z,new_n

@tcl.kernel
def twov(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
              table:i32[C,P],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->(f32[H,G],f32[H,G],f32[H,G,D]):
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    n0:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)
    for i in tcl.range(0,n0):
        ids=tcl.index_read(pages,i,axis=Big)
        a,b,c=twov_tile(q,ids,k,v,m,z,num,KVType,True)
        m.copy_(a)
        z.copy_(b)
        num.copy_(c)
    return m,z,num

@tcl.kernel
def twoboth_tile(q: bf16[H,G,D],ids: i32[P],keys: KVType[N,A,H,D],values: KVType[N,A,H,D],
             m: f32[H,G],z: f32[H,G],num: f32[H,G,D],KVType: tcl.ElementType,
             split_heads: tcl.constexpr[bool]) -> (f32[H,G],f32[H,G],f32[H,G,D]):
    S=tcl.Axis(P.size*A.size)
    packed_k: KVType[P,A,H,D]=tcl.gather(keys,ids,N)
    packed_v: KVType[P,A,H,D]=tcl.gather(values,ids,N)
    flat_k: KVType[S,H,D]=tcl.reshape(packed_k)
    flat_v: KVType[S,H,D]=tcl.reshape(packed_v)
    k:f8_e4[S,H,D]=flat_k
    Two=tcl.Axis(2)
    hi:f8_e4[H,G,D]=_quant(q)
    lo:f8_e4[H,G,D]=small(q,hi)
    q8:f8_e4[Two,H,G,D]=tcl.concat([hi,lo],output_axis_at=(Two,0))
    v:f8_e4[S,H,D]=flat_v
    if split_heads:
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: f8_e4[Two,Cluster,Head,G,D]=tcl.reshape(q8)
        split_k: f8_e4[S,Cluster,Head,D]=tcl.reshape(k)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        split_qk=einsum_dpe_typed(split_q,split_k,[Two,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        pair:f32[Two,H,G,S]=tcl.reshape(split_qk)
        dot0:f32[H,G,S]=tcl.slice(pair,Two,0)
        dot1:f32[H,G,S]=tcl.slice(pair,Two,1)
        qk:f32[H,G,S]=merge(dot0,dot1)
    else:
        qk=einsum_dpe_typed(q8,k,[H,G,S],tcl.f32)
    scored: f32[H,G,S]=_aged_scores(qk)
    new_m,new_z,new_n=_merge_prec(scored,v,m,z,num,split_heads)
    return new_m,new_z,new_n

@tcl.kernel
def twoboth(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
              table:i32[C,P],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->(f32[H,G],f32[H,G],f32[H,G,D]):
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    n0:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)
    for i in tcl.range(0,n0):
        ids=tcl.index_read(pages,i,axis=Big)
        a,b,c=twoboth_tile(q,ids,k,v,m,z,num,KVType,True)
        m.copy_(a)
        z.copy_(b)
        num.copy_(c)
    return m,z,num

