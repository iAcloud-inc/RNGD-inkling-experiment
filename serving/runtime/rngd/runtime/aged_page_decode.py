from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.tcl import core
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.math import binary_div
from furiosa.kernels.common.tensor import broadcast_to,typecast
from paged_attention import _aged_scores,_merge_attention_tile,_paged_tile

@tcl.kernel
def old_tile(q: bf16[H,G,D],ids: i32[P],keys: KVType[N,A,H,D],values: KVType[N,A,H,D],
             m: f32[H,G],z: f32[H,G],num: f32[H,G,D],KVType: tcl.ElementType,
             split_heads: tcl.constexpr[bool]) -> (f32[H,G],f32[H,G],f32[H,G,D]):
    S=tcl.Axis(P.size*A.size)
    packed_k: KVType[P,A,H,D]=tcl.gather(keys,ids,N)
    packed_v: KVType[P,A,H,D]=tcl.gather(values,ids,N)
    flat_k: KVType[S,H,D]=tcl.reshape(packed_k)
    flat_v: KVType[S,H,D]=tcl.reshape(packed_v)
    k: bf16[S,H,D]=typecast(flat_k,tcl.bf16)
    v: bf16[S,H,D]=typecast(flat_v,tcl.bf16)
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
    new_m,new_z,new_n=_merge_attention_tile(scored,v,m,z,num,split_heads)
    return new_m,new_z,new_n

@core.imperative
def _num_old(pos:tcl.i32[N])->tcl.i32[N]:
    result:tcl.i32[N] = core.scratchpad()
    for n in range(N):
        v:tcl.i32 = pos[n]
        older:tcl.i32 = v - 1023
        result[n] = older // Width
    return result

@tcl.kernel
def old_pages(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],pages:i32[C,P],
              k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              chunk_size:tcl.constexpr[int],split_heads:tcl.constexpr[bool])->(f32[H,G],f32[H,G],f32[H,G,D]):
    tcl.static_assert(P.size*A.size==chunk_size)
    tcl.static_assert(T.size==1)
    count=core.call(_num_old,position,Width=chunk_size)
    stop:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)
    for i in tcl.range(0,stop):
        ids=tcl.index_read(pages,i,axis=C)
        m1,z1,num1=old_tile(q,ids,k,v,m,z,num,KVType,split_heads)
        m.copy_(m1)
        z.copy_(z1)
        num.copy_(num1)
    return m,z,num

@tcl.kernel
def recent_pages(q:bf16[H,G,D],rel:bf16[H,G,R],bank:bf16[E,R],position:i32[T],pages:i32[C,P],
                 origins:i32[C],k:KVType[N,A,H,D],v:KVType[N,A,H,D],
                 m0:f32[H,G],z0:f32[H,G],num0:f32[H,G,D],KVType:tcl.ElementType,
                 recent:tcl.constexpr[int],split_heads:tcl.constexpr[bool])->bf16[H,G,D]:
    tcl.static_assert(C.size==recent)
    pos:tcl.Tensor[tcl.i32,[]]=tcl.reshape(position)
    base:tcl.Tensor[tcl.i32,[]]=tcl.slice(origins,C,0)
    ids0:i32[P]=tcl.slice(pages,C,0)
    m1,z1,num1=_paged_tile(q,rel,bank,pos,base,ids0,k,v,m0,z0,num0,KVType,split_heads)
    if recent==2:
        ids1:i32[P]=tcl.slice(pages,C,1)
        origin:tcl.Tensor[tcl.i32,[]]=tcl.slice(origins,C,1)
        m,z,num=_paged_tile(q,rel,bank,pos,origin,ids1,k,v,m1,z1,num1,KVType,split_heads)
        denom:f32[H,G,D]=broadcast_to(z,[H,G,D])
        return binary_div(num,denom,output_type=tcl.bf16)
    else:
        denom1:f32[H,G,D]=broadcast_to(z1,[H,G,D])
        return binary_div(num1,denom1,output_type=tcl.bf16)
