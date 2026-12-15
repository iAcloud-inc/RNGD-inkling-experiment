from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.tcl import core

from furiosa.kernels.common.math import binary_div

from furiosa.kernels.common.tensor import broadcast_to,typecast

from aged_page_decode import old_tile

from paged_attention import _paged_tile

@core.imperative
def _spans(position:tcl.i32[N])->(tcl.i32[N],tcl.i32[N],tcl.i32[N],tcl.i32[N],tcl.i32[N]):
    big:tcl.i32[N]=core.scratchpad()
    offset:tcl.i32[N]=core.scratchpad()
    rest:tcl.i32[N]=core.scratchpad()
    start:tcl.i32[N]=core.scratchpad()
    tail:tcl.i32[N]=core.scratchpad()
    for n in range(N):
        p:tcl.i32=position[n]
        end:tcl.i32=p+Step
        avail:tcl.i32=p-1023
        if avail<0:
            avail=0
        units:tcl.i32=avail//Block
        old:tcl.i32=avail//Step
        i:tcl.i32=units*Ratio
        last:tcl.i32=end//Step
        big[n]=units
        offset[n]=i
        rest[n]=old-i
        start[n]=old
        tail[n]=last-old
    return big,offset,rest,start,tail

@core.imperative
def _offset(base:tcl.i32[N],i:tcl.i32[()])->tcl.i32[N]:
    index:tcl.i32[N]=core.scratchpad()
    for n in range(N):
        b:tcl.i32=base[n]
        v:tcl.i32=i[()]
        index[n]=b+v
    return index

@tcl.kernel
def streaming(q:bf16[H,G,D],r:bf16[H,G,R],sink:bf16[H,G],bank:bf16[E,R],position:i32[T],
              table:i32[C,P],origins:i32[C],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->bf16[H,G,D]:
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    pos:tcl.Tensor[tcl.i32,[]]=tcl.reshape(position)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    n0:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    n1:tcl.Tensor[tcl.i32,[]]=tcl.reshape(rest)
    n2:tcl.Tensor[tcl.i32,[]]=tcl.reshape(tail)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)
    for i in tcl.range(0,n0):
        ids=tcl.index_read(pages,i,axis=Big)
        a,b,c=old_tile(q,ids,k,v,m,z,num,KVType,True)
        m.copy_(a)
        z.copy_(b)
        num.copy_(c)
    if ratio>1:
        for j in tcl.range(0,n1,static_limit=ratio):
            idx=core.call(_offset,offset,j)
            index:tcl.Tensor[tcl.i32,[]]=tcl.reshape(idx)
            sub=tcl.index_read(table,index,axis=C)
            a1,b1,c1=old_tile(q,sub,k,v,m,z,num,KVType,True)
            m.copy_(a1)
            z.copy_(b1)
            num.copy_(c1)
    for ii in tcl.range(0,n2,static_limit=2):
        tailidx=core.call(_offset,start,ii)
        hit:tcl.Tensor[tcl.i32,[]]=tcl.reshape(tailidx)
        final=tcl.index_read(table,hit,axis=C)
        origin=tcl.index_read(origins,hit,axis=C)
        a2,b2,c2=_paged_tile(q,r,bank,pos,origin,final,k,v,m,z,num,KVType,True)
        m.copy_(a2)
        z.copy_(b2)
        num.copy_(c2)
    denom:f32[H,G,D]=broadcast_to(z,[H,G,D])
    return binary_div(num,denom,output_type=tcl.bf16)

from device_attention import _ages,_attention_scores

from paged_attention import _token_positions,_merge_attention_tile

from furiosa.kernels.common.contract import einsum_dpe_typed

@tcl.tensor_operation
def _limit(x,mx):
    return tcl.operation.mini(tcl.operation.maxi(x,0),mx)

@tcl.kernel
def aligned_tile(
    q: bf16[H, G, D], relative: bf16[H, G, R], relative_bank: bf16[E, W, R],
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
    new_max, new_z, updated = aligned_packed(q, relative, relative_bank, query_pos, origin, k_packed, v_packed,
                                             m, z, numerator, KVType, split_heads)
    return new_max, new_z, updated

@tcl.kernel
def aligned_packed(
    q: bf16[H, G, D], relative: bf16[H, G, R], relative_bank: bf16[E, W, R],
    query_pos: tcl.Tensor[tcl.i32, []], origin: tcl.Tensor[tcl.i32, []],
    k_packed: KVType[S, H, D], v_packed: KVType[S, H, D],
    m: f32[H, G], z: f32[H, G], numerator: f32[H, G, D],
    KVType: tcl.ElementType, split_heads: tcl.constexpr[bool],
) -> (f32[H, G], f32[H, G], f32[H, G, D]):
    offsets: i32[S] = tcl.arange(S)
    positions: i32[S] = _token_positions(origin, offsets)
    ages: i32[S] = _ages(query_pos, positions)
    new_max, new_z, updated = aligned_packed_with_ages(q, relative, relative_bank, ages, k_packed, v_packed,
                                                       m, z, numerator, KVType, split_heads)
    return new_max, new_z, updated

@tcl.kernel
def aligned_packed_with_ages(
    q: bf16[H,G,D], relative: bf16[H,G,R], bank: bf16[E,W,R], ages: i32[S],
    k_packed: KVType[S,H,D], v_packed: KVType[S,H,D], m: f32[H,G], z: f32[H,G], numerator: f32[H,G,D],
    KVType: tcl.ElementType, split_heads: tcl.constexpr[bool],
) -> (f32[H,G], f32[H,G], f32[H,G,D]):
    k: bf16[S,H,D] = typecast(k_packed, tcl.bf16)
    v: bf16[S,H,D] = typecast(v_packed, tcl.bf16)
    Lines=tcl.Axis(S.size.div_exact(W.size))
    mat:i32[Lines,W]=tcl.reshape(ages)
    first:i32[Lines]=tcl.slice(mat,W,0)
    index:i32[Lines]=_limit(first,E.size-1)
    tmp:bf16[Lines,W,R]=tcl.gather(bank,index,E)
    profile:bf16[S,R]=tcl.reshape(tmp)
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
def grouped(q:bf16[H,G,D],r:bf16[H,G,R],sink:bf16[H,G],bank:bf16[E,W,R],position:i32[T],
              table:i32[C,P],origins:i32[C],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->bf16[H,G,D]:
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    pos:tcl.Tensor[tcl.i32,[]]=tcl.reshape(position)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    n0:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    n1:tcl.Tensor[tcl.i32,[]]=tcl.reshape(rest)
    n2:tcl.Tensor[tcl.i32,[]]=tcl.reshape(tail)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)
    for i in tcl.range(0,n0):
        ids=tcl.index_read(pages,i,axis=Big)
        a,b,c=old_tile(q,ids,k,v,m,z,num,KVType,True)
        m.copy_(a)
        z.copy_(b)
        num.copy_(c)
    if ratio>1:
        for j in tcl.range(0,n1,static_limit=ratio):
            idx=core.call(_offset,offset,j)
            index:tcl.Tensor[tcl.i32,[]]=tcl.reshape(idx)
            sub=tcl.index_read(table,index,axis=C)
            a1,b1,c1=old_tile(q,sub,k,v,m,z,num,KVType,True)
            m.copy_(a1)
            z.copy_(b1)
            num.copy_(c1)
    for ii in tcl.range(0,n2,static_limit=2):
        tailidx=core.call(_offset,start,ii)
        hit:tcl.Tensor[tcl.i32,[]]=tcl.reshape(tailidx)
        final=tcl.index_read(table,hit,axis=C)
        origin=tcl.index_read(origins,hit,axis=C)
        a2,b2,c2=aligned_tile(q,r,bank,pos,origin,final,k,v,m,z,num,KVType,True)
        m.copy_(a2)
        z.copy_(b2)
        num.copy_(c2)
    denom:f32[H,G,D]=broadcast_to(z,[H,G,D])
    return binary_div(num,denom,output_type=tcl.bf16)

def groupbank(bank,n):
    import torch
    ids=(torch.arange(1024+n)[:,None]-torch.arange(n)[None,:]).clamp(0,1024)
    return bank[ids].contiguous()

def build(mode,c,sz,nn,q,r,sink,bank,pos,table,origins,k,v):
    dims=dict(H=8,G=3,D=128,T=1,C=c,KVType=tcl.f8_e4,P=sz//256,N=k.shape[0],A=256,R=16,E=1025)
    if mode[0]=='a':
        ratio,w=map(int,mode[1:].split("x"))
        bank=groupbank(bank,w)
        dims.update(E=bank.shape[0],W=w)
        fn=grouped
    else:
        ratio=int(mode[1:])
        fn=streaming
    return fn,(q,r,sink,bank,pos,table,origins,k,v),dims,dict(step=sz,bulk=sz*ratio,ratio=ratio)

