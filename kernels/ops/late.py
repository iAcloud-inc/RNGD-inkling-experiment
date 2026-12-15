from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.tcl import core

from furiosa.kernels.common.math import binary_div

from furiosa.kernels.common.tensor import broadcast_to,typecast

from furiosa.kernels.common.contract import einsum_dpe_typed

from aged_page_decode import old_tile

from paged_attention import _merge_attention_tile,_aged_scores

from fastg import _spans,_offset,_token_positions,_ages,_limit,_attention_scores

@tcl.kernel
def late_tile(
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
    new_max, new_z, updated = late_packed(q, relative, relative_bank, query_pos, origin, k_packed, v_packed,
                                             m, z, numerator, KVType, split_heads)
    return new_max, new_z, updated

@tcl.kernel
def late_packed(
    q: bf16[H, G, D], relative: bf16[H, G, R], relative_bank: bf16[E, R],
    query_pos: tcl.Tensor[tcl.i32, []], origin: tcl.Tensor[tcl.i32, []],
    k_packed: KVType[S, H, D], v_packed: KVType[S, H, D],
    m: f32[H, G], z: f32[H, G], numerator: f32[H, G, D],
    KVType: tcl.ElementType, split_heads: tcl.constexpr[bool],
) -> (f32[H, G], f32[H, G], f32[H, G, D]):
    offsets: i32[S] = tcl.arange(S)
    positions: i32[S] = _token_positions(origin, offsets)
    ages: i32[S] = _ages(query_pos, positions)
    new_max, new_z, updated = late_packed_with_ages(q, relative, relative_bank, ages, k_packed, v_packed,
                                                       m, z, numerator, KVType, split_heads)
    return new_max, new_z, updated

@tcl.kernel
def late_packed_with_ages(
    q: bf16[H,G,D], relative: bf16[H,G,R], bank: bf16[E,R], ages: i32[S],
    k_packed: KVType[S,H,D], v_packed: KVType[S,H,D], m: f32[H,G], z: f32[H,G], numerator: f32[H,G,D],
    KVType: tcl.ElementType, split_heads: tcl.constexpr[bool],
) -> (f32[H,G], f32[H,G], f32[H,G,D]):
    k: bf16[S,H,D] = typecast(k_packed, tcl.bf16)
    v: bf16[S,H,D] = typecast(v_packed, tcl.bf16)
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
    idx:i32[S]=_limit(ages,E.size-1)
    mat:bf16[E,H,G]=einsum_dpe_typed(relative,bank,[E,H,G],tcl.bf16)
    bias:bf16[S,H,G]=tcl.gather(mat,idx,E)
    masked: f32[H, G, S] = _attention_scores(qk, bias, ages)
    new_max, new_z, updated = _merge_attention_tile(masked, v, m, z, numerator, split_heads)
    return new_max, new_z, updated

@tcl.kernel
def late(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[E,R],position:i32[T],
              table:i32[C,P],origins:i32[C],k:KVType[N,A,H,D],v:KVType[N,A,H,D],m0:f32[H,G],z0:f32[H,G],num0:f32[H,G,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->bf16[H,G,D]:
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    pos:tcl.Tensor[tcl.i32,[]]=tcl.reshape(position)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    n0:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    n1:tcl.Tensor[tcl.i32,[]]=tcl.reshape(rest)
    n2:tcl.Tensor[tcl.i32,[]]=tcl.reshape(tail)
    m:tcl.MutTensor[tcl.f32,[H,G]]=tcl.scratchpad()
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.scratchpad()
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.scratchpad()
    m.copy_(m0)
    z.copy_(z0)
    num.copy_(num0)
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
        a2,b2,c2=late_tile(q,r,bank,pos,origin,final,k,v,m,z,num,KVType,True)
        m.copy_(a2)
        z.copy_(b2)
        num.copy_(c2)
    denom:f32[H,G,D]=broadcast_to(z,[H,G,D])
    return binary_div(num,denom,output_type=tcl.bf16)

