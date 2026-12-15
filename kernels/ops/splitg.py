from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.tcl import core

from furiosa.kernels.common.math import binary_div

from furiosa.kernels.common.tensor import broadcast_to,typecast

from furiosa.kernels.common.contract import einsum_dpe_typed

from aged_page_decode import old_tile

from paged_attention import _merge_attention_tile,_aged_scores

from fastg import _spans,_offset,aligned_tile

@tcl.kernel
def cold(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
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
        a,b,c=old_tile(q,ids,k,v,m,z,num,KVType,True)
        m.copy_(a)
        z.copy_(b)
        num.copy_(c)
    return m,z,num

@tcl.kernel
def hot(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[E,W,R],position:i32[T],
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
        a2,b2,c2=aligned_tile(q,r,bank,pos,origin,final,k,v,m,z,num,KVType,True)
        m.copy_(a2)
        z.copy_(b2)
        num.copy_(c2)
    denom:f32[H,G,D]=broadcast_to(z,[H,G,D])
    return binary_div(num,denom,output_type=tcl.bf16)

@tcl.kernel
def piped(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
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
def prepare(q:bf16[H,G,D],ids:i32[Part],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,S:tcl.Axis)->(f32[H,G,S],bf16[S,H,D]):
    packed_k: KVType[Part,A,H,D]=tcl.gather(k,ids,N)
    packed_v: KVType[Part,A,H,D]=tcl.gather(v,ids,N)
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
    return scored,widev

@tcl.kernel
def double2(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
              table:i32[C,P],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->(f32[H,G],f32[H,G],f32[H,G,D]):
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    limit:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)

    Part=tcl.Axis(Rows.size.div_exact(2))
    S=tcl.Axis(Part.size*A.size)
    for i in tcl.range(0,limit):
        with tcl.prefetch():
            ids=tcl.index_read(pages,i,axis=Big)
            rows0:i32[Part]=tcl.slice(ids,Rows,0,output_axis=Part)
            a0,b0=prepare(q,rows0,k,v,KVType,S)
        rows1:i32[Part]=tcl.slice(ids,Rows,1*Part.size,output_axis=Part)
        a1,b1=prepare(q,rows1,k,v,KVType,S)
        m0,z0,n0=_merge_attention_tile(a0,b0,m,z,num,True)
        m1,z1,n1=_merge_attention_tile(a1,b1,m0,z0,n0,True)
        m.copy_(m1)
        z.copy_(z1)
        num.copy_(n1)
    return m,z,num

@tcl.kernel
def serial2(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
              table:i32[C,P],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->(f32[H,G],f32[H,G],f32[H,G,D]):
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    limit:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)

    Part=tcl.Axis(Rows.size.div_exact(2))
    S=tcl.Axis(Part.size*A.size)
    for i in tcl.range(0,limit):
        ids=tcl.index_read(pages,i,axis=Big)
        rows0:i32[Part]=tcl.slice(ids,Rows,0,output_axis=Part)
        a0,b0=prepare(q,rows0,k,v,KVType,S)
        rows1:i32[Part]=tcl.slice(ids,Rows,1*Part.size,output_axis=Part)
        a1,b1=prepare(q,rows1,k,v,KVType,S)
        m0,z0,n0=_merge_attention_tile(a0,b0,m,z,num,True)
        m1,z1,n1=_merge_attention_tile(a1,b1,m0,z0,n0,True)
        m.copy_(m1)
        z.copy_(z1)
        num.copy_(n1)
    return m,z,num

@tcl.kernel
def double4(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
              table:i32[C,P],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->(f32[H,G],f32[H,G],f32[H,G,D]):
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    limit:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)

    Part=tcl.Axis(Rows.size.div_exact(4))
    S=tcl.Axis(Part.size*A.size)
    for i in tcl.range(0,limit):
        with tcl.prefetch():
            ids=tcl.index_read(pages,i,axis=Big)
            rows0:i32[Part]=tcl.slice(ids,Rows,0,output_axis=Part)
            a0,b0=prepare(q,rows0,k,v,KVType,S)
        rows1:i32[Part]=tcl.slice(ids,Rows,1*Part.size,output_axis=Part)
        a1,b1=prepare(q,rows1,k,v,KVType,S)
        rows2:i32[Part]=tcl.slice(ids,Rows,2*Part.size,output_axis=Part)
        a2,b2=prepare(q,rows2,k,v,KVType,S)
        rows3:i32[Part]=tcl.slice(ids,Rows,3*Part.size,output_axis=Part)
        a3,b3=prepare(q,rows3,k,v,KVType,S)
        m0,z0,n0=_merge_attention_tile(a0,b0,m,z,num,True)
        m1,z1,n1=_merge_attention_tile(a1,b1,m0,z0,n0,True)
        m2,z2,n2=_merge_attention_tile(a2,b2,m1,z1,n1,True)
        m3,z3,n3=_merge_attention_tile(a3,b3,m2,z2,n2,True)
        m.copy_(m3)
        z.copy_(z3)
        num.copy_(n3)
    return m,z,num

@tcl.kernel
def serial4(q:bf16[H,G,D],sink:bf16[H,G],position:i32[T],
              table:i32[C,P],k:KVType[N,A,H,D],v:KVType[N,A,H,D],KVType:tcl.ElementType,
              step:tcl.constexpr[int],bulk:tcl.constexpr[int],ratio:tcl.constexpr[int])->(f32[H,G],f32[H,G],f32[H,G,D]):
    tcl.static_assert(T.size==1)
    tcl.static_assert(P.size*A.size==step)
    tcl.static_assert(step*ratio==bulk)
    count,offset,rest,start,tail=core.call(_spans,position,Step=step,Block=bulk,Ratio=ratio)
    limit:tcl.Tensor[tcl.i32,[]]=tcl.reshape(count)
    Big=tcl.Axis(C.size.div_exact(ratio))
    Rows=tcl.Axis(P.size*ratio)
    pages:i32[Big,Rows]=tcl.reshape(table)
    m:tcl.MutTensor[tcl.f32,[H,G]]=typecast(sink,tcl.f32)
    z:tcl.MutTensor[tcl.f32,[H,G]]=tcl.full(1.)
    num:tcl.MutTensor[tcl.f32,[H,G,D]]=tcl.full(0.)

    Part=tcl.Axis(Rows.size.div_exact(4))
    S=tcl.Axis(Part.size*A.size)
    for i in tcl.range(0,limit):
        ids=tcl.index_read(pages,i,axis=Big)
        rows0:i32[Part]=tcl.slice(ids,Rows,0,output_axis=Part)
        a0,b0=prepare(q,rows0,k,v,KVType,S)
        rows1:i32[Part]=tcl.slice(ids,Rows,1*Part.size,output_axis=Part)
        a1,b1=prepare(q,rows1,k,v,KVType,S)
        rows2:i32[Part]=tcl.slice(ids,Rows,2*Part.size,output_axis=Part)
        a2,b2=prepare(q,rows2,k,v,KVType,S)
        rows3:i32[Part]=tcl.slice(ids,Rows,3*Part.size,output_axis=Part)
        a3,b3=prepare(q,rows3,k,v,KVType,S)
        m0,z0,n0=_merge_attention_tile(a0,b0,m,z,num,True)
        m1,z1,n1=_merge_attention_tile(a1,b1,m0,z0,n0,True)
        m2,z2,n2=_merge_attention_tile(a2,b2,m1,z1,n1,True)
        m3,z3,n3=_merge_attention_tile(a3,b3,m2,z2,n2,True)
        m.copy_(m3)
        z.copy_(z3)
        num.copy_(n3)
    return m,z,num

