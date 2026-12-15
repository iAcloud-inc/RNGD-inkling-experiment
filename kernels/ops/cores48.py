from __future__ import annotations

import furiosa.tcl as tcl

from device_attention import (_kv_values,_ring_slot,_ages,_relative_indices,_scaled_l2_clip,_attention_scores,
                              _gate_output,_packed_query,einsum_dpe_typed,softmax_with_sink_exp_sink,softmax_with_sink_normalize,
                              REL_THRESHOLD,QK_THRESHOLD,_update_conv,_tap_slots,_l2_clip,rms_norm_no_scale_bf16_naive)

from posop import grouped

from speedgate import rapidback

from decoder_state import fixed_sliding_qkv,pair_qkv,fixed_post_attention,packed_post_attention_gate

from device_attention import SCALE

@tcl.tensor_operation
def past(scores,bias):
    scaled=tcl.operation.mulf(scores,SCALE)
    return tcl.operation.addf(scaled,bias)

@tcl.tensor_operation
def peak(logits,sink,axis):
    best=tcl.operation.reduce(logits,axes=[axis],op=tcl.Maxf)
    return tcl.operation.maxf(best,sink)

@tcl.tensor_operation
def probability(logits,largest):
    centered=tcl.operation.subf(logits,largest)
    return tcl.operation.exp(centered)

@tcl.tensor_operation
def denom(exp,extra,axis):
    total=tcl.operation.reduce(exp,axes=[axis],op=tcl.Addf)
    return tcl.operation.addf(total,extra)

@tcl.tensor_operation
def scaled(exp,total):
    normalized=tcl.operation.divf(exp,total)
    return tcl.commit.typecast(normalized,tcl.bf16)

@tcl.tensor_operation
def gated_norm(ctx,total,p):
    norm=tcl.operation.divf(ctx,total)
    m=tcl.operation.mulf(norm,p)
    return tcl.commit.typecast(m,tcl.bf16)

from furiosa.kernels.common.tensor import typecast

from speedgate import sigmoid

from fastm import reduce_sum,typecast

from posop import grouped

from gemv import dual,fpw

from jointlow import compensated

from screened_head_kernels import _quant

from fastm import binary_mul

from correctop import small,merge

@tcl.tensor_operation
def scaled_dot(x,w,gain,axes):
    raw=tcl.operation.contract(x,w,to=axes)
    result=tcl.operation.mulf(raw,gain)
    return tcl.commit.typecast(result,tcl.bf16)

@tcl.tensor_operation
def scaled48(logits,prior,peak,axis):
    strength=tcl.operation.exp(tcl.operation.subf(logits,peak))
    total=tcl.operation.reduce(strength,axes=[axis],op=tcl.Addf)
    denom=tcl.operation.addf(total,prior)
    return tcl.commit.typecast(tcl.operation.divf(strength,denom),tcl.bf16)

@tcl.tensor_operation
def probs48(logits,peak):
    strength=tcl.operation.exp(tcl.operation.subf(logits,peak))
    return tcl.commit.typecast(strength,tcl.bf16)

@tcl.tensor_operation
def ctxgate48(ctx,den,gate):
    scaled=tcl.operation.divf(ctx,den)
    raw=tcl.operation.mulf(scaled,gate)
    return tcl.commit.typecast(raw,tcl.bf16)

@tcl.tensor_operation
def ctxdot48(pr,val,gate,axes):
    ctx=tcl.operation.contract(pr,val,to=axes)
    raw=tcl.operation.mulf(ctx,gate)
    return tcl.commit.typecast(raw,tcl.bf16)

@tcl.tensor_operation
def bothgain48(hi,lo,gain):
    raw=tcl.operation.addf(tcl.operation.mulf(lo,0.0078125),hi)
    return tcl.commit.typecast(tcl.operation.mulf(raw,gain),tcl.bf16)

@tcl.kernel
def comp48(x:bf16[D],w:f8_e4[M,D],gain:bf16[M])->bf16[M]:
    C=tcl.Axis(2)
    L=tcl.Axis(2)
    N=tcl.Axis(M.size.div_exact(2))
    hi:f8_e4[D]=_quant(x)
    lo:f8_e4[D]=small(x,hi)
    rows:f8_e4[L,D]=tcl.concat([hi,lo],output_axis_at=(L,0))
    mat:f8_e4[C,N,D]=tcl.reshape(w)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C})
    dots:f32[C,L,N]=einsum_dpe_typed(rows,mat,[C,L,N],tcl.f32,compiler_hints=hint)
    a:f32[C,N]=tcl.slice(dots,L,0)
    b:f32[C,N]=tcl.slice(dots,L,1)
    gain2:bf16[C,N]=tcl.reshape(gain)
    acc:bf16[C,N]=bothgain48(a,b,gain2)
    return tcl.reshape(acc)

@tcl.kernel
def onesinkshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(All.size.div_exact(2))
    P=tcl.Axis(6560)
    Side=tcl.Axis(1024)
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    Owners=tcl.Axis(8)
    Block=tcl.Axis(All.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.context(layout={tcl.Cluster:Cluster})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Pitch],compiler_hints=local)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Owners,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Owners,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    largest:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=layout)
    prior:f32[Cluster,Head,G]=probability(sx,largest,compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=scaled48(logits,prior,largest,S,compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def onesinkplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=onesinkshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def onesinkplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=onesinkplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def sinkpackshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(All.size.div_exact(2))
    P=tcl.Axis(6560)
    Side=tcl.Axis(1024)
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    Owners=tcl.Axis(8)
    Block=tcl.Axis(All.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.context(layout={tcl.Cluster:Cluster})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Pitch],compiler_hints=local)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Owners,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Owners,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    largest:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=layout)
    prior:f32[Cluster,Head,G]=probability(sx,largest,compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=probs48(logits,largest,compiler_hints=layout)
    den:f32[Cluster,Head,G]=denom(pr,prior,S,compiler_hints=layout)
    normalized:bf16[Cluster,Head,G,S]=scaled(pr,den,compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(normalized,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def sinkpackplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=sinkpackshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def sinkpackplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=sinkpackplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def directgateshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(All.size.div_exact(2))
    P=tcl.Axis(6560)
    Side=tcl.Axis(1024)
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    Owners=tcl.Axis(8)
    Block=tcl.Axis(All.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.context(layout={tcl.Cluster:Cluster})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Pitch],compiler_hints=local)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Owners,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Owners,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    gatep:f32[Cluster,Head,G,D]=sigmoid(gx,output_type=tcl.f32,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=ctxdot48(pr,vx,gatep,[Cluster,Head,G,D],compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def directgateplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=directgateshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def directgateplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=directgateplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def lastsumshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(All.size.div_exact(2))
    P=tcl.Axis(6560)
    Side=tcl.Axis(1024)
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    Owners=tcl.Axis(8)
    Block=tcl.Axis(All.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.context(layout={tcl.Cluster:Cluster})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Pitch],compiler_hints=local)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Owners,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Owners,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    largest:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=layout)
    prior:f32[Cluster,Head,G]=probability(sx,largest,compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=probs48(logits,largest,compiler_hints=layout)
    den:f32[Cluster,Head,G]=denom(pr,prior,S,compiler_hints=layout)
    ctx:f32[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
    gatep:f32[Cluster,Head,G,D]=sigmoid(gx,output_type=tcl.f32,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=ctxgate48(ctx,den,gatep,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def lastsumplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=lastsumshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def lastsumplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=lastsumplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def partheadshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(All.size.div_exact(2))
    P=tcl.Axis(6560)
    Side=tcl.Axis(1024)
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    Owners=tcl.Axis(8)
    Block=tcl.Axis(All.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.context(layout={tcl.Cluster:Cluster})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Pitch],compiler_hints=local)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Owners,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Owners,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=hp)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=hp)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=hp)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=hp)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=hp)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=hp)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def partheadplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=partheadshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def partheadplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=partheadplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def fpqueryshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(All.size.div_exact(2))
    P=tcl.Axis(6560)
    Side=tcl.Axis(1024)
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    Owners=tcl.Axis(8)
    Block=tcl.Axis(All.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.context(layout={tcl.Cluster:Cluster})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Pitch],compiler_hints=local)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Owners,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Owners,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    qt:f8_e4[Cluster,Head,G,D]=_quant(qx)
    kt8:f8_e4[S,Cluster,Head,D]=_quant(kx)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qt,kt8,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def fpqueryplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=fpqueryshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def fpqueryplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=fpqueryplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def fpprobshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(All.size.div_exact(2))
    P=tcl.Axis(6560)
    Side=tcl.Axis(1024)
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    Owners=tcl.Axis(8)
    Block=tcl.Axis(All.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.context(layout={tcl.Cluster:Cluster})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Pitch],compiler_hints=local)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Owners,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Owners,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    prob8:f8_e4[Cluster,Head,G,S]=_quant(pr)
    val8:f8_e4[S,Cluster,Head,D]=_quant(vx)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(prob8,val8,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def fpprobplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=fpprobshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def fpprobplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=fpprobplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def onesinkpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(P.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    Pair=tcl.Axis(2)
    rem:f8_e4[X]=small(q,vec)
    both:f8_e4[Pair,X]=tcl.concat([vec,rem],output_axis_at=(Pair,0))
    allrows:f32[Pair,Cluster,OwnersPerCluster,Pitch]=einsum_dpe_typed(both,weights,[Pair,Cluster,OwnersPerCluster,Pitch],tcl.f32,compiler_hints=local)
    hi:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,0)
    lo:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,1)
    raw:f32[Cluster,OwnersPerCluster,Pitch]=merge(hi,lo)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=binary_mul(raw,gains,output_type=tcl.bf16)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    largest:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=layout)
    prior:f32[Cluster,Head,G]=probability(sx,largest,compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=scaled48(logits,prior,largest,S,compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def onesinkrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=onesinkpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def onesinkrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=onesinkrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def sinkpackpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(P.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    Pair=tcl.Axis(2)
    rem:f8_e4[X]=small(q,vec)
    both:f8_e4[Pair,X]=tcl.concat([vec,rem],output_axis_at=(Pair,0))
    allrows:f32[Pair,Cluster,OwnersPerCluster,Pitch]=einsum_dpe_typed(both,weights,[Pair,Cluster,OwnersPerCluster,Pitch],tcl.f32,compiler_hints=local)
    hi:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,0)
    lo:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,1)
    raw:f32[Cluster,OwnersPerCluster,Pitch]=merge(hi,lo)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=binary_mul(raw,gains,output_type=tcl.bf16)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    largest:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=layout)
    prior:f32[Cluster,Head,G]=probability(sx,largest,compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=probs48(logits,largest,compiler_hints=layout)
    den:f32[Cluster,Head,G]=denom(pr,prior,S,compiler_hints=layout)
    normalized:bf16[Cluster,Head,G,S]=scaled(pr,den,compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(normalized,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def sinkpackrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=sinkpackpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def sinkpackrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=sinkpackrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def directgatepaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(P.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    Pair=tcl.Axis(2)
    rem:f8_e4[X]=small(q,vec)
    both:f8_e4[Pair,X]=tcl.concat([vec,rem],output_axis_at=(Pair,0))
    allrows:f32[Pair,Cluster,OwnersPerCluster,Pitch]=einsum_dpe_typed(both,weights,[Pair,Cluster,OwnersPerCluster,Pitch],tcl.f32,compiler_hints=local)
    hi:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,0)
    lo:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,1)
    raw:f32[Cluster,OwnersPerCluster,Pitch]=merge(hi,lo)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=binary_mul(raw,gains,output_type=tcl.bf16)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    gatep:f32[Cluster,Head,G,D]=sigmoid(gx,output_type=tcl.f32,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=ctxdot48(pr,vx,gatep,[Cluster,Head,G,D],compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def directgaterecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=directgatepaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def directgaterecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=directgaterecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def lastsumpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(P.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    Pair=tcl.Axis(2)
    rem:f8_e4[X]=small(q,vec)
    both:f8_e4[Pair,X]=tcl.concat([vec,rem],output_axis_at=(Pair,0))
    allrows:f32[Pair,Cluster,OwnersPerCluster,Pitch]=einsum_dpe_typed(both,weights,[Pair,Cluster,OwnersPerCluster,Pitch],tcl.f32,compiler_hints=local)
    hi:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,0)
    lo:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,1)
    raw:f32[Cluster,OwnersPerCluster,Pitch]=merge(hi,lo)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=binary_mul(raw,gains,output_type=tcl.bf16)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    largest:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=layout)
    prior:f32[Cluster,Head,G]=probability(sx,largest,compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=probs48(logits,largest,compiler_hints=layout)
    den:f32[Cluster,Head,G]=denom(pr,prior,S,compiler_hints=layout)
    ctx:f32[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
    gatep:f32[Cluster,Head,G,D]=sigmoid(gx,output_type=tcl.f32,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=ctxgate48(ctx,den,gatep,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def lastsumrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=lastsumpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def lastsumrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=lastsumrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def partheadpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(P.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    Pair=tcl.Axis(2)
    rem:f8_e4[X]=small(q,vec)
    both:f8_e4[Pair,X]=tcl.concat([vec,rem],output_axis_at=(Pair,0))
    allrows:f32[Pair,Cluster,OwnersPerCluster,Pitch]=einsum_dpe_typed(both,weights,[Pair,Cluster,OwnersPerCluster,Pitch],tcl.f32,compiler_hints=local)
    hi:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,0)
    lo:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,1)
    raw:f32[Cluster,OwnersPerCluster,Pitch]=merge(hi,lo)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=binary_mul(raw,gains,output_type=tcl.bf16)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=hp)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=hp)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=hp)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=hp)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=hp)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=hp)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def partheadrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=partheadpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def partheadrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=partheadrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def fpquerypaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(P.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    Pair=tcl.Axis(2)
    rem:f8_e4[X]=small(q,vec)
    both:f8_e4[Pair,X]=tcl.concat([vec,rem],output_axis_at=(Pair,0))
    allrows:f32[Pair,Cluster,OwnersPerCluster,Pitch]=einsum_dpe_typed(both,weights,[Pair,Cluster,OwnersPerCluster,Pitch],tcl.f32,compiler_hints=local)
    hi:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,0)
    lo:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,1)
    raw:f32[Cluster,OwnersPerCluster,Pitch]=merge(hi,lo)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=binary_mul(raw,gains,output_type=tcl.bf16)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    qt:f8_e4[Cluster,Head,G,D]=_quant(qx)
    kt8:f8_e4[S,Cluster,Head,D]=_quant(kx)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qt,kt8,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def fpqueryrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=fpquerypaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def fpqueryrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=fpqueryrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def fpprobpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(P.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    Pair=tcl.Axis(2)
    rem:f8_e4[X]=small(q,vec)
    both:f8_e4[Pair,X]=tcl.concat([vec,rem],output_axis_at=(Pair,0))
    allrows:f32[Pair,Cluster,OwnersPerCluster,Pitch]=einsum_dpe_typed(both,weights,[Pair,Cluster,OwnersPerCluster,Pitch],tcl.f32,compiler_hints=local)
    hi:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,0)
    lo:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,1)
    raw:f32[Cluster,OwnersPerCluster,Pitch]=merge(hi,lo)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=binary_mul(raw,gains,output_type=tcl.bf16)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    prob8:f8_e4[Cluster,Head,G,S]=_quant(pr)
    val8:f8_e4[S,Cluster,Head,D]=_quant(vx)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(prob8,val8,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def fpprobrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=fpprobpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def fpprobrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=fpprobrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def droutpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(P.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    Pair=tcl.Axis(2)
    rem:f8_e4[X]=small(q,vec)
    both:f8_e4[Pair,X]=tcl.concat([vec,rem],output_axis_at=(Pair,0))
    allrows:f32[Pair,Cluster,OwnersPerCluster,Pitch]=einsum_dpe_typed(both,weights,[Pair,Cluster,OwnersPerCluster,Pitch],tcl.f32,compiler_hints=local)
    hi:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,0)
    lo:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,1)
    raw:f32[Cluster,OwnersPerCluster,Pitch]=merge(hi,lo)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=binary_mul(raw,gains,output_type=tcl.bf16)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def droutrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=droutpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def droutrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=droutrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def drquerypaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(P.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Pitch],compiler_hints=local)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def drqueryrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=drquerypaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def drqueryrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=drqueryrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def drbothpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(P.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Pitch],compiler_hints=local)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def drbothrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=drbothpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def drbothrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=drbothrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def finerowpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(P.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    Pair=tcl.Axis(2)
    rem:f8_e4[X]=small(q,vec)
    both:f8_e4[Pair,X]=tcl.concat([vec,rem],output_axis_at=(Pair,0))
    allrows:f32[Pair,Cluster,OwnersPerCluster,Pitch]=einsum_dpe_typed(both,weights,[Pair,Cluster,OwnersPerCluster,Pitch],tcl.f32,compiler_hints=local)
    hi:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,0)
    lo:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,1)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=bothgain48(hi,lo,gains)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def finerowrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=finerowpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def finerowrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=finerowrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def finedualpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
        keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
        shared:tcl.constexpr[bool],split:tcl.constexpr[bool],hsplit:tcl.constexpr[bool])->bf16[X]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    SubX=tcl.Axis(X.size.div_exact(2))
    Half=tcl.Axis(P.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    Pitch=tcl.Axis(Block.size.div_exact(1))
    weights:f8_e4[Cluster,OwnersPerCluster,Pitch,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Pitch]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    Pair=tcl.Axis(2)
    rem:f8_e4[X]=small(q,vec)
    both:f8_e4[Pair,X]=tcl.concat([vec,rem],output_axis_at=(Pair,0))
    allrows:f32[Pair,Cluster,OwnersPerCluster,Pitch]=einsum_dpe_typed(both,weights,[Pair,Cluster,OwnersPerCluster,Pitch],tcl.f32,compiler_hints=local)
    hi:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,0)
    lo:f32[Cluster,OwnersPerCluster,Pitch]=tcl.slice(allrows,Pair,1)
    score:bf16[Cluster,OwnersPerCluster,Pitch]=bothgain48(hi,lo,gains)
    slab:bf16[Owners,Block]=tcl.reshape(score)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[H,G,D]=tcl.reshape(q0)
    r_raw:bf16[H,G,R]=tcl.reshape(r0)
    sink:bf16[H,G]=tcl.reshape(s0)
    gate:bf16[H,G,D]=tcl.reshape(g0)
    query:bf16[H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    rel:bf16[H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
    rx:bf16[Cluster,Head,G,R]=tcl.reshape(rel)
    sx:bf16[Cluster,Head,G]=tcl.reshape(sink)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(gate)
    vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
    dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return comp48(flat,weight,og)

@tcl.kernel
def finedualrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=finedualpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def finedualrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=finedualrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

