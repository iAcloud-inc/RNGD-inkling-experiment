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

@tcl.kernel
def planelanesshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    weights:f8_e4[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Block]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Block],compiler_hints=local)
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
def planelanesplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=planelanesshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def planelanesplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=planelanesplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def planesliceshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    weights:f8_e4[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Block]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Block],compiler_hints=local)
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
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
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def planesliceplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=planesliceshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def planesliceplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=planesliceplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def planetightshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    weights:f8_e4[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Block]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Block],compiler_hints=local)
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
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
def planetightplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=planetightshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def planetightplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=planetightplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def planeownershared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    weights:f8_e4[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Block]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Block],compiler_hints=local)
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[Cluster,Head,G,D]=tcl.reshape(q0)
    r_raw:bf16[Cluster,Head,G,R]=tcl.reshape(r0)
    sx:bf16[Cluster,Head,G]=tcl.reshape(s0)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(g0)
    q_gain:bf16[Cluster,Head,G,D]=tcl.reshape(qg)
    r_gain:bf16[Cluster,Head,G,R]=tcl.reshape(rg)
    qx:bf16[Cluster,Head,G,D]=_scaled_l2_clip(q_raw,q_gain,D,QK_THRESHOLD,compiler_hints=hp)
    rx:bf16[Cluster,Head,G,R]=_scaled_l2_clip(r_raw,r_gain,R,REL_THRESHOLD,compiler_hints=hp)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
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
def planeownerplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=planeownershared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def planeownerplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=planeownerplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def planefullshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    weights:f8_e4[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Block]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Block],compiler_hints=local)
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[Cluster,Head,G,D]=tcl.reshape(q0)
    r_raw:bf16[Cluster,Head,G,R]=tcl.reshape(r0)
    sx:bf16[Cluster,Head,G]=tcl.reshape(s0)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(g0)
    q_gain:bf16[Cluster,Head,G,D]=tcl.reshape(qg)
    r_gain:bf16[Cluster,Head,G,R]=tcl.reshape(rg)
    qx:bf16[Cluster,Head,G,D]=_scaled_l2_clip(q_raw,q_gain,D,QK_THRESHOLD,compiler_hints=hp)
    rx:bf16[Cluster,Head,G,R]=_scaled_l2_clip(r_raw,r_gain,R,REL_THRESHOLD,compiler_hints=hp)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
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
def planefullplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=planefullshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def planefullplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=planefullplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def planeplainshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    weights:f8_e4[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.context(layout={tcl.Cluster:Cluster})
    gains:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Block]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Block],compiler_hints=local)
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
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def planeplainplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=planeplainshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def planeplainplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=planeplainplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def planecoreshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    weights:f8_e4[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Block]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Block],compiler_hints=local)
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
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
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def planecoreplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=planecoreshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def planecoreplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=planecoreplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def planeearlyshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    weights:f8_e4[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.context(layout={tcl.Cluster:Cluster})
    gains:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Block]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Block],compiler_hints=local)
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
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def planeearlyplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=planeearlyshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def planeearlyplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=planeearlyplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def planerollshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    weights:f8_e4[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.context(layout={tcl.Cluster:Cluster})
    gains:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Block]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Block],compiler_hints=local)
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[Cluster,Head,G,D]=tcl.reshape(q0)
    r_raw:bf16[Cluster,Head,G,R]=tcl.reshape(r0)
    sx:bf16[Cluster,Head,G]=tcl.reshape(s0)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(g0)
    q_gain:bf16[Cluster,Head,G,D]=tcl.reshape(qg)
    r_gain:bf16[Cluster,Head,G,R]=tcl.reshape(rg)
    qx:bf16[Cluster,Head,G,D]=_scaled_l2_clip(q_raw,q_gain,D,QK_THRESHOLD,compiler_hints=hp)
    rx:bf16[Cluster,Head,G,R]=_scaled_l2_clip(r_raw,r_gain,R,REL_THRESHOLD,compiler_hints=hp)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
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
def planerollplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=planerollshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def planerollplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=planerollplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def planeregshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    weights:f8_e4[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.context(layout={tcl.Cluster:Cluster})
    gains:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Block]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Block],compiler_hints=local)
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[Cluster,Head,G,D]=tcl.reshape(q0)
    r_raw:bf16[Cluster,Head,G,R]=tcl.reshape(r0)
    sx:bf16[Cluster,Head,G]=tcl.reshape(s0)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(g0)
    q_gain:bf16[Cluster,Head,G,D]=tcl.reshape(qg)
    r_gain:bf16[Cluster,Head,G,R]=tcl.reshape(rg)
    qx:bf16[Cluster,Head,G,D]=_scaled_l2_clip(q_raw,q_gain,D,QK_THRESHOLD,compiler_hints=hp)
    rx:bf16[Cluster,Head,G,R]=_scaled_l2_clip(r_raw,r_gain,R,REL_THRESHOLD,compiler_hints=hp)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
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
def planeregplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=planeregshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def planeregplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=planeregplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def planepastshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    weights:f8_e4[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Block]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Block],compiler_hints=local)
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
    logits:f32[Cluster,Head,G,S]=past(dots,bias,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def planepastplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=planepastshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def planepastplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=planepastplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def planepastcoreshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    weights:f8_e4[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    gains:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(pg)
    vec:f8_e4[X]=_quant(q)
    score:bf16[Cluster,OwnersPerCluster,Block]=scaled_dot(vec,weights,gains,[Cluster,OwnersPerCluster,Block],compiler_hints=local)
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,1024,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,1072,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    k0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,768,output_axis=Vec)
    v0:bf16[Cluster,OwnersPerCluster,Vec]=tcl.slice(slab,Block,896,output_axis=Vec)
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
    logits:f32[Cluster,Head,G,S]=past(dots,bias,compiler_hints=hp)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=hp)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=hp)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=hp)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return dual(flat,weight,og)

@tcl.kernel
def planepastcoreplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=planepastcoreshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def planepastcoreplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=planepastcoreplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def planelanespaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
def planelanesrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=planelanespaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def planelanesrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=planelanesrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def planeslicepaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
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
def planeslicerecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=planeslicepaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def planeslicerecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=planeslicerecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def planetightpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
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
def planetightrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=planetightpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def planetightrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=planetightrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def planeownerpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[Cluster,Head,G,D]=tcl.reshape(q0)
    r_raw:bf16[Cluster,Head,G,R]=tcl.reshape(r0)
    sx:bf16[Cluster,Head,G]=tcl.reshape(s0)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(g0)
    q_gain:bf16[Cluster,Head,G,D]=tcl.reshape(qg)
    r_gain:bf16[Cluster,Head,G,R]=tcl.reshape(rg)
    qx:bf16[Cluster,Head,G,D]=_scaled_l2_clip(q_raw,q_gain,D,QK_THRESHOLD,compiler_hints=hp)
    rx:bf16[Cluster,Head,G,R]=_scaled_l2_clip(r_raw,r_gain,R,REL_THRESHOLD,compiler_hints=hp)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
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
def planeownerrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=planeownerpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def planeownerrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=planeownerrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def planefullpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[Cluster,Head,G,D]=tcl.reshape(q0)
    r_raw:bf16[Cluster,Head,G,R]=tcl.reshape(r0)
    sx:bf16[Cluster,Head,G]=tcl.reshape(s0)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(g0)
    q_gain:bf16[Cluster,Head,G,D]=tcl.reshape(qg)
    r_gain:bf16[Cluster,Head,G,R]=tcl.reshape(rg)
    qx:bf16[Cluster,Head,G,D]=_scaled_l2_clip(q_raw,q_gain,D,QK_THRESHOLD,compiler_hints=hp)
    rx:bf16[Cluster,Head,G,R]=_scaled_l2_clip(r_raw,r_gain,R,REL_THRESHOLD,compiler_hints=hp)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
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
def planefullrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=planefullpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def planefullrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=planefullrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def planeplainpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    local=tcl.context(layout={tcl.Cluster:Cluster})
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
    return compensated(flat,weight,og)

@tcl.kernel
def planeplainrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=planeplainpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def planeplainrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=planeplainrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def planecorepaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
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
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def planecorerecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=planecorepaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def planecorerecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=planecorerecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def planeearlypaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    local=tcl.context(layout={tcl.Cluster:Cluster})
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
    bias:bf16[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.bf16,compiler_hints=layout)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def planeearlyrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=planeearlypaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def planeearlyrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=planeearlyrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def planerollpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    local=tcl.context(layout={tcl.Cluster:Cluster})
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
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[Cluster,Head,G,D]=tcl.reshape(q0)
    r_raw:bf16[Cluster,Head,G,R]=tcl.reshape(r0)
    sx:bf16[Cluster,Head,G]=tcl.reshape(s0)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(g0)
    q_gain:bf16[Cluster,Head,G,D]=tcl.reshape(qg)
    r_gain:bf16[Cluster,Head,G,R]=tcl.reshape(rg)
    qx:bf16[Cluster,Head,G,D]=_scaled_l2_clip(q_raw,q_gain,D,QK_THRESHOLD,compiler_hints=hp)
    rx:bf16[Cluster,Head,G,R]=_scaled_l2_clip(r_raw,r_gain,R,REL_THRESHOLD,compiler_hints=hp)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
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
def planerollrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=planerollpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def planerollrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=planerollrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def planeregpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    local=tcl.context(layout={tcl.Cluster:Cluster})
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
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q_raw:bf16[Cluster,Head,G,D]=tcl.reshape(q0)
    r_raw:bf16[Cluster,Head,G,R]=tcl.reshape(r0)
    sx:bf16[Cluster,Head,G]=tcl.reshape(s0)
    gx:bf16[Cluster,Head,G,D]=tcl.reshape(g0)
    q_gain:bf16[Cluster,Head,G,D]=tcl.reshape(qg)
    r_gain:bf16[Cluster,Head,G,R]=tcl.reshape(rg)
    qx:bf16[Cluster,Head,G,D]=_scaled_l2_clip(q_raw,q_gain,D,QK_THRESHOLD,compiler_hints=hp)
    rx:bf16[Cluster,Head,G,R]=_scaled_l2_clip(r_raw,r_gain,R,REL_THRESHOLD,compiler_hints=hp)
    chunk:bf16[Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[S,R]=tcl.reshape(chunk)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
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
def planeregrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=planeregpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def planeregrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=planeregrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def planepastpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    logits:f32[Cluster,Head,G,S]=past(dots,bias,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def planepastrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=planepastpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def planepastrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=planepastrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def planepastcorepaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    slab:bf16[Cluster,OwnersPerCluster,Block]=tcl.reshape(score)
    q0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Cluster,OwnersPerCluster,Relative]=tcl.slice(slab,Block,768,output_axis=Relative)
    s0:bf16[Cluster,OwnersPerCluster,Sinks]=tcl.slice(slab,Block,816,output_axis=Sinks)
    g0:bf16[Cluster,OwnersPerCluster,Query]=tcl.slice(slab,Block,384,output_axis=Query)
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
    logits:f32[Cluster,Head,G,S]=past(dots,bias,compiler_hints=hp)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=hp)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=hp)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=hp)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    flat:bf16[Q]=tcl.reshape(gated)
    weight:f8_e4[X,Q]=tcl.reshape(out)
    return compensated(flat,weight,og)

@tcl.kernel
def planepastcorerecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=planepastcorepaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def planepastcorerecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=planepastcorerecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

