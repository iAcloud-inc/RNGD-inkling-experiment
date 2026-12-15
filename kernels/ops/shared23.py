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

@tcl.kernel
def combinedpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    Inputs=tcl.Axis(3)
    columns:bf16[Inputs,X]=tcl.concat([q,k,v],output_axis_at=(Inputs,0))
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    weights:bf16[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    allproj:bf16[Inputs,Cluster,OwnersPerCluster,Block]=einsum_dpe_typed(columns,weights,[Inputs,Cluster,OwnersPerCluster,Block],tcl.bf16,compiler_hints=local)
    grid:bf16[Inputs,Owners,Block]=tcl.reshape(allproj)
    slab:bf16[Owners,Block]=tcl.slice(grid,Inputs,0)
    keys_slab:bf16[Owners,Block]=tcl.slice(grid,Inputs,1)
    values_slab:bf16[Owners,Block]=tcl.slice(grid,Inputs,2)
    k0:bf16[Owners,Vec]=tcl.slice(keys_slab,Block,820,output_axis=Vec)
    v0:bf16[Owners,Vec]=tcl.slice(values_slab,Block,948,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,384,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,432,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,436,output_axis=Query)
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
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def combinedrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=combinedpaired(q,k,v,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def combinedrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=combinedrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def combinedopaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    Inputs=tcl.Axis(3)
    columns:bf16[Inputs,X]=tcl.concat([q,k,v],output_axis_at=(Inputs,0))
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    weights:bf16[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    allproj:bf16[Inputs,Cluster,OwnersPerCluster,Block]=einsum_dpe_typed(columns,weights,[Inputs,Cluster,OwnersPerCluster,Block],tcl.bf16,compiler_hints=local)
    grid:bf16[Inputs,Owners,Block]=tcl.reshape(allproj)
    slab:bf16[Owners,Block]=tcl.slice(grid,Inputs,0)
    keys_slab:bf16[Owners,Block]=tcl.slice(grid,Inputs,1)
    values_slab:bf16[Owners,Block]=tcl.slice(grid,Inputs,2)
    k0:bf16[Owners,Vec]=tcl.slice(keys_slab,Block,820,output_axis=Vec)
    v0:bf16[Owners,Vec]=tcl.slice(values_slab,Block,948,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,384,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,432,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,436,output_axis=Query)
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
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def combinedorecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=combinedopaired(q,k,v,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def combinedorecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=combinedorecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def combinedcpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    Inputs=tcl.Axis(3)
    columns:bf16[Inputs,X]=tcl.concat([q,k,v],output_axis_at=(Inputs,0))
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    weights:bf16[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    allproj:bf16[Inputs,Cluster,OwnersPerCluster,Block]=einsum_dpe_typed(columns,weights,[Inputs,Cluster,OwnersPerCluster,Block],tcl.bf16,compiler_hints=layout)
    grid:bf16[Inputs,Owners,Block]=tcl.reshape(allproj)
    slab:bf16[Owners,Block]=tcl.slice(grid,Inputs,0)
    keys_slab:bf16[Owners,Block]=tcl.slice(grid,Inputs,1)
    values_slab:bf16[Owners,Block]=tcl.slice(grid,Inputs,2)
    k0:bf16[Owners,Vec]=tcl.slice(keys_slab,Block,820,output_axis=Vec)
    v0:bf16[Owners,Vec]=tcl.slice(values_slab,Block,948,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,384,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,432,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,436,output_axis=Query)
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
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def combinedcrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=combinedcpaired(q,k,v,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def combinedcrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=combinedcrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def combinedcopaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    Inputs=tcl.Axis(3)
    columns:bf16[Inputs,X]=tcl.concat([q,k,v],output_axis_at=(Inputs,0))
    Owners=tcl.Axis(8)
    Block=tcl.Axis(P.size.div_exact(8))
    Query=tcl.Axis(384)
    Relative=tcl.Axis(48)
    Sinks=tcl.Axis(3)
    Vec=tcl.Axis(128)
    OwnersPerCluster=tcl.Axis(4)
    weights:bf16[Cluster,OwnersPerCluster,Block,X]=tcl.reshape(packed)
    local=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[OwnersPerCluster]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    allproj:bf16[Inputs,Cluster,OwnersPerCluster,Block]=einsum_dpe_typed(columns,weights,[Inputs,Cluster,OwnersPerCluster,Block],tcl.bf16,compiler_hints=layout)
    grid:bf16[Inputs,Owners,Block]=tcl.reshape(allproj)
    slab:bf16[Owners,Block]=tcl.slice(grid,Inputs,0)
    keys_slab:bf16[Owners,Block]=tcl.slice(grid,Inputs,1)
    values_slab:bf16[Owners,Block]=tcl.slice(grid,Inputs,2)
    k0:bf16[Owners,Vec]=tcl.slice(keys_slab,Block,820,output_axis=Vec)
    v0:bf16[Owners,Vec]=tcl.slice(values_slab,Block,948,output_axis=Vec)
    rawk:bf16[H,D]=tcl.reshape(k0)
    rawv:bf16[H,D]=tcl.reshape(v0)
    q0:bf16[Owners,Query]=tcl.slice(slab,Block,0,output_axis=Query)
    r0:bf16[Owners,Relative]=tcl.slice(slab,Block,384,output_axis=Relative)
    s0:bf16[Owners,Sinks]=tcl.slice(slab,Block,432,output_axis=Sinks)
    g0:bf16[Owners,Query]=tcl.slice(slab,Block,436,output_axis=Query)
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
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def combinedcorecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=combinedcopaired(q,k,v,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def combinedcorecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=combinedcorecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

