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

@tcl.kernel
def headshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    proj=grouped(q,packed,Cluster,Half,split)
    projected:bf16[P]=tcl.slice(proj,All,0,output_axis=P)
    k1:bf16[Side]=tcl.slice(proj,All,P.size,output_axis=Side)
    v1:bf16[Side]=tcl.slice(proj,All,P.size+Side.size,output_axis=Side)
    rawk:bf16[H,D]=tcl.reshape(k1)
    rawv:bf16[H,D]=tcl.reshape(v1)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def headplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=headshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def headplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=headplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def headpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    projected=grouped(q,packed,Cluster,Half,split)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def headrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=headpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def headrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=headrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def ringshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    proj=grouped(q,packed,Cluster,Half,split)
    projected:bf16[P]=tcl.slice(proj,All,0,output_axis=P)
    k1:bf16[Side]=tcl.slice(proj,All,P.size,output_axis=Side)
    v1:bf16[Side]=tcl.slice(proj,All,P.size+Side.size,output_axis=Side)
    rawk:bf16[H,D]=tcl.reshape(k1)
    rawv:bf16[H,D]=tcl.reshape(v1)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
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
def ringplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=ringshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def ringplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=ringplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def ringpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    projected=grouped(q,packed,Cluster,Half,split)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=layout)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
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
def ringrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=ringpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def ringrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=ringrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def pureshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    proj=grouped(q,packed,Cluster,Half,split)
    projected:bf16[P]=tcl.slice(proj,All,0,output_axis=P)
    k1:bf16[Side]=tcl.slice(proj,All,P.size,output_axis=Side)
    v1:bf16[Side]=tcl.slice(proj,All,P.size+Side.size,output_axis=Side)
    rawk:bf16[H,D]=tcl.reshape(k1)
    rawv:bf16[H,D]=tcl.reshape(v1)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def pureplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=pureshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def pureplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=pureplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def purepaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    projected=grouped(q,packed,Cluster,Half,split)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def purerecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=purepaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def purerecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=purerecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def expshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    proj=grouped(q,packed,Cluster,Half,split)
    projected:bf16[P]=tcl.slice(proj,All,0,output_axis=P)
    k1:bf16[Side]=tcl.slice(proj,All,P.size,output_axis=Side)
    v1:bf16[Side]=tcl.slice(proj,All,P.size+Side.size,output_axis=Side)
    rawk:bf16[H,D]=tcl.reshape(k1)
    rawv:bf16[H,D]=tcl.reshape(v1)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    maximum:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=hp)
    exp:f32[Cluster,Head,G,S]=probability(logits,maximum,compiler_hints=hp)
    extra:f32[Cluster,Head,G]=probability(sx,maximum,compiler_hints=hp)
    total:f32[Cluster,Head,G]=denom(exp,extra,S,compiler_hints=hp)
    pr:bf16[Cluster,Head,G,S]=scaled(exp,total,compiler_hints=hp)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=hp)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def expplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=expshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def expplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=expplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def exppaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    projected=grouped(q,packed,Cluster,Half,split)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    maximum:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=hp)
    exp:f32[Cluster,Head,G,S]=probability(logits,maximum,compiler_hints=hp)
    extra:f32[Cluster,Head,G]=probability(sx,maximum,compiler_hints=hp)
    total:f32[Cluster,Head,G]=denom(exp,extra,S,compiler_hints=hp)
    pr:bf16[Cluster,Head,G,S]=scaled(exp,total,compiler_hints=hp)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=hp)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def exprecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=exppaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def exprecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=exprecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def lateshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    proj=grouped(q,packed,Cluster,Half,split)
    projected:bf16[P]=tcl.slice(proj,All,0,output_axis=P)
    k1:bf16[Side]=tcl.slice(proj,All,P.size,output_axis=Side)
    v1:bf16[Side]=tcl.slice(proj,All,P.size+Side.size,output_axis=Side)
    rawk:bf16[H,D]=tcl.reshape(k1)
    rawv:bf16[H,D]=tcl.reshape(v1)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    maximum:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=hp)
    exp:f32[Cluster,Head,G,S]=probability(logits,maximum,compiler_hints=hp)
    extra:f32[Cluster,Head,G]=probability(sx,maximum,compiler_hints=hp)
    total:f32[Cluster,Head,G]=denom(exp,extra,S,compiler_hints=hp)
    pr:bf16[Cluster,Head,G,S]=typecast(exp,tcl.bf16,compiler_hints=hp)
    ctx:f32[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.f32,compiler_hints=hp)
    prob:f32[Cluster,Head,G,D]=sigmoid(gx,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=gated_norm(ctx,total,prob,compiler_hints=hp)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def lateplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=lateshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def lateplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=lateplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def latepaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    projected=grouped(q,packed,Cluster,Half,split)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    maximum:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=hp)
    exp:f32[Cluster,Head,G,S]=probability(logits,maximum,compiler_hints=hp)
    extra:f32[Cluster,Head,G]=probability(sx,maximum,compiler_hints=hp)
    total:f32[Cluster,Head,G]=denom(exp,extra,S,compiler_hints=hp)
    pr:bf16[Cluster,Head,G,S]=typecast(exp,tcl.bf16,compiler_hints=hp)
    ctx:f32[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.f32,compiler_hints=hp)
    prob:f32[Cluster,Head,G,D]=sigmoid(gx,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=gated_norm(ctx,total,prob,compiler_hints=hp)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def laterecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=latepaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def laterecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=laterecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def bareshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    proj=grouped(q,packed,Cluster,Half,split)
    projected:bf16[P]=tcl.slice(proj,All,0,output_axis=P)
    k1:bf16[Side]=tcl.slice(proj,All,P.size,output_axis=Side)
    v1:bf16[Side]=tcl.slice(proj,All,P.size+Side.size,output_axis=Side)
    rawk:bf16[H,D]=tcl.reshape(k1)
    rawv:bf16[H,D]=tcl.reshape(v1)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    maximum:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=hp)
    exp:f32[Cluster,Head,G,S]=probability(logits,maximum,compiler_hints=hp)
    extra:f32[Cluster,Head,G]=probability(sx,maximum,compiler_hints=hp)
    total:f32[Cluster,Head,G]=denom(exp,extra,S,compiler_hints=hp)
    pr:bf16[Cluster,Head,G,S]=typecast(exp,tcl.bf16,compiler_hints=hp)
    ctx:f32[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.f32,compiler_hints=hp)
    prob:f32[Cluster,Head,G,D]=sigmoid(gx,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=gated_norm(ctx,total,prob,compiler_hints=hp)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def bareplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=bareshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def bareplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=bareplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def barepaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    projected=grouped(q,packed,Cluster,Half,split)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    maximum:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=hp)
    exp:f32[Cluster,Head,G,S]=probability(logits,maximum,compiler_hints=hp)
    extra:f32[Cluster,Head,G]=probability(sx,maximum,compiler_hints=hp)
    total:f32[Cluster,Head,G]=denom(exp,extra,S,compiler_hints=hp)
    pr:bf16[Cluster,Head,G,S]=typecast(exp,tcl.bf16,compiler_hints=hp)
    ctx:f32[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.f32,compiler_hints=hp)
    prob:f32[Cluster,Head,G,D]=sigmoid(gx,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=gated_norm(ctx,total,prob,compiler_hints=hp)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def barerecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=barepaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def barerecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=barerecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def cutshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    proj=grouped(q,packed,Cluster,Half,split)
    projected:bf16[P]=tcl.slice(proj,All,0,output_axis=P)
    k1:bf16[Side]=tcl.slice(proj,All,P.size,output_axis=Side)
    v1:bf16[Side]=tcl.slice(proj,All,P.size+Side.size,output_axis=Side)
    rawk:bf16[H,D]=tcl.reshape(k1)
    rawv:bf16[H,D]=tcl.reshape(v1)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    maximum:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=layout)
    exp:f32[Cluster,Head,G,S]=probability(logits,maximum,compiler_hints=layout)
    extra:f32[Cluster,Head,G]=probability(sx,maximum,compiler_hints=layout)
    total:f32[Cluster,Head,G]=denom(exp,extra,S,compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=typecast(exp,tcl.bf16,compiler_hints=layout)
    ctx:f32[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.f32,compiler_hints=hp)
    prob:f32[Cluster,Head,G,D]=sigmoid(gx,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=gated_norm(ctx,total,prob,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def cutplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=cutshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def cutplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=cutplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def cutpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    projected=grouped(q,packed,Cluster,Half,split)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=layout)
    maximum:f32[Cluster,Head,G]=peak(logits,sx,S,compiler_hints=layout)
    exp:f32[Cluster,Head,G,S]=probability(logits,maximum,compiler_hints=layout)
    extra:f32[Cluster,Head,G]=probability(sx,maximum,compiler_hints=layout)
    total:f32[Cluster,Head,G]=denom(exp,extra,S,compiler_hints=layout)
    pr:bf16[Cluster,Head,G,S]=typecast(exp,tcl.bf16,compiler_hints=layout)
    ctx:f32[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.f32,compiler_hints=hp)
    prob:f32[Cluster,Head,G,D]=sigmoid(gx,compiler_hints=layout)
    masked:bf16[Cluster,Head,G,D]=gated_norm(ctx,total,prob,compiler_hints=layout)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def cutrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=cutpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def cutrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=cutrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def railshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    proj=grouped(q,packed,Cluster,Half,split)
    projected:bf16[P]=tcl.slice(proj,All,0,output_axis=P)
    k1:bf16[Side]=tcl.slice(proj,All,P.size,output_axis=Side)
    v1:bf16[Side]=tcl.slice(proj,All,P.size+Side.size,output_axis=Side)
    rawk:bf16[H,D]=tcl.reshape(k1)
    rawv:bf16[H,D]=tcl.reshape(v1)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
def railplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=railshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def railplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=railplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def railpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    projected=grouped(q,packed,Cluster,Half,split)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
def railrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=railpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def railrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=railrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def biasshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
        kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
        packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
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
    proj=grouped(q,packed,Cluster,Half,split)
    projected:bf16[P]=tcl.slice(proj,All,0,output_axis=P)
    k1:bf16[Side]=tcl.slice(proj,All,P.size,output_axis=Side)
    v1:bf16[Side]=tcl.slice(proj,All,P.size+Side.size,output_axis=Side)
    rawk:bf16[H,D]=tcl.reshape(k1)
    rawv:bf16[H,D]=tcl.reshape(v1)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    bias:f32[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.f32,compiler_hints=hp)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=hp)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=hp)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=hp)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=hp)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def biasplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=biasshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def biasplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=biasplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def biaspaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    projected=grouped(q,packed,Cluster,Half,split)
    km=_update_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kr:bf16[H,D]=_l2_clip(km,D)
    vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    q0:bf16[Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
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
    bias:f32[Cluster,Head,G,S]=einsum_dpe_typed(rx,profile,[Cluster,Head,G,S],tcl.f32,compiler_hints=hp)
    logits:f32[Cluster,Head,G,S]=_attention_scores(dots,bias,ages,compiler_hints=hp)
    es:f32[Cluster,Head,G]=softmax_with_sink_exp_sink(logits,sx,[S],compiler_hints=hp)
    pr:bf16[Cluster,Head,G,S]=softmax_with_sink_normalize(logits,sx,es,[S],compiler_hints=hp)
    ctx:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
    masked:bf16[Cluster,Head,G,D]=_gate_output(ctx,gx,compiler_hints=hp)
    gated:bf16[H,G,D]=tcl.reshape(masked)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def biasrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=biaspaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def biasrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=biasrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

