from __future__ import annotations

import furiosa.tcl as tcl

from device_attention import (_kv_values,_ring_slot,_ages,_relative_indices,_scaled_l2_clip,_attention_scores,
                              _gate_output,_packed_query,einsum_dpe_typed,softmax_with_sink_exp_sink,softmax_with_sink_normalize,
                              REL_THRESHOLD,QK_THRESHOLD,_update_conv,_tap_slots,_l2_clip,rms_norm_no_scale_bf16_naive)

@tcl.kernel
def grouped(x:bf16[X],pw:bf16[P,X],W:tcl.Axis,Packed:tcl.Axis,split:tcl.constexpr[bool])->bf16[P]:
    if split:
        layout=tcl.context(layout={tcl.Cluster:W})
        mat:bf16[W,Packed,X]=tcl.reshape(pw)
        raw:bf16[W,Packed]=einsum_dpe_typed(x,mat,[W,Packed],tcl.bf16,compiler_hints=layout)
        col:bf16[P]=tcl.reshape(raw)
        return col
    else:
        return einsum_dpe_typed(x,pw,[P],tcl.bf16)

from decoder_state import normalize_completed, pair_qkv, fixed_sliding_qkv, fixed_post_attention, packed_post_attention_gate, folded_post

from route import duela

@tcl.kernel
def position_plan(pos:i32[T],L:tcl.Axis,S:tcl.Axis,Ux:tcl.Axis,W:tcl.Axis)->(i32[L],i32[T],i32[T],i32[S],i32[Ux]):
    scalar:tcl.Tensor[tcl.i32,[]]=tcl.reshape(pos)
    lags:i32[L]=tcl.arange(L)
    tap:i32[L]=_tap_slots(scalar,lags)
    slot:i32[T]=_ring_slot(pos,3)
    slots:i32[S]=tcl.arange(S)
    ages:i32[S]=_ages(scalar,slots)
    lanes:i32[Ux,W]=tcl.reshape(ages)
    starts:i32[Ux]=tcl.slice(lanes,W,0)
    bit:i32[Ux]=_relative_indices(starts,True,1023)
    row:i32[T]=_ring_slot(pos,1023)
    return tap,slot,row,ages,bit

@tcl.kernel
def hoistpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    bias:bf16[H,G,S]=einsum_dpe_typed(rel,profile,[H,G,S],tcl.bf16)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    if hsplit:
        qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
        dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk:f32[H,G,S]=tcl.reshape(dots)
    else:
        qk:f32[H,G,S]=einsum_dpe_typed(query,new_k,[H,G,S],tcl.f32)
    masked:f32[H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if hsplit:
        vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
        pr:bf16[Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
        att:bf16[H,G,D]=tcl.reshape(act)
    else:
        att:bf16[H,G,D]=einsum_dpe_typed(probs,new_v,[H,G,D],tcl.bf16)
    gated:bf16[H,G,D]=_gate_output(att,gate)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def hoistshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    bias:bf16[H,G,S]=einsum_dpe_typed(rel,profile,[H,G,S],tcl.bf16)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    if hsplit:
        qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
        dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk:f32[H,G,S]=tcl.reshape(dots)
    else:
        qk:f32[H,G,S]=einsum_dpe_typed(query,new_k,[H,G,S],tcl.f32)
    masked:f32[H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if hsplit:
        vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
        pr:bf16[Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
        att:bf16[H,G,D]=tcl.reshape(act)
    else:
        att:bf16[H,G,D]=einsum_dpe_typed(probs,new_v,[H,G,D],tcl.bf16)
    gated:bf16[H,G,D]=_gate_output(att,gate)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def hoistplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=hoistshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def hoistrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=hoistpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def hoistplainedge0(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],yq:bf16[B,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    q:bf16[X]=tcl.reshape(yq)
    att=hoistshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,done,s1,s2,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def hoistplainedge1(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=hoistshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,done,s2,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def hoistplainedge2(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=hoistshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,done,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def hoistplainedge3(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=hoistshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,done,mq,mn,U)
    return done,skip,act

@tcl.kernel
def hoistrecuredge1(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=hoistpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,done,s2,s3,mq,msg,md,mu,mn,U)
    return done,skip,act

@tcl.kernel
def hoistrecuredge2(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=hoistpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,done,s3,mq,msg,md,mu,mn,U)
    return done,skip,act

@tcl.kernel
def pinpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    bias:bf16[H,G,S]=einsum_dpe_typed(rel,profile,[H,G,S],tcl.bf16)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    if hsplit:
        qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
        dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=hp)
        qk:f32[H,G,S]=tcl.reshape(dots)
    else:
        qk:f32[H,G,S]=einsum_dpe_typed(query,new_k,[H,G,S],tcl.f32)
    masked:f32[H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if hsplit:
        vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
        pr:bf16[Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
        att:bf16[H,G,D]=tcl.reshape(act)
    else:
        att:bf16[H,G,D]=einsum_dpe_typed(probs,new_v,[H,G,D],tcl.bf16)
    gated:bf16[H,G,D]=_gate_output(att,gate)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def pinshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    bias:bf16[H,G,S]=einsum_dpe_typed(rel,profile,[H,G,S],tcl.bf16)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    if hsplit:
        qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
        dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=hp)
        qk:f32[H,G,S]=tcl.reshape(dots)
    else:
        qk:f32[H,G,S]=einsum_dpe_typed(query,new_k,[H,G,S],tcl.f32)
    masked:f32[H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if hsplit:
        vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
        pr:bf16[Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
        att:bf16[H,G,D]=tcl.reshape(act)
    else:
        att:bf16[H,G,D]=einsum_dpe_typed(probs,new_v,[H,G,D],tcl.bf16)
    gated:bf16[H,G,D]=_gate_output(att,gate)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def pinplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=pinshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def pinrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=pinpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def pinplainedge0(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],yq:bf16[B,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    q:bf16[X]=tcl.reshape(yq)
    att=pinshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,done,s1,s2,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def pinplainedge1(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=pinshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,done,s2,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def pinplainedge2(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=pinshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,done,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def pinplainedge3(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=pinshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,done,mq,mn,U)
    return done,skip,act

@tcl.kernel
def pinrecuredge1(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=pinpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,done,s2,s3,mq,msg,md,mu,mn,U)
    return done,skip,act

@tcl.kernel
def pinrecuredge2(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=pinpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,done,s3,mq,msg,md,mu,mn,U)
    return done,skip,act

@tcl.kernel
def psplitpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    bias:bf16[H,G,S]=einsum_dpe_typed(rel,profile,[H,G,S],tcl.bf16)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    if hsplit:
        qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
        dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk:f32[H,G,S]=tcl.reshape(dots)
    else:
        qk:f32[H,G,S]=einsum_dpe_typed(query,new_k,[H,G,S],tcl.f32)
    masked:f32[H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if hsplit:
        vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
        pr:bf16[Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
        att:bf16[H,G,D]=tcl.reshape(act)
    else:
        att:bf16[H,G,D]=einsum_dpe_typed(probs,new_v,[H,G,D],tcl.bf16)
    gated:bf16[H,G,D]=_gate_output(att,gate)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def psplitshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    bias:bf16[H,G,S]=einsum_dpe_typed(rel,profile,[H,G,S],tcl.bf16)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    if hsplit:
        qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
        dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk:f32[H,G,S]=tcl.reshape(dots)
    else:
        qk:f32[H,G,S]=einsum_dpe_typed(query,new_k,[H,G,S],tcl.f32)
    masked:f32[H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if hsplit:
        vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
        pr:bf16[Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
        att:bf16[H,G,D]=tcl.reshape(act)
    else:
        att:bf16[H,G,D]=einsum_dpe_typed(probs,new_v,[H,G,D],tcl.bf16)
    gated:bf16[H,G,D]=_gate_output(att,gate)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def psplitplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=psplitshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def psplitrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=psplitpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def psplitplainedge0(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],yq:bf16[B,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    q:bf16[X]=tcl.reshape(yq)
    att=psplitshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,done,s1,s2,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def psplitplainedge1(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=psplitshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,done,s2,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def psplitplainedge2(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=psplitshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,done,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def psplitplainedge3(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=psplitshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,done,mq,mn,U)
    return done,skip,act

@tcl.kernel
def psplitrecuredge1(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=psplitpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,done,s2,s3,mq,msg,md,mu,mn,U)
    return done,skip,act

@tcl.kernel
def psplitrecuredge2(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=psplitpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,done,s3,mq,msg,md,mu,mn,U)
    return done,skip,act

@tcl.kernel
def pfullpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    bias:bf16[H,G,S]=einsum_dpe_typed(rel,profile,[H,G,S],tcl.bf16)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    if hsplit:
        qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
        dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=hp)
        qk:f32[H,G,S]=tcl.reshape(dots)
    else:
        qk:f32[H,G,S]=einsum_dpe_typed(query,new_k,[H,G,S],tcl.f32)
    masked:f32[H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if hsplit:
        vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
        pr:bf16[Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
        att:bf16[H,G,D]=tcl.reshape(act)
    else:
        att:bf16[H,G,D]=einsum_dpe_typed(probs,new_v,[H,G,D],tcl.bf16)
    gated:bf16[H,G,D]=_gate_output(att,gate)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def pfullshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    bias:bf16[H,G,S]=einsum_dpe_typed(rel,profile,[H,G,S],tcl.bf16)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    if hsplit:
        qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
        dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=hp)
        qk:f32[H,G,S]=tcl.reshape(dots)
    else:
        qk:f32[H,G,S]=einsum_dpe_typed(query,new_k,[H,G,S],tcl.f32)
    masked:f32[H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if hsplit:
        vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
        pr:bf16[Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
        att:bf16[H,G,D]=tcl.reshape(act)
    else:
        att:bf16[H,G,D]=einsum_dpe_typed(probs,new_v,[H,G,D],tcl.bf16)
    gated:bf16[H,G,D]=_gate_output(att,gate)
    if split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def pfullplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=pfullshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def pfullrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=pfullpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def pfullplainedge0(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],yq:bf16[B,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    q:bf16[X]=tcl.reshape(yq)
    att=pfullshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,done,s1,s2,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def pfullplainedge1(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=pfullshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,done,s2,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def pfullplainedge2(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=pfullshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,done,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def pfullplainedge3(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=pfullshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,done,mq,mn,U)
    return done,skip,act

@tcl.kernel
def pfullrecuredge1(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=pfullpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,done,s2,s3,mq,msg,md,mu,mn,U)
    return done,skip,act

@tcl.kernel
def pfullrecuredge2(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=pfullpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,done,s3,mq,msg,md,mu,mn,U)
    return done,skip,act

@tcl.kernel
def poutpaired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    bias:bf16[H,G,S]=einsum_dpe_typed(rel,profile,[H,G,S],tcl.bf16)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    if hsplit:
        qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
        dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk:f32[H,G,S]=tcl.reshape(dots)
    else:
        qk:f32[H,G,S]=einsum_dpe_typed(query,new_k,[H,G,S],tcl.f32)
    masked:f32[H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if hsplit:
        vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
        pr:bf16[Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
        att:bf16[H,G,D]=tcl.reshape(act)
    else:
        att:bf16[H,G,D]=einsum_dpe_typed(probs,new_v,[H,G,D],tcl.bf16)
    gated:bf16[H,G,D]=_gate_output(att,gate)
    if not split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def poutshared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    bias:bf16[H,G,S]=einsum_dpe_typed(rel,profile,[H,G,S],tcl.bf16)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    if hsplit:
        qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
        dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk:f32[H,G,S]=tcl.reshape(dots)
    else:
        qk:f32[H,G,S]=einsum_dpe_typed(query,new_k,[H,G,S],tcl.f32)
    masked:f32[H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if hsplit:
        vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
        pr:bf16[Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
        att:bf16[H,G,D]=tcl.reshape(act)
    else:
        att:bf16[H,G,D]=einsum_dpe_typed(probs,new_v,[H,G,D],tcl.bf16)
    gated:bf16[H,G,D]=_gate_output(att,gate)
    if not split:
        mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
        result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
        y:bf16[X]=tcl.reshape(result)
        return y
    else:
        return einsum_dpe_typed(gated,out,[X],tcl.bf16)

@tcl.kernel
def poutplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=poutshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def poutrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=poutpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def poutplainedge0(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],yq:bf16[B,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    q:bf16[X]=tcl.reshape(yq)
    att=poutshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,done,s1,s2,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def poutplainedge1(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=poutshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,done,s2,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def poutplainedge2(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=poutshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,done,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def poutplainedge3(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=poutshared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,done,mq,mn,U)
    return done,skip,act

@tcl.kernel
def poutrecuredge1(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=poutpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,done,s2,s3,mq,msg,md,mu,mn,U)
    return done,skip,act

@tcl.kernel
def poutrecuredge2(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=poutpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    done=normalize_completed(x)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,done,s3,mq,msg,md,mu,mn,U)
    return done,skip,act

