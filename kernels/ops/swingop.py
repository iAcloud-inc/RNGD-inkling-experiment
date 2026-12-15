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

from backv import fastback

@tcl.kernel
def readplain(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],packed:bf16[All,X],N:tcl.Axis,P:tcl.Axis,H:tcl.Axis,D:tcl.Axis)->(bf16[P],bf16[H,D],bf16[H,D]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    Cluster=tcl.Axis(2)
    Half=tcl.Axis(All.size.div_exact(2))
    Side=tcl.Axis(1024)
    proj=grouped(q,packed,Cluster,Half,False)
    projected:bf16[P]=tcl.slice(proj,All,0,output_axis=P)
    k1:bf16[Side]=tcl.slice(proj,All,P.size,output_axis=Side)
    v1:bf16[Side]=tcl.slice(proj,All,P.size+Side.size,output_axis=Side)
    rawk:bf16[H,D]=tcl.reshape(k1)
    rawv:bf16[H,D]=tcl.reshape(v1)
    return projected,rawk,rawv

@tcl.kernel
def attplain(x:bf16[B,X],projected:bf16[P],rawk:bf16[H,D],rawv:bf16[H,D],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]])->bf16[H,G,D]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dummy:bf16[X]=tcl.reshape(x)
    km=_update_conv(dummy,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(dummy,rawv,vt,vd,tap,slot,vh,False)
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
    if True:
        qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
        dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=hp)
        qk:f32[H,G,S]=tcl.reshape(dots)
    else:
        qk:f32[H,G,S]=einsum_dpe_typed(query,new_k,[H,G,S],tcl.f32)
    masked:f32[H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if True:
        vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
        pr:bf16[Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
        att:bf16[H,G,D]=tcl.reshape(act)
    else:
        att:bf16[H,G,D]=einsum_dpe_typed(probs,new_v,[H,G,D],tcl.bf16)
    gated:bf16[H,G,D]=_gate_output(att,gate)
    return gated

@tcl.kernel
def emitplain(x:bf16[B,X],gated:bf16[H,G,D],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],out:bf16[X,H,G,D],hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    att:bf16[X]=einsum_dpe_typed(gated,out,[X],tcl.bf16)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    y=fastback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    return y

@tcl.kernel
def middleplain(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],gated:bf16[H,G,D],out:bf16[X,H,G,D],hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],nextaq:f32[Q,X],nextnorm:bf16[X],nextpacked:bf16[All,X],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,P:tcl.Axis)->(bf16[B,X],bf16[P],bf16[H,D],bf16[H,D]):
    hidden=emitplain(x,gated,s0,s1,s2,s3,out,hc,wc,keep,mq,mn,gate,bias,w,gu,w2,gd,hm,wc2,N,K,V,F)
    px,pk,pv=readplain(hidden,s0,s1,s2,s3,nextaq,nextnorm,nextpacked,N,P,H,D)
    return hidden,px,pk,pv

@tcl.kernel
def swingplain(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],projected:bf16[P],rawk:bf16[H,D],rawv:bf16[H,D],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          out:bf16[X,H,G,D],hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],nextaq:f32[Q,X],nextnorm:bf16[X],nextpacked:bf16[All,X],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(bf16[B,X],bf16[P],bf16[H,D],bf16[H,D]):
    gated=attplain(x,projected,rawk,rawv,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,qg,rg,bank,keys,values)
    hidden=emitplain(x,gated,s0,s1,s2,s3,out,hc,wc,keep,mq,mn,gate,bias,w,gu,w2,gd,hm,wc2,N,K,V,F)
    px,pk,pv=readplain(hidden,s0,s1,s2,s3,nextaq,nextnorm,nextpacked,N,P,H,D)
    return hidden,px,pk,pv

@tcl.kernel
def orbitplain(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],gated:bf16[H,G,D],out:bf16[X,H,G,D],hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],nextaq:f32[Q,X],nextnorm:bf16[X],nextpacked:bf16[All,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,P:tcl.Axis)->(bf16[B,X],bf16[H,G,D]):
    hidden=emitplain(x,gated,s0,s1,s2,s3,out,hc,wc,keep,mq,mn,gate,bias,w,gu,w2,gd,hm,wc2,N,K,V,F)
    px,pk,pv=readplain(hidden,s0,s1,s2,s3,nextaq,nextnorm,nextpacked,N,P,H,D)
    y=attplain(hidden,px,pk,pv,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,qg,rg,bank,keys,values)
    return hidden,y

@tcl.kernel
def readrecur(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],kp:bf16[A,H,D,X],packed:bf16[P,X],msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],N:tcl.Axis,P:tcl.Axis)->(bf16[P],bf16[H,D],bf16[H,D]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    Cluster=tcl.Axis(2)
    Half=tcl.Axis(P.size.div_exact(2))
    pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
    dots2:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
    rawk:bf16[H,D]=tcl.slice(dots2,A,0)
    rawv:bf16[H,D]=tcl.slice(dots2,A,1)
    projected=grouped(q,packed,Cluster,Half,True)
    return projected,rawk,rawv

@tcl.kernel
def attrecur(x:bf16[B,X],projected:bf16[P],rawk:bf16[H,D],rawv:bf16[H,D],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]])->bf16[H,G,D]:
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    dummy:bf16[X]=tcl.reshape(x)
    km=_update_conv(dummy,rawk,kt,kd,tap,slot,kh,False)
    vm=_update_conv(dummy,rawv,vt,vd,tap,slot,vh,False)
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
    if True:
        qx:bf16[Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[S,Cluster,Head,D]=tcl.reshape(new_k)
        dots:f32[Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk:f32[H,G,S]=tcl.reshape(dots)
    else:
        qk:f32[H,G,S]=einsum_dpe_typed(query,new_k,[H,G,S],tcl.f32)
    masked:f32[H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if True:
        vx:bf16[S,Cluster,Head,D]=tcl.reshape(new_v)
        pr:bf16[Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[Cluster,Head,G,D]=einsum_dpe_typed(pr,vx,[Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
        att:bf16[H,G,D]=tcl.reshape(act)
    else:
        att:bf16[H,G,D]=einsum_dpe_typed(probs,new_v,[H,G,D],tcl.bf16)
    gated:bf16[H,G,D]=_gate_output(att,gate)
    return gated

@tcl.kernel
def emitrecur(x:bf16[B,X],gated:bf16[H,G,D],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],out:bf16[X,H,G,D],hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    Cluster=tcl.Axis(2)
    SubX=tcl.Axis(X.size.div_exact(2))
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    mat:bf16[Cluster,SubX,H,G,D]=tcl.reshape(out)
    result:bf16[Cluster,SubX]=einsum_dpe_typed(gated,mat,[Cluster,SubX],tcl.bf16,compiler_hints=layout)
    att:bf16[X]=tcl.reshape(result)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    y=fastback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    return y

@tcl.kernel
def middlerecur(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],gated:bf16[H,G,D],out:bf16[X,H,G,D],hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],nextaq:f32[Q,X],nextnorm:bf16[Three,X],nextkp:bf16[A,H,D,X],nextpacked:bf16[P,X],nextmsg:f32[B,Four,X],nextqd:bf16[Three,Rank,XX],nextqu:bf16[Three,A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,P:tcl.Axis)->(bf16[B,X],bf16[P],bf16[H,D],bf16[H,D]):
    hidden=emitrecur(x,gated,s0,s1,s2,s3,out,hc,wc,keep,mq,mn,msg,md,mu,gate,bias,w,gu,w2,gd,hm,wc2,N,K,V,F)
    px,pk,pv=readrecur(hidden,s0,s1,s2,s3,nextaq,nextnorm,nextkp,nextpacked,nextmsg,nextqd,nextqu,N,P)
    return hidden,px,pk,pv

@tcl.kernel
def swingrecur(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],projected:bf16[P],rawk:bf16[H,D],rawv:bf16[H,D],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          out:bf16[X,H,G,D],hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],nextaq:f32[Q,X],nextnorm:bf16[Three,X],nextkp:bf16[A,H,D,X],nextpacked:bf16[P,X],nextmsg:f32[B,Four,X],nextqd:bf16[Three,Rank,XX],nextqu:bf16[Three,A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(bf16[B,X],bf16[P],bf16[H,D],bf16[H,D]):
    gated=attrecur(x,projected,rawk,rawv,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,qg,rg,bank,keys,values)
    hidden=emitrecur(x,gated,s0,s1,s2,s3,out,hc,wc,keep,mq,mn,msg,md,mu,gate,bias,w,gu,w2,gd,hm,wc2,N,K,V,F)
    px,pk,pv=readrecur(hidden,s0,s1,s2,s3,nextaq,nextnorm,nextkp,nextpacked,nextmsg,nextqd,nextqu,N,P)
    return hidden,px,pk,pv

@tcl.kernel
def orbitrecur(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],gated:bf16[H,G,D],out:bf16[X,H,G,D],hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],nextaq:f32[Q,X],nextnorm:bf16[Three,X],nextkp:bf16[A,H,D,X],nextpacked:bf16[P,X],nextmsg:f32[B,Four,X],nextqd:bf16[Three,Rank,XX],nextqu:bf16[Three,A,X,Rank],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,P:tcl.Axis)->(bf16[B,X],bf16[H,G,D]):
    hidden=emitrecur(x,gated,s0,s1,s2,s3,out,hc,wc,keep,mq,mn,msg,md,mu,gate,bias,w,gu,w2,gd,hm,wc2,N,K,V,F)
    px,pk,pv=readrecur(hidden,s0,s1,s2,s3,nextaq,nextnorm,nextkp,nextpacked,nextmsg,nextqd,nextqu,N,P)
    y=attrecur(hidden,px,pk,pv,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,qg,rg,bank,keys,values)
    return hidden,y

