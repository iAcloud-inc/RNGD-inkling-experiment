from __future__ import annotations

import furiosa.tcl as tcl

from device_attention import (_kv_values,_ring_slot,_ages,_relative_indices,_scaled_l2_clip,_attention_scores,
                              _gate_output,_packed_query,einsum_dpe_typed,softmax_with_sink_exp_sink,softmax_with_sink_normalize,
                              REL_THRESHOLD,QK_THRESHOLD,_update_conv,_tap_slots,_l2_clip,rms_norm_no_scale_bf16_naive)

from posop import grouped

from speedgate import rapidback

from decoder_state import fixed_sliding_qkv,pair_qkv,fixed_post_attention,packed_post_attention_gate

from device_attention import _convolve

from fastm import table_lookup

from furiosa.kernels.common.tensor import broadcast_to

@tcl.tensor_operation
def delta(row,slot):
    return tcl.operation.subi(row,slot)

@tcl.tensor_operation
def change(check,fresh,old):
    swapped=tcl.operation.where(check==0,fresh,old)
    return tcl.commit.typecast(swapped,tcl.bf16)

@tcl.tensor_operation
def from_columns(check,rows,which):
    one=tcl.operation.where(check==0,rows,0.)
    value=tcl.operation.reduce(one,axes=[which],op=tcl.Addf)
    return tcl.commit.typecast(value,tcl.bf16)

@tcl.tensor_operation
def gen_offsets(tap,lane,width):
    y=tcl.operation.addi(tcl.operation.muli(tap,width),lane)
    return tcl.commit.typecast(y,tcl.i16)

@tcl.kernel
def cycle(res:bf16[H,D],taps:bf16[L,H,D],tap:i32[L],slot:i32[T],
          history:tcl.MutTensor[tcl.bf16,[L,H,D]],mode:tcl.constexpr[int])->bf16[H,D]:
    Other=tcl.Axis(L.size)
    rows:i32[L]=tcl.arange(L)
    pos:tcl.Tensor[tcl.i32,[]]=tcl.reshape(slot)
    diff:i32[L]=delta(rows,pos)
    if mode==1:
        updated:bf16[L,H,D]=change(diff,res,history)
        windows:bf16[L,H,D]=tcl.gather(updated,tap,L)
    elif mode==2:
        updated:bf16[L,H,D]=change(diff,res,history)
        order:i32[Other]=tcl.arange(Other)
        arranged:bf16[Other,H,D]=tcl.reshape(updated)
        order_diff:i32[L,Other]=delta(tap,order)
        tiled:bf16[L,Other,H,D]=broadcast_to(arranged,[L,Other,H,D])
        windows:bf16[L,H,D]=from_columns(order_diff,tiled,Other)
    else:
        updated:bf16[L,H,D]=change(diff,res,history)
        Size=tcl.Axis(L.size*H.size*D.size)
        All=tcl.Axis(H.size*D.size)
        lane:i32[All]=tcl.arange(All)
        ix:i16[L,All]=gen_offsets(tap,lane,All.size)
        flat:bf16[Size]=tcl.reshape(updated)
        values:bf16[L,All]=table_lookup(ix,flat)
        windows:bf16[L,H,D]=tcl.reshape(values)
    result:bf16[H,D]=_convolve(windows,taps,res,L,5.0**-0.5)
    history.copy_(updated)
    return result

@tcl.kernel
def tap1shared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    km=cycle(rawk,kt,tap,slot,kh,1)
    vm=cycle(rawv,vt,tap,slot,vh,1)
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
def tap1plainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=tap1shared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def tap1plain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=tap1plainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def tap1paired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    km=cycle(rawk,kt,tap,slot,kh,1)
    vm=cycle(rawv,vt,tap,slot,vh,1)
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
def tap1recurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=tap1paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def tap1recur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=tap1recurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def tap2shared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    km=cycle(rawk,kt,tap,slot,kh,2)
    vm=cycle(rawv,vt,tap,slot,vh,2)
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
def tap2plainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=tap2shared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def tap2plain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=tap2plainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def tap2paired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    km=cycle(rawk,kt,tap,slot,kh,2)
    vm=cycle(rawv,vt,tap,slot,vh,2)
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
def tap2recurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=tap2paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def tap2recur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=tap2recurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def tap3shared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    km=cycle(rawk,kt,tap,slot,kh,3)
    vm=cycle(rawv,vt,tap,slot,vh,3)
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
def tap3plainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=tap3shared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def tap3plain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=tap3plainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def tap3paired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    km=cycle(rawk,kt,tap,slot,kh,3)
    vm=cycle(rawv,vt,tap,slot,vh,3)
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
def tap3recurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=tap3paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def tap3recur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=tap3recurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def bank64shared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    U2=tcl.Axis(16)
    V2=tcl.Axis(4)
    grouped_ids:i32[U2,V2]=tcl.reshape(bit)
    starts:i32[U2]=tcl.slice(grouped_ids,V2,0)
    chunk:bf16[U2,W,R]=tcl.gather(bank,starts,E)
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
def bank64plainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=bank64shared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def bank64plain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=bank64plainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def bank64paired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    U2=tcl.Axis(16)
    V2=tcl.Axis(4)
    grouped_ids:i32[U2,V2]=tcl.reshape(bit)
    starts:i32[U2]=tcl.slice(grouped_ids,V2,0)
    chunk:bf16[U2,W,R]=tcl.gather(bank,starts,E)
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
def bank64recurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=bank64paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def bank64recur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=bank64recurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def bank256shared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    U2=tcl.Axis(4)
    V2=tcl.Axis(16)
    grouped_ids:i32[U2,V2]=tcl.reshape(bit)
    starts:i32[U2]=tcl.slice(grouped_ids,V2,0)
    chunk:bf16[U2,W,R]=tcl.gather(bank,starts,E)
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
def bank256plainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=bank256shared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def bank256plain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=bank256plainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def bank256paired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    U2=tcl.Axis(4)
    V2=tcl.Axis(16)
    grouped_ids:i32[U2,V2]=tcl.reshape(bit)
    starts:i32[U2]=tcl.slice(grouped_ids,V2,0)
    chunk:bf16[U2,W,R]=tcl.gather(bank,starts,E)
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
def bank256recurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=bank256paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def bank256recur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=bank256recurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def bank1024shared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    U2=tcl.Axis(1)
    V2=tcl.Axis(64)
    grouped_ids:i32[U2,V2]=tcl.reshape(bit)
    starts:i32[U2]=tcl.slice(grouped_ids,V2,0)
    chunk:bf16[U2,W,R]=tcl.gather(bank,starts,E)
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
def bank1024plainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=bank1024shared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def bank1024plain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=bank1024plainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def bank1024paired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    U2=tcl.Axis(1)
    V2=tcl.Axis(64)
    grouped_ids:i32[U2,V2]=tcl.reshape(bit)
    starts:i32[U2]=tcl.slice(grouped_ids,V2,0)
    chunk:bf16[U2,W,R]=tcl.gather(bank,starts,E)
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
def bank1024recurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=bank1024paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def bank1024recur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=bank1024recurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def both64shared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    km=cycle(rawk,kt,tap,slot,kh,2)
    vm=cycle(rawv,vt,tap,slot,vh,2)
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
    U2=tcl.Axis(16)
    V2=tcl.Axis(4)
    grouped_ids:i32[U2,V2]=tcl.reshape(bit)
    starts:i32[U2]=tcl.slice(grouped_ids,V2,0)
    chunk:bf16[U2,W,R]=tcl.gather(bank,starts,E)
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
def both64plainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=both64shared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def both64plain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=both64plainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def both64paired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    km=cycle(rawk,kt,tap,slot,kh,2)
    vm=cycle(rawv,vt,tap,slot,vh,2)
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
    U2=tcl.Axis(16)
    V2=tcl.Axis(4)
    grouped_ids:i32[U2,V2]=tcl.reshape(bit)
    starts:i32[U2]=tcl.slice(grouped_ids,V2,0)
    chunk:bf16[U2,W,R]=tcl.gather(bank,starts,E)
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
def both64recurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=both64paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def both64recur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=both64recurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def both256shared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    km=cycle(rawk,kt,tap,slot,kh,2)
    vm=cycle(rawv,vt,tap,slot,vh,2)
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
    U2=tcl.Axis(4)
    V2=tcl.Axis(16)
    grouped_ids:i32[U2,V2]=tcl.reshape(bit)
    starts:i32[U2]=tcl.slice(grouped_ids,V2,0)
    chunk:bf16[U2,W,R]=tcl.gather(bank,starts,E)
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
def both256plainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=both256shared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def both256plain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=both256plainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def both256paired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    km=cycle(rawk,kt,tap,slot,kh,2)
    vm=cycle(rawv,vt,tap,slot,vh,2)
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
    U2=tcl.Axis(4)
    V2=tcl.Axis(16)
    grouped_ids:i32[U2,V2]=tcl.reshape(bit)
    starts:i32[U2]=tcl.slice(grouped_ids,V2,0)
    chunk:bf16[U2,W,R]=tcl.gather(bank,starts,E)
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
def both256recurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=both256paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def both256recur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=both256recurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def both1024shared(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    km=cycle(rawk,kt,tap,slot,kh,2)
    vm=cycle(rawv,vt,tap,slot,vh,2)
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
    U2=tcl.Axis(1)
    V2=tcl.Axis(64)
    grouped_ids:i32[U2,V2]=tcl.reshape(bit)
    starts:i32[U2]=tcl.slice(grouped_ids,V2,0)
    chunk:bf16[U2,W,R]=tcl.gather(bank,starts,E)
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
def both1024plainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=both1024shared(q,q,q,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def both1024plain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=both1024plainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def both1024paired(q:bf16[X],k:bf16[X],v:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],kp:bf16[A,H,D,X],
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
    km=cycle(rawk,kt,tap,slot,kh,2)
    vm=cycle(rawv,vt,tap,slot,vh,2)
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
    U2=tcl.Axis(1)
    V2=tcl.Axis(64)
    grouped_ids:i32[U2,V2]=tcl.reshape(bit)
    starts:i32[U2]=tcl.slice(grouped_ids,V2,0)
    chunk:bf16[U2,W,R]=tcl.gather(bank,starts,E)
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
def both1024recurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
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
    att=both1024paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def both1024recur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=both1024recurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

