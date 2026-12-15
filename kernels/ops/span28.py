from __future__ import annotations

import furiosa.tcl as tcl

from paged_serving import _quantize,_position_log_scale,_project_append_kv,binary_mul

from device_attention import (_ring_slot,_tap_slots,_update_conv,_l2_clip,rms_norm_no_scale_bf16_naive,
    _scaled_l2_clip,_gate_output,QK_THRESHOLD,REL_THRESHOLD,einsum_dpe_typed)

from decoder_state import fixed_qkv,pair_qkv,fixed_post_attention,packed_post_attention_gate

from spanop import linearin,linearout,cyclein,cycleout

from gate25 import backrgunit

from gemv import dual

from jointlow import compensated

from backv import fastback

@tcl.kernel
def compactpacked(x: bf16[X], packed: f8_e4[P,X], pg: bf16[P], H: tcl.Axis, G: tcl.Axis, D: tcl.Axis, R: tcl.Axis,
) -> (bf16[H,G,D], bf16[H,G,R], bf16[H,G], bf16[H,G,D]):
    Query = tcl.Axis(H.size * G.size * D.size)
    Relative = tcl.Axis(H.size * G.size * R.size)
    Sink = tcl.Axis(H.size * G.size)
    SinkPadded = tcl.Axis(32)
    tcl.static_assert(P.size == 2 * Query.size + Relative.size + SinkPadded.size)
    result = dual(x,packed,pg)
    q_flat: bf16[Query] = tcl.slice(result, P, 0, output_axis=Query)
    r_flat: bf16[Relative] = tcl.slice(result, P, Query.size, output_axis=Relative)
    s_flat: bf16[Sink] = tcl.slice(result, P, Query.size + Relative.size, output_axis=Sink)
    g_flat: bf16[Query] = tcl.slice(result, P, Query.size + Relative.size + SinkPadded.size, output_axis=Query)
    q: bf16[H,G,D] = tcl.reshape(q_flat)
    relative: bf16[H,G,R] = tcl.reshape(r_flat)
    sink: bf16[H,G] = tcl.reshape(s_flat)
    gate: bf16[H,G,D] = tcl.reshape(g_flat)
    return q, relative, sink, gate

@tcl.kernel
def compactpart(hidden: bf16[X],
    position: i32[T],
    packed: f8_e4[P,X], pg: bf16[P],
    q_gain: bf16[H,G,D],
    r_gain: bf16[H,G,R],
) -> tuple[bf16[H,G,D], bf16[H,G,R], bf16[H,G], bf16[H,G,D]]:
    tcl.static_assert(T.size == 1)
    scalar: tcl.Tensor[tcl.i32, []] = tcl.reshape(position)
    scale: tcl.Tensor[tcl.f32, []] = _position_log_scale(scalar)
    q_raw, r_raw, sink, gate = compactpacked(hidden, packed, pg, H, G, D, R)
    q_clipped: bf16[H, G, D] = _scaled_l2_clip(q_raw, q_gain, D, QK_THRESHOLD)
    r_clipped: bf16[H, G, R] = _scaled_l2_clip(r_raw, r_gain, R, REL_THRESHOLD)
    query: bf16[H, G, D] = binary_mul(q_clipped, scale, output_type=tcl.bf16)
    relative: bf16[H, G, R] = binary_mul(r_clipped, scale, output_type=tcl.bf16)
    return query, relative, sink, gate

@tcl.kernel
def compactinput(q:bf16[X],k:bf16[X],v:bf16[X],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          split:tcl.constexpr[bool])->(bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    if split:
        scalar:tcl.Tensor[tcl.i32,[]]=tcl.reshape(pos)
        pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
        dots:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
        rawk:bf16[H,D]=tcl.slice(dots,A,0)
        rawv:bf16[H,D]=tcl.slice(dots,A,1)
        lags:i32[L]=tcl.arange(L)
        tap:i32[L]=_tap_slots(scalar,lags)
        slot:i32[T]=_ring_slot(pos,3)
        km=_update_conv(k,rawk,kt,kd,tap,slot,kh,True)
        vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,True)
        kr:bf16[H,D]=_l2_clip(km,D)
        vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
        tk:bf16[T,H,D]=tcl.reshape(kr)
        tv:bf16[T,H,D]=tcl.reshape(vr)
        keys.copy_(_quantize(tk))
        values.copy_(_quantize(tv))
    else:
        tmp=_project_append_kv(k,v,pos,kp,kt,vt,kd,vd,kh,vh,keys,values,tcl.f8_e4)
    a,b,c,d=compactpart(q,pos,packed,pg,qg,rg)
    return a,b,c,d

@tcl.kernel
def compactfinish(att:bf16[H,G,D],gate:bf16[H,G,D],out:f8_e4[X,H,G,D],og:bf16[X])->bf16[X]:
    Q=tcl.Axis(H.size*G.size*D.size)
    v:bf16[H,G,D]=_gate_output(att,gate)
    mat:f8_e4[X,Q]=tcl.reshape(out)
    x:bf16[Q]=tcl.reshape(v)
    return dual(x,mat,og)

@tcl.kernel
def compactlinearin(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis)->(bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    qa,ka,va=fixed_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(qa)
    k:bf16[X]=tcl.reshape(ka)
    v:bf16[X]=tcl.reshape(va)
    a,b,c,d=compactinput(q,k,v,pos,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,keys,values,True)
    return a,b,c,d

@tcl.kernel
def compactbeforelinear(skip:f32[B,X],act:bf16[B,X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(bf16[B,X],bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    hidden=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    q,r,s,t=compactlinearin(hidden,s0,s1,s2,s3,aq,norm,pos,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,keys,values,N)
    return hidden,q,r,s,t

@tcl.kernel
def compactlinearout(att:bf16[H,G,D],gate:bf16[H,G,D],out:f8_e4[X,H,G,D],og:bf16[X],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],mn:bf16[X],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    h=compactfinish(att,gate,out,og)
    ar:bf16[B,X]=tcl.reshape(h)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def compactafterlinear(att:bf16[H,G,D],gate:bf16[H,G,D],out:f8_e4[X,H,G,D],og:bf16[X],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],mn:bf16[X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    skip,act=compactlinearout(att,gate,out,og,x,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    y=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    return y

@tcl.kernel
def compactcyclein(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis)->(bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    qa,ka,va=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(qa)
    k:bf16[X]=tcl.reshape(ka)
    v:bf16[X]=tcl.reshape(va)
    a,b,c,d=compactinput(q,k,v,pos,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,keys,values,True)
    return a,b,c,d

@tcl.kernel
def compactbeforecycle(skip:f32[B,X],act:bf16[B,X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(bf16[B,X],bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    hidden=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    q,r,s,t=compactcyclein(hidden,s0,s1,s2,s3,aq,norm,msg,qd,qu,pos,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,keys,values,N)
    return hidden,q,r,s,t

@tcl.kernel
def compactcycleout(att:bf16[H,G,D],gate:bf16[H,G,D],out:f8_e4[X,H,G,D],og:bf16[X],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],mn:bf16[X],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    h=compactfinish(att,gate,out,og)
    ar:bf16[B,X]=tcl.reshape(h)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def compactaftercycle(att:bf16[H,G,D],gate:bf16[H,G,D],out:f8_e4[X,H,G,D],og:bf16[X],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],mn:bf16[X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    skip,act=compactcycleout(att,gate,out,og,x,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    y=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    return y

@tcl.kernel
def adjustpacked(x: bf16[X], packed: f8_e4[P,X], pg: bf16[P], H: tcl.Axis, G: tcl.Axis, D: tcl.Axis, R: tcl.Axis,
) -> (bf16[H,G,D], bf16[H,G,R], bf16[H,G], bf16[H,G,D]):
    Query = tcl.Axis(H.size * G.size * D.size)
    Relative = tcl.Axis(H.size * G.size * R.size)
    Sink = tcl.Axis(H.size * G.size)
    SinkPadded = tcl.Axis(32)
    tcl.static_assert(P.size == 2 * Query.size + Relative.size + SinkPadded.size)
    result = compensated(x,packed,pg)
    q_flat: bf16[Query] = tcl.slice(result, P, 0, output_axis=Query)
    r_flat: bf16[Relative] = tcl.slice(result, P, Query.size, output_axis=Relative)
    s_flat: bf16[Sink] = tcl.slice(result, P, Query.size + Relative.size, output_axis=Sink)
    g_flat: bf16[Query] = tcl.slice(result, P, Query.size + Relative.size + SinkPadded.size, output_axis=Query)
    q: bf16[H,G,D] = tcl.reshape(q_flat)
    relative: bf16[H,G,R] = tcl.reshape(r_flat)
    sink: bf16[H,G] = tcl.reshape(s_flat)
    gate: bf16[H,G,D] = tcl.reshape(g_flat)
    return q, relative, sink, gate

@tcl.kernel
def adjustpart(hidden: bf16[X],
    position: i32[T],
    packed: f8_e4[P,X], pg: bf16[P],
    q_gain: bf16[H,G,D],
    r_gain: bf16[H,G,R],
) -> tuple[bf16[H,G,D], bf16[H,G,R], bf16[H,G], bf16[H,G,D]]:
    tcl.static_assert(T.size == 1)
    scalar: tcl.Tensor[tcl.i32, []] = tcl.reshape(position)
    scale: tcl.Tensor[tcl.f32, []] = _position_log_scale(scalar)
    q_raw, r_raw, sink, gate = adjustpacked(hidden, packed, pg, H, G, D, R)
    q_clipped: bf16[H, G, D] = _scaled_l2_clip(q_raw, q_gain, D, QK_THRESHOLD)
    r_clipped: bf16[H, G, R] = _scaled_l2_clip(r_raw, r_gain, R, REL_THRESHOLD)
    query: bf16[H, G, D] = binary_mul(q_clipped, scale, output_type=tcl.bf16)
    relative: bf16[H, G, R] = binary_mul(r_clipped, scale, output_type=tcl.bf16)
    return query, relative, sink, gate

@tcl.kernel
def adjustinput(q:bf16[X],k:bf16[X],v:bf16[X],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          split:tcl.constexpr[bool])->(bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    if split:
        scalar:tcl.Tensor[tcl.i32,[]]=tcl.reshape(pos)
        pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
        dots:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
        rawk:bf16[H,D]=tcl.slice(dots,A,0)
        rawv:bf16[H,D]=tcl.slice(dots,A,1)
        lags:i32[L]=tcl.arange(L)
        tap:i32[L]=_tap_slots(scalar,lags)
        slot:i32[T]=_ring_slot(pos,3)
        km=_update_conv(k,rawk,kt,kd,tap,slot,kh,True)
        vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,True)
        kr:bf16[H,D]=_l2_clip(km,D)
        vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
        tk:bf16[T,H,D]=tcl.reshape(kr)
        tv:bf16[T,H,D]=tcl.reshape(vr)
        keys.copy_(_quantize(tk))
        values.copy_(_quantize(tv))
    else:
        tmp=_project_append_kv(k,v,pos,kp,kt,vt,kd,vd,kh,vh,keys,values,tcl.f8_e4)
    a,b,c,d=adjustpart(q,pos,packed,pg,qg,rg)
    return a,b,c,d

@tcl.kernel
def adjustfinish(att:bf16[H,G,D],gate:bf16[H,G,D],out:f8_e4[X,H,G,D],og:bf16[X])->bf16[X]:
    Q=tcl.Axis(H.size*G.size*D.size)
    v:bf16[H,G,D]=_gate_output(att,gate)
    mat:f8_e4[X,Q]=tcl.reshape(out)
    x:bf16[Q]=tcl.reshape(v)
    return compensated(x,mat,og)

@tcl.kernel
def adjustlinearin(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis)->(bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    qa,ka,va=fixed_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(qa)
    k:bf16[X]=tcl.reshape(ka)
    v:bf16[X]=tcl.reshape(va)
    a,b,c,d=adjustinput(q,k,v,pos,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,keys,values,True)
    return a,b,c,d

@tcl.kernel
def adjustbeforelinear(skip:f32[B,X],act:bf16[B,X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(bf16[B,X],bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    hidden=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    q,r,s,t=adjustlinearin(hidden,s0,s1,s2,s3,aq,norm,pos,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,keys,values,N)
    return hidden,q,r,s,t

@tcl.kernel
def adjustlinearout(att:bf16[H,G,D],gate:bf16[H,G,D],out:f8_e4[X,H,G,D],og:bf16[X],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],mn:bf16[X],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    h=adjustfinish(att,gate,out,og)
    ar:bf16[B,X]=tcl.reshape(h)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def adjustafterlinear(att:bf16[H,G,D],gate:bf16[H,G,D],out:f8_e4[X,H,G,D],og:bf16[X],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],mn:bf16[X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    skip,act=adjustlinearout(att,gate,out,og,x,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    y=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    return y

@tcl.kernel
def adjustcyclein(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis)->(bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    qa,ka,va=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(qa)
    k:bf16[X]=tcl.reshape(ka)
    v:bf16[X]=tcl.reshape(va)
    a,b,c,d=adjustinput(q,k,v,pos,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,keys,values,True)
    return a,b,c,d

@tcl.kernel
def adjustbeforecycle(skip:f32[B,X],act:bf16[B,X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(bf16[B,X],bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    hidden=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    q,r,s,t=adjustcyclein(hidden,s0,s1,s2,s3,aq,norm,msg,qd,qu,pos,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,keys,values,N)
    return hidden,q,r,s,t

@tcl.kernel
def adjustcycleout(att:bf16[H,G,D],gate:bf16[H,G,D],out:f8_e4[X,H,G,D],og:bf16[X],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],mn:bf16[X],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    h=adjustfinish(att,gate,out,og)
    ar:bf16[B,X]=tcl.reshape(h)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def adjustaftercycle(att:bf16[H,G,D],gate:bf16[H,G,D],out:f8_e4[X,H,G,D],og:bf16[X],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],mn:bf16[X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    skip,act=adjustcycleout(att,gate,out,og,x,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    y=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    return y

@tcl.kernel
def routedbeforelinear(skip:f32[B,X],act:bf16[B,X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(bf16[B,X],bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    hidden=backrgunit(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    q,r,s,t=linearin(hidden,s0,s1,s2,s3,aq,norm,pos,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,keys,values,N)
    return hidden,q,r,s,t

@tcl.kernel
def routedafterlinear(att:bf16[H,G,D],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],mn:bf16[X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    skip,act=linearout(att,gate,out,x,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    y=backrgunit(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    return y

@tcl.kernel
def routedbeforecycle(skip:f32[B,X],act:bf16[B,X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(bf16[B,X],bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    hidden=backrgunit(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    q,r,s,t=cyclein(hidden,s0,s1,s2,s3,aq,norm,msg,qd,qu,pos,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,keys,values,N)
    return hidden,q,r,s,t

@tcl.kernel
def routedaftercycle(att:bf16[H,G,D],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],mn:bf16[X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    skip,act=cycleout(att,gate,out,x,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    y=backrgunit(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    return y

