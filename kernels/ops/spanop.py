from __future__ import annotations

import furiosa.tcl as tcl

from fullqs import front

from paged_serving import _finish_attention

from decoder_state import fixed_qkv,pair_qkv,fixed_post_attention,packed_post_attention_gate

@tcl.kernel
def cyclein(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis)->(bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    qa,ka,va=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(qa)
    k:bf16[X]=tcl.reshape(ka)
    v:bf16[X]=tcl.reshape(va)
    a,b,c,d=front(q,k,v,pos,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,keys,values,True)
    return a,b,c,d

@tcl.kernel
def cycleout(att:bf16[H,G,D],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],mn:bf16[X],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    h=_finish_attention(att,gate,out)
    ar:bf16[B,X]=tcl.reshape(h)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def linearin(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis)->(bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    qa,ka,va=fixed_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(qa)
    k:bf16[X]=tcl.reshape(ka)
    v:bf16[X]=tcl.reshape(va)
    a,b,c,d=front(q,k,v,pos,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,keys,values,True)
    return a,b,c,d

@tcl.kernel
def linearout(att:bf16[H,G,D],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],mn:bf16[X],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    h=_finish_attention(att,gate,out)
    ar:bf16[B,X]=tcl.reshape(h)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

