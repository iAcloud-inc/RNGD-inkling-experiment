from __future__ import annotations

import furiosa.tcl as tcl

from decoder_state import normalize_completed, pair_qkv, fixed_sliding_qkv, fixed_post_attention, packed_post_attention_gate, folded_post

from route import duela

from quick import shared, paired

@tcl.kernel
def plain(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],pos:i32[T],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=shared(q,q,q,pos,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    y=duela(act,gate,bias,w,gu,w2,gd,K,V,F)
    result=folded_post(skip,y,hm,wc2)
    return result

@tcl.kernel
def plainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],pos:i32[T],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    att=shared(q,q,q,pos,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,False,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def back(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    y=duela(act,gate,bias,w,gu,w2,gd,K,V,F)
    result=folded_post(skip,y,hm,wc2)
    return result

@tcl.kernel
def recur(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=paired(q,k,v,pos,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    y=duela(act,gate,bias,w,gu,w2,gd,K,V,F)
    result=folded_post(skip,y,hm,wc2)
    return result

@tcl.kernel
def recurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],pos:i32[T],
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
    att=paired(q,k,v,pos,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

