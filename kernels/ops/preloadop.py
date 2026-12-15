from __future__ import annotations

import furiosa.tcl as tcl

from backv import fastback

from posop import pinplainfront,hoistrecurfront,hoistpaired,pinshared,pair_qkv,fixed_sliding_qkv

from furiosa.tcl import experimental

@tcl.kernel
def evplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    out:bf16[X,H,G,D]=experimental.load(ext_out)
    hidden=fastback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    result,act2=pinplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def eqplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          ext_packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    packed:bf16[All,X]=experimental.load(ext_packed)
    hidden=fastback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    result,act2=pinplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def ebplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[All,X],qg:bf16[H,G,D],rg:bf16[H,G,R],ext_bank:bf16[E,W,R],ext_out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    bank:bf16[E,W,R]=experimental.load(ext_bank)
    out:bf16[X,H,G,D]=experimental.load(ext_out)
    hidden=fastback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    result,act2=pinplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def evrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    out:bf16[X,H,G,D]=experimental.load(ext_out)
    hidden=fastback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    result,act2=hoistrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def eqrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          ext_packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    packed:bf16[P,X]=experimental.load(ext_packed)
    hidden=fastback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    result,act2=hoistrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def ebrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],ext_bank:bf16[E,W,R],ext_out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    bank:bf16[E,W,R]=experimental.load(ext_bank)
    out:bf16[X,H,G,D]=experimental.load(ext_out)
    hidden=fastback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    result,act2=hoistrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def ekrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          ext_kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],ext_qd:bf16[Three,Rank,XX],ext_qu:bf16[Three,A,X,Rank],ext_md:bf16[Rank,XX],ext_mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    kp:bf16[A,H,D,X]=experimental.load(ext_kp)
    qd:bf16[Three,Rank,XX]=experimental.load(ext_qd)
    qu:bf16[Three,A,X,Rank]=experimental.load(ext_qu)
    md:bf16[Rank,XX]=experimental.load(ext_md)
    mu:bf16[A,X,Rank]=experimental.load(ext_mu)
    hidden=fastback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    result,act2=hoistrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def eorecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],ext_qd:bf16[Three,Rank,XX],ext_qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    qd:bf16[Three,Rank,XX]=experimental.load(ext_qd)
    qu:bf16[Three,A,X,Rank]=experimental.load(ext_qu)
    out:bf16[X,H,G,D]=experimental.load(ext_out)
    hidden=fastback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    result,act2=hoistrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def ezrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          ext_kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    kp:bf16[A,H,D,X]=experimental.load(ext_kp)
    out:bf16[X,H,G,D]=experimental.load(ext_out)
    hidden=fastback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    result,act2=hoistrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def ecrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],ext_qd:bf16[Three,Rank,XX],ext_qu:bf16[Three,A,X,Rank],ext_md:bf16[Rank,XX],ext_mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    qd:bf16[Three,Rank,XX]=experimental.load(ext_qd)
    qu:bf16[Three,A,X,Rank]=experimental.load(ext_qu)
    md:bf16[Rank,XX]=experimental.load(ext_md)
    mu:bf16[A,X,Rank]=experimental.load(ext_mu)
    hidden=fastback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    result,act2=hoistrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

