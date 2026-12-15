from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.tcl import experimental

from speedgate import rapidback

from pitch29 import orderxflatplainfront,orderxpitchrecurfront

@tcl.kernel
def pinpplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          ext_packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    packed:f8_e4[All,X]=experimental.load(ext_packed)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def poutplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    out:f8_e4[X,H,G,D]=experimental.load(ext_out)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def pbothplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          ext_packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    packed:f8_e4[All,X]=experimental.load(ext_packed)
    out:f8_e4[X,H,G,D]=experimental.load(ext_out)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def plastplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          ext_packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    out:f8_e4[X,H,G,D]=experimental.load(ext_out)
    packed:f8_e4[All,X]=experimental.load(ext_packed)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def pfastplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          ext_packed:f8_e4[All,X],ext_pg:bf16[All],ext_qg:bf16[H,G,D],ext_rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:f8_e4[X,H,G,D],ext_og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    packed:f8_e4[All,X]=experimental.load(ext_packed)
    pg:bf16[All]=experimental.load(ext_pg)
    qg:bf16[H,G,D]=experimental.load(ext_qg)
    rg:bf16[H,G,R]=experimental.load(ext_rg)
    out:f8_e4[X,H,G,D]=experimental.load(ext_out)
    og:bf16[X]=experimental.load(ext_og)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def pinprecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          ext_packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    packed:f8_e4[P,X]=experimental.load(ext_packed)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def poutrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    out:f8_e4[X,H,G,D]=experimental.load(ext_out)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def pbothrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          ext_packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    packed:f8_e4[P,X]=experimental.load(ext_packed)
    out:f8_e4[X,H,G,D]=experimental.load(ext_out)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def plastrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          ext_packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    out:f8_e4[X,H,G,D]=experimental.load(ext_out)
    packed:f8_e4[P,X]=experimental.load(ext_packed)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def pfastrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          ext_packed:f8_e4[P,X],ext_pg:bf16[P],ext_qg:bf16[H,G,D],ext_rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:f8_e4[X,H,G,D],ext_og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    packed:f8_e4[P,X]=experimental.load(ext_packed)
    pg:bf16[P]=experimental.load(ext_pg)
    qg:bf16[H,G,D]=experimental.load(ext_qg)
    rg:bf16[H,G,R]=experimental.load(ext_rg)
    out:f8_e4[X,H,G,D]=experimental.load(ext_out)
    og:bf16[X]=experimental.load(ext_og)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def pmsgrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],ext_qd:bf16[Three,Rank,XX],ext_qu:bf16[Three,A,X,Rank],ext_md:bf16[Rank,XX],ext_mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    qd:bf16[Three,Rank,XX]=experimental.load(ext_qd)
    qu:bf16[Three,A,X,Rank]=experimental.load(ext_qu)
    md:bf16[Rank,XX]=experimental.load(ext_md)
    mu:bf16[A,X,Rank]=experimental.load(ext_mu)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def pkvrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          ext_kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          ext_packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    kp:bf16[A,H,D,X]=experimental.load(ext_kp)
    packed:f8_e4[P,X]=experimental.load(ext_packed)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def pcorerecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          ext_kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          ext_packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],ext_out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],ext_qd:bf16[Three,Rank,XX],ext_qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    kp:bf16[A,H,D,X]=experimental.load(ext_kp)
    qd:bf16[Three,Rank,XX]=experimental.load(ext_qd)
    qu:bf16[Three,A,X,Rank]=experimental.load(ext_qu)
    packed:f8_e4[P,X]=experimental.load(ext_packed)
    out:f8_e4[X,H,G,D]=experimental.load(ext_out)
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

