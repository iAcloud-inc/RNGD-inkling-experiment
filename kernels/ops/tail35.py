from __future__ import annotations

import furiosa.tcl as tcl

from pitch29 import orderxflatplainfront

from spanop import linearin,linearout

from speedgate import gateit

from decoder_state import fixed_post_mlp,folded_post

from mxprogram import mxfast

from fastm import uplive,dnlive,batch_middle

@tcl.kernel
def mxstep(skip:f32[B,X],act:bf16[B,X],mx:bf16[Chunks,Z,Sz],offsets:f32[Z],up:f8_e4[Z,F2,Do,V],ex:u8[Z,F2,Do],down:f8_e4[Z,X,Fo,V],ey:u8[Z,X,Fo],hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    mlp=mxfast(act,mx,offsets,up,ex,down,ey,K,F)
    return fixed_post_mlp(skip,mlp,hm,wc2)

@tcl.kernel
def mxcutnext(skip:f32[B,X],act:bf16[B,X],mx:bf16[Chunks,Z,Sz],offsets:f32[Z],up:f8_e4[Z,F2,Do,V],ex:u8[Z,F2,Do],down:f8_e4[Z,X,Fo,V],ey:u8[Z,X,Fo],hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    h=mxstep(skip,act,mx,offsets,up,ex,down,ey,hm,wc2,K,F)
    y,t=orderxflatplainfront(h,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return y,t

@tcl.kernel
def mxlast(skip:f32[B,X],act:bf16[B,X],mx:bf16[Chunks,Z,Sz],offsets:f32[Z],up:f8_e4[Z,F2,Do,V],ex:u8[Z,F2,Do],down:f8_e4[Z,X,Fo,V],ey:u8[Z,X,Fo],hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis,K:tcl.Axis,F:tcl.Axis)->(bf16[B,X],bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    h=mxstep(skip,act,mx,offsets,up,ex,down,ey,hm,wc2,K,F)
    q,r,a,t=linearin(h,s0,s1,s2,s3,aq,norm,pos,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,keys,values,N)
    return h,q,r,a,t

@tcl.kernel
def mxfinish(att:bf16[H,G,D],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],mn:bf16[X],mx:bf16[Chunks,Z,Sz],offsets:f32[Z],up:f8_e4[Z,F2,Do,V],ex:u8[Z,F2,Do],down:f8_e4[Z,X,Fo,V],ey:u8[Z,X,Fo],hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    skip,act=linearout(att,gate,out,x,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return mxstep(skip,act,mx,offsets,up,ex,down,ey,hm,wc2,K,F)

@tcl.kernel
def nvstep(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:u8[Z,Y,M,Tbl],scale:f8_e4[Z,Y,M],gu:f32[Z],
        w2:u8[Z,Y,I,Tbl],scale2:f8_e4[Z,Y,I],gd:f32[Z],hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,F:tcl.Axis,V:tcl.Axis)->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,3,False)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=uplive(data,ids,w,scale,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    output:bf16[B,K,Y]=dnlive(mid,ids,w2,scale2,gd,1)
    return folded_post(skip,output,hm,wc2)

@tcl.kernel
def nvcutnext(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:u8[Z,Y,M,Tbl],scale:f8_e4[Z,Y,M],gu:f32[Z],
        w2:u8[Z,Y,I,Tbl],scale2:f8_e4[Z,Y,I],gd:f32[Z],hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,F:tcl.Axis,V:tcl.Axis)->(f32[B,X],bf16[B,X]):
    h=nvstep(skip,act,gate,bias,w,scale,gu,w2,scale2,gd,hm,wc2,K,F,V)
    y,t=orderxflatplainfront(h,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return y,t

