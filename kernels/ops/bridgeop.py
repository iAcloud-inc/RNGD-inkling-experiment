from __future__ import annotations

import furiosa.tcl as tcl

from spanop import linearin,cyclein,linearout,cycleout

from backv import fastback

from lastg import joined

from phaseg import recover

from splitg import cold

@tcl.kernel
def beforelinear(skip:f32[B,X],act:bf16[B,X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(bf16[B,X],bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    hidden=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    q,r,s,t=linearin(hidden,s0,s1,s2,s3,aq,norm,pos,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,keys,values,N)
    return hidden,q,r,s,t

@tcl.kernel
def afterlinear(att:bf16[H,G,D],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],mn:bf16[X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    skip,act=linearout(att,gate,out,x,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    y=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    return y

@tcl.kernel
def endlinear(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],m:f32[H,G],z:f32[H,G],num:f32[H,G,D],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],mn:bf16[X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    att=joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m,z,num,tcl.f8_e4,True)
    skip,act=linearout(att,gate,out,x,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    y=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    return y

@tcl.kernel
def beforecycle(skip:f32[B,X],act:bf16[B,X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],
            aq:f32[Three,X],norm:bf16[Three,X],msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(bf16[B,X],bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    hidden=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    q,r,s,t=cyclein(hidden,s0,s1,s2,s3,aq,norm,msg,qd,qu,pos,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,keys,values,N)
    return hidden,q,r,s,t

@tcl.kernel
def aftercycle(att:bf16[H,G,D],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],mn:bf16[X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    skip,act=cycleout(att,gate,out,x,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    y=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    return y

@tcl.kernel
def endcycle(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],m:f32[H,G],z:f32[H,G],num:f32[H,G,D],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],mn:bf16[X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    att=joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m,z,num,tcl.f8_e4,True)
    skip,act=cycleout(att,gate,out,x,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    y=fastback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,1,True,1)
    return y

@tcl.kernel
def sealrecover(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m,z,num=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    att=joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m,z,num,tcl.f8_e4,True)
    return att

@tcl.kernel
def sealcold(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m,z,num=cold(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    att=joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m,z,num,tcl.f8_e4,True)
    return att

