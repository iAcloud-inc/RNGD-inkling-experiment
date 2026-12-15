from __future__ import annotations

import furiosa.tcl as tcl

from bridgeop import sealrecover,afterlinear,aftercycle

from spanop import linearout,cycleout

from speedgate import rapidback

@tcl.kernel
def fuselinear(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],mn:bf16[X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    att=sealrecover(q,r,bank,rows,ids,ages,slab_k,slab_v,sink,pos,tab)
    skip,act=linearout(att,gate,out,x,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    y=rapidback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,False)
    return y

@tcl.kernel
def exitlinear(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],mn:bf16[X],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    att=sealrecover(q,r,bank,rows,ids,ages,slab_k,slab_v,sink,pos,tab)
    skip,act=linearout(att,gate,out,x,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def fusecycle(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],mn:bf16[X],wg:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->bf16[B,X]:
    att=sealrecover(q,r,bank,rows,ids,ages,slab_k,slab_v,sink,pos,tab)
    skip,act=cycleout(att,gate,out,x,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    y=rapidback(skip,act,wg,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,False)
    return y

@tcl.kernel
def exitcycle(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub],gate:bf16[H,G,D],out:bf16[X,H,G,D],x:bf16[B,X],
             hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],
             s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],mq:f32[Q,X],msg:f32[B,Four,X],md:bf16[Rank,XX],mu:bf16[A,X,Rank],mn:bf16[X],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    att=sealrecover(q,r,bank,rows,ids,ages,slab_k,slab_v,sink,pos,tab)
    skip,act=cycleout(att,gate,out,x,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

