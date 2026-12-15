from __future__ import annotations

import furiosa.tcl as tcl

from speedgate import *

from pitch29 import orderxflatplainfront,orderxpitchrecurfront

from fastm import table_lookup

@tcl.kernel
def bankup(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,Stride,G,B],gain:f32[E],
               R:tcl.Axis,tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    slab:f8_e4[Chip,T,C,Q,Stride,G,B]=tcl.gather(w,index,E)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.slice(slab,Stride,0,output_axis=R)
    sa:bf16[T,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def bankdn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,Stride,G,B],gain:f32[E],
               R:tcl.Axis,tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    slab:f8_e4[Chip,T,C,Q,Stride,G,B]=tcl.gather(w,index,E)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.slice(slab,Stride,0,output_axis=R)
    sa:bf16[T,J,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,C,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def bankback(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Up,M,V],gu:f32[Z],
          w2:f8_e4[Z,Down,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,Y:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=bankup(data,ids,w,gu,Y,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=bankdn(mid,ids,w2,gd,Y,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def bankplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Up,M,V],gu:f32[Z],
          w2:f8_e4[Z,Down,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,Y:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=bankback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,Y,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def bankrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Up,M,V],gu:f32[Z],
          w2:f8_e4[Z,Down,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,Y:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=bankback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,Y,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

