from __future__ import annotations

import furiosa.tcl as tcl

from speedgate import *

from pitch29 import orderxflatplainfront,orderxpitchrecurfront

from fastm import table_lookup

@tcl.tensor_operation
def rowid(idx,step,off):
    v=tcl.operation.muli(idx,step)
    return tcl.operation.addi(v,off)

@tcl.kernel
def pieceup(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],scale:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    result:bf16[T,J,R]=binary_mul(row,scale)
    return result

@tcl.kernel
def piecedn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],scale:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,J,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,C,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    result:bf16[T,J,R]=binary_mul(row,scale)
    return result

@tcl.kernel
def backtwo(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    channel:i16[B,K]=typecast(ids,tcl.i16)
    UE=tcl.Axis(Z.size*2)
    UR=tcl.Axis(Y.size.div_exact(2))
    upmat:f8_e4[UE,UR,M,V]=tcl.reshape(w)
    upgain:f32[B,K]=table_lookup(channel,gu)
    upkey0:i32[B,K]=rowid(ids,2,0)
    up0:bf16[B,K,UR]=pieceup(data,upkey0,upmat,upgain,1)
    upkey1:i32[B,K]=rowid(ids,2,1)
    up1:bf16[B,K,UR]=pieceup(data,upkey1,upmat,upgain,1)
    upper:bf16[B,K,Y]=tcl.concat([up0,up1],output_axis_at=(Y,2))
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def slicetwoplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backtwo(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def slicetworecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backtwo(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def backthree(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    channel:i16[B,K]=typecast(ids,tcl.i16)
    UE=tcl.Axis(Z.size*3)
    UR=tcl.Axis(Y.size.div_exact(3))
    upmat:f8_e4[UE,UR,M,V]=tcl.reshape(w)
    upgain:f32[B,K]=table_lookup(channel,gu)
    upkey0:i32[B,K]=rowid(ids,3,0)
    up0:bf16[B,K,UR]=pieceup(data,upkey0,upmat,upgain,1)
    upkey1:i32[B,K]=rowid(ids,3,1)
    up1:bf16[B,K,UR]=pieceup(data,upkey1,upmat,upgain,1)
    upkey2:i32[B,K]=rowid(ids,3,2)
    up2:bf16[B,K,UR]=pieceup(data,upkey2,upmat,upgain,1)
    upper:bf16[B,K,Y]=tcl.concat([up0,up1,up2],output_axis_at=(Y,2))
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def slicethreeplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backthree(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def slicethreerecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backthree(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def backfour(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    channel:i16[B,K]=typecast(ids,tcl.i16)
    UE=tcl.Axis(Z.size*4)
    UR=tcl.Axis(Y.size.div_exact(4))
    upmat:f8_e4[UE,UR,M,V]=tcl.reshape(w)
    upgain:f32[B,K]=table_lookup(channel,gu)
    upkey0:i32[B,K]=rowid(ids,4,0)
    up0:bf16[B,K,UR]=pieceup(data,upkey0,upmat,upgain,1)
    upkey1:i32[B,K]=rowid(ids,4,1)
    up1:bf16[B,K,UR]=pieceup(data,upkey1,upmat,upgain,1)
    upkey2:i32[B,K]=rowid(ids,4,2)
    up2:bf16[B,K,UR]=pieceup(data,upkey2,upmat,upgain,1)
    upkey3:i32[B,K]=rowid(ids,4,3)
    up3:bf16[B,K,UR]=pieceup(data,upkey3,upmat,upgain,1)
    upper:bf16[B,K,Y]=tcl.concat([up0,up1,up2,up3],output_axis_at=(Y,2))
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def slicefourplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backfour(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def slicefourrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backfour(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def backsix(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    channel:i16[B,K]=typecast(ids,tcl.i16)
    UE=tcl.Axis(Z.size*6)
    UR=tcl.Axis(Y.size.div_exact(6))
    upmat:f8_e4[UE,UR,M,V]=tcl.reshape(w)
    upgain:f32[B,K]=table_lookup(channel,gu)
    upkey0:i32[B,K]=rowid(ids,6,0)
    up0:bf16[B,K,UR]=pieceup(data,upkey0,upmat,upgain,1)
    upkey1:i32[B,K]=rowid(ids,6,1)
    up1:bf16[B,K,UR]=pieceup(data,upkey1,upmat,upgain,1)
    upkey2:i32[B,K]=rowid(ids,6,2)
    up2:bf16[B,K,UR]=pieceup(data,upkey2,upmat,upgain,1)
    upkey3:i32[B,K]=rowid(ids,6,3)
    up3:bf16[B,K,UR]=pieceup(data,upkey3,upmat,upgain,1)
    upkey4:i32[B,K]=rowid(ids,6,4)
    up4:bf16[B,K,UR]=pieceup(data,upkey4,upmat,upgain,1)
    upkey5:i32[B,K]=rowid(ids,6,5)
    up5:bf16[B,K,UR]=pieceup(data,upkey5,upmat,upgain,1)
    upper:bf16[B,K,Y]=tcl.concat([up0,up1,up2,up3,up4,up5],output_axis_at=(Y,2))
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def slicesixplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backsix(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def slicesixrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backsix(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def backboth(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    channel:i16[B,K]=typecast(ids,tcl.i16)
    UE=tcl.Axis(Z.size*4)
    UR=tcl.Axis(Y.size.div_exact(4))
    upmat:f8_e4[UE,UR,M,V]=tcl.reshape(w)
    upgain:f32[B,K]=table_lookup(channel,gu)
    upkey0:i32[B,K]=rowid(ids,4,0)
    up0:bf16[B,K,UR]=pieceup(data,upkey0,upmat,upgain,1)
    upkey1:i32[B,K]=rowid(ids,4,1)
    up1:bf16[B,K,UR]=pieceup(data,upkey1,upmat,upgain,1)
    upkey2:i32[B,K]=rowid(ids,4,2)
    up2:bf16[B,K,UR]=pieceup(data,upkey2,upmat,upgain,1)
    upkey3:i32[B,K]=rowid(ids,4,3)
    up3:bf16[B,K,UR]=pieceup(data,upkey3,upmat,upgain,1)
    upper:bf16[B,K,Y]=tcl.concat([up0,up1,up2,up3],output_axis_at=(Y,2))
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    DE=tcl.Axis(Z.size*2)
    DR=tcl.Axis(Y.size.div_exact(2))
    dnmat:f8_e4[DE,DR,I,V]=tcl.reshape(w2)
    dngain:f32[B,K]=table_lookup(channel,gd)
    dnkey0:i32[B,K]=rowid(ids,2,0)
    dn0:bf16[B,K,DR]=piecedn(mid,dnkey0,dnmat,dngain,1)
    dnkey1:i32[B,K]=rowid(ids,2,1)
    dn1:bf16[B,K,DR]=piecedn(mid,dnkey1,dnmat,dngain,1)
    out:bf16[B,K,Y]=tcl.concat([dn0,dn1],output_axis_at=(Y,2))
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def slicebothplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backboth(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def slicebothrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backboth(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def backdown(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    channel:i16[B,K]=typecast(ids,tcl.i16)
    upper:bf16[B,K,Y]=upstore(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    DE=tcl.Axis(Z.size*2)
    DR=tcl.Axis(Y.size.div_exact(2))
    dnmat:f8_e4[DE,DR,I,V]=tcl.reshape(w2)
    dngain:f32[B,K]=table_lookup(channel,gd)
    dnkey0:i32[B,K]=rowid(ids,2,0)
    dn0:bf16[B,K,DR]=piecedn(mid,dnkey0,dnmat,dngain,1)
    dnkey1:i32[B,K]=rowid(ids,2,1)
    dn1:bf16[B,K,DR]=piecedn(mid,dnkey1,dnmat,dngain,1)
    out:bf16[B,K,Y]=tcl.concat([dn0,dn1],output_axis_at=(Y,2))
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def slicedownplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backdown(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def slicedownrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backdown(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def backmix(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    channel:i16[B,K]=typecast(ids,tcl.i16)
    UE=tcl.Axis(Z.size*3)
    UR=tcl.Axis(Y.size.div_exact(3))
    upmat:f8_e4[UE,UR,M,V]=tcl.reshape(w)
    upgain:f32[B,K]=table_lookup(channel,gu)
    UF=tcl.Axis(F.size.div_exact(3))
    upkey0:i32[B,K]=rowid(ids,3,0)
    up0:bf16[B,K,UR]=pieceup(data,upkey0,upmat,upgain,1)
    ua0:bf16[B,K,UF]=batch_middle(up0,gains,UF)
    upkey1:i32[B,K]=rowid(ids,3,1)
    up1:bf16[B,K,UR]=pieceup(data,upkey1,upmat,upgain,1)
    ua1:bf16[B,K,UF]=batch_middle(up1,gains,UF)
    upkey2:i32[B,K]=rowid(ids,3,2)
    up2:bf16[B,K,UR]=pieceup(data,upkey2,upmat,upgain,1)
    ua2:bf16[B,K,UF]=batch_middle(up2,gains,UF)
    m:bf16[B,K,F]=tcl.concat([ua0,ua1,ua2],output_axis_at=(F,2))
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    DE=tcl.Axis(Z.size*2)
    DR=tcl.Axis(Y.size.div_exact(2))
    dnmat:f8_e4[DE,DR,I,V]=tcl.reshape(w2)
    dngain:f32[B,K]=table_lookup(channel,gd)
    dnkey0:i32[B,K]=rowid(ids,2,0)
    dn0:bf16[B,K,DR]=piecedn(mid,dnkey0,dnmat,dngain,1)
    dnkey1:i32[B,K]=rowid(ids,2,1)
    dn1:bf16[B,K,DR]=piecedn(mid,dnkey1,dnmat,dngain,1)
    out:bf16[B,K,Y]=tcl.concat([dn0,dn1],output_axis_at=(Y,2))
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def slicemixplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backmix(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def slicemixrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backmix(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def backpair(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    channel:i16[B,K]=typecast(ids,tcl.i16)
    UE=tcl.Axis(Z.size*2)
    UR=tcl.Axis(Y.size.div_exact(2))
    upmat:f8_e4[UE,UR,M,V]=tcl.reshape(w)
    upgain:f32[B,K]=table_lookup(channel,gu)
    UF=tcl.Axis(F.size.div_exact(2))
    upkey0:i32[B,K]=rowid(ids,2,0)
    up0:bf16[B,K,UR]=pieceup(data,upkey0,upmat,upgain,1)
    ua0:bf16[B,K,UF]=batch_middle(up0,gains,UF)
    upkey1:i32[B,K]=rowid(ids,2,1)
    up1:bf16[B,K,UR]=pieceup(data,upkey1,upmat,upgain,1)
    ua1:bf16[B,K,UF]=batch_middle(up1,gains,UF)
    m:bf16[B,K,F]=tcl.concat([ua0,ua1],output_axis_at=(F,2))
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    DE=tcl.Axis(Z.size*2)
    DR=tcl.Axis(Y.size.div_exact(2))
    dnmat:f8_e4[DE,DR,I,V]=tcl.reshape(w2)
    dngain:f32[B,K]=table_lookup(channel,gd)
    dnkey0:i32[B,K]=rowid(ids,2,0)
    dn0:bf16[B,K,DR]=piecedn(mid,dnkey0,dnmat,dngain,1)
    dnkey1:i32[B,K]=rowid(ids,2,1)
    dn1:bf16[B,K,DR]=piecedn(mid,dnkey1,dnmat,dngain,1)
    out:bf16[B,K,Y]=tcl.concat([dn0,dn1],output_axis_at=(Y,2))
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def slicepairplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backpair(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def slicepairrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backpair(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def backhalf(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    channel:i16[B,K]=typecast(ids,tcl.i16)
    UE=tcl.Axis(Z.size*2)
    UR=tcl.Axis(Y.size.div_exact(2))
    upmat:f8_e4[UE,UR,M,V]=tcl.reshape(w)
    upgain:f32[B,K]=table_lookup(channel,gu)
    UF=tcl.Axis(F.size.div_exact(2))
    upkey0:i32[B,K]=rowid(ids,2,0)
    up0:bf16[B,K,UR]=pieceup(data,upkey0,upmat,upgain,1)
    ua0:bf16[B,K,UF]=batch_middle(up0,gains,UF)
    upkey1:i32[B,K]=rowid(ids,2,1)
    up1:bf16[B,K,UR]=pieceup(data,upkey1,upmat,upgain,1)
    ua1:bf16[B,K,UF]=batch_middle(up1,gains,UF)
    m:bf16[B,K,F]=tcl.concat([ua0,ua1],output_axis_at=(F,2))
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def slicehalfplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backhalf(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def slicehalfrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backhalf(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def backpipe(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    channel:i16[B,K]=typecast(ids,tcl.i16)
    UE=tcl.Axis(Z.size*4)
    UR=tcl.Axis(Y.size.div_exact(4))
    upmat:f8_e4[UE,UR,M,V]=tcl.reshape(w)
    upgain:f32[B,K]=table_lookup(channel,gu)
    UF=tcl.Axis(F.size.div_exact(4))
    upkey0:i32[B,K]=rowid(ids,4,0)
    up0:bf16[B,K,UR]=pieceup(data,upkey0,upmat,upgain,1)
    ua0:bf16[B,K,UF]=batch_middle(up0,gains,UF)
    upkey1:i32[B,K]=rowid(ids,4,1)
    up1:bf16[B,K,UR]=pieceup(data,upkey1,upmat,upgain,1)
    ua1:bf16[B,K,UF]=batch_middle(up1,gains,UF)
    upkey2:i32[B,K]=rowid(ids,4,2)
    up2:bf16[B,K,UR]=pieceup(data,upkey2,upmat,upgain,1)
    ua2:bf16[B,K,UF]=batch_middle(up2,gains,UF)
    upkey3:i32[B,K]=rowid(ids,4,3)
    up3:bf16[B,K,UR]=pieceup(data,upkey3,upmat,upgain,1)
    ua3:bf16[B,K,UF]=batch_middle(up3,gains,UF)
    m:bf16[B,K,F]=tcl.concat([ua0,ua1,ua2,ua3],output_axis_at=(F,2))
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def slicepipeplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backpipe(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2

@tcl.kernel
def slicepiperecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=backpipe(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

