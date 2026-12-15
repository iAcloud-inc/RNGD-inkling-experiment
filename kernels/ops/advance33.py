from __future__ import annotations

from speedgate import *

from pitch29 import orderxflatplainfront,orderxpitchrecurfront

@tcl.kernel
def initiatorplain(act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,K],i32[B,K],bf16[B,K,Y],bf16[B,K,F]):
    gains,ids=gateit(act,gate,bias,K,3,True)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=upstore(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    return gains,ids,upper,m

@tcl.kernel
def advancegateorderxflatplain(skip:f32[B,X],act:bf16[B,X],gains:f32[B,K],ids:i32[B,K],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X],f32[B,K],i32[B,K]):
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=upstore(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    expert_out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    expert_values:f32[B,K,Y]=typecast(expert_out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(expert_values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    residual_row:bf16[B,X]=tcl.reshape(merged)
    hidden=fixed_post_mlp(skip,residual_row,hm,wc2)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    ng,ni=gateit(act2,gate,bias,K,3,True)
    return result,act2,ng,ni

@tcl.kernel
def advanceuporderxflatplain(skip:f32[B,X],upper:bf16[B,K,Y],gains:f32[B,K],ids:i32[B,K],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,K,Y],f32[B,K],i32[B,K]):
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    expert_out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    expert_values:f32[B,K,Y]=typecast(expert_out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(expert_values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    residual_row:bf16[B,X]=tcl.reshape(merged)
    hidden=fixed_post_mlp(skip,residual_row,hm,wc2)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    ng,ni=gateit(act2,gate,bias,K,3,True)
    data:bf16[B,M,V]=tcl.reshape(act2)
    nu:bf16[B,K,Y]=upstore(data,ni,w,gu,1)
    return result,nu,ng,ni

@tcl.kernel
def advancemidorderxflatplain(skip:f32[B,X],m:bf16[B,K,F],ids:i32[B,K],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,K,F],i32[B,K]):
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    expert_out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    expert_values:f32[B,K,Y]=typecast(expert_out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(expert_values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    residual_row:bf16[B,X]=tcl.reshape(merged)
    hidden=fixed_post_mlp(skip,residual_row,hm,wc2)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    ng,ni=gateit(act2,gate,bias,K,3,True)
    data:bf16[B,M,V]=tcl.reshape(act2)
    nu:bf16[B,K,Y]=upstore(data,ni,w,gu,1)
    nm:bf16[B,K,F]=batch_middle(nu,ng,F)
    return result,nm,ni

@tcl.kernel
def initiatorrecur(act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,K],i32[B,K],bf16[B,K,Y],bf16[B,K,F]):
    gains,ids=gateit(act,gate,bias,K,2,False)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=upstore(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    return gains,ids,upper,m

@tcl.kernel
def advancegateorderxpitchrecur(skip:f32[B,X],act:bf16[B,X],gains:f32[B,K],ids:i32[B,K],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X],f32[B,K],i32[B,K]):
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=upstore(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    expert_out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    expert_values:f32[B,K,Y]=typecast(expert_out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(expert_values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    residual_row:bf16[B,X]=tcl.reshape(merged)
    hidden=fixed_post_mlp(skip,residual_row,hm,wc2)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    ng,ni=gateit(act2,gate,bias,K,2,False)
    return result,act2,ng,ni

@tcl.kernel
def advanceuporderxpitchrecur(skip:f32[B,X],upper:bf16[B,K,Y],gains:f32[B,K],ids:i32[B,K],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,K,Y],f32[B,K],i32[B,K]):
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    expert_out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    expert_values:f32[B,K,Y]=typecast(expert_out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(expert_values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    residual_row:bf16[B,X]=tcl.reshape(merged)
    hidden=fixed_post_mlp(skip,residual_row,hm,wc2)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    ng,ni=gateit(act2,gate,bias,K,2,False)
    data:bf16[B,M,V]=tcl.reshape(act2)
    nu:bf16[B,K,Y]=upstore(data,ni,w,gu,1)
    return result,nu,ng,ni

@tcl.kernel
def advancemidorderxpitchrecur(skip:f32[B,X],m:bf16[B,K,F],ids:i32[B,K],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,K,F],i32[B,K]):
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    expert_out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    expert_values:f32[B,K,Y]=typecast(expert_out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(expert_values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    residual_row:bf16[B,X]=tcl.reshape(merged)
    hidden=fixed_post_mlp(skip,residual_row,hm,wc2)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    ng,ni=gateit(act2,gate,bias,K,2,False)
    data:bf16[B,M,V]=tcl.reshape(act2)
    nu:bf16[B,K,Y]=upstore(data,ni,w,gu,1)
    nm:bf16[B,K,F]=batch_middle(nu,ng,F)
    return result,nm,ni

