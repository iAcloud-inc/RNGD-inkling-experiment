from __future__ import annotations

from teamop import residentbody, tcl, fixed_sliding_qkv, pair_qkv, fixed_post_attention, packed_post_attention_gate, normalize_completed

@tcl.kernel
def teamplainfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[B,L],slot:i32[B],ages:i32[B,S],bit:i32[B,Ux],
        lanes:i32[B],row:i32[B],kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],vh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
        keys:tcl.MutTensor[tcl.bf16,[F,H,D]],values:tcl.MutTensor[tcl.bf16,[F,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          pin:tcl.constexpr[bool],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    ar=residentbody(yq,yq,yq,tap,slot,ages,bit,lanes,row,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,pin)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,mn,N)
    return skip,act

@tcl.kernel
def teamrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[B,L],slot:i32[B],ages:i32[B,S],bit:i32[B,Ux],
        lanes:i32[B],row:i32[B],kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],vh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
        keys:tcl.MutTensor[tcl.bf16,[F,H,D]],values:tcl.MutTensor[tcl.bf16,[F,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],pin:tcl.constexpr[bool],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    ar=residentbody(yq,yk,yv,tap,slot,ages,bit,lanes,row,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,pin)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def teamplainedge0(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],yq:bf16[B,X],tap:i32[B,L],slot:i32[B],ages:i32[B,S],bit:i32[B,Ux],
        lanes:i32[B],row:i32[B],kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],vh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
        keys:tcl.MutTensor[tcl.bf16,[F,H,D]],values:tcl.MutTensor[tcl.bf16,[F,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          pin:tcl.constexpr[bool],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    ar=residentbody(yq,yq,yq,tap,slot,ages,bit,lanes,row,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,pin)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,done,s1,s2,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def teamplainedge1(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[B,L],slot:i32[B],ages:i32[B,S],bit:i32[B,Ux],
        lanes:i32[B],row:i32[B],kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],vh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
        keys:tcl.MutTensor[tcl.bf16,[F,H,D]],values:tcl.MutTensor[tcl.bf16,[F,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          pin:tcl.constexpr[bool],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    ar=residentbody(yq,yq,yq,tap,slot,ages,bit,lanes,row,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,pin)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,done,s2,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def teamplainedge2(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[B,L],slot:i32[B],ages:i32[B,S],bit:i32[B,Ux],
        lanes:i32[B],row:i32[B],kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],vh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
        keys:tcl.MutTensor[tcl.bf16,[F,H,D]],values:tcl.MutTensor[tcl.bf16,[F,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          pin:tcl.constexpr[bool],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    ar=residentbody(yq,yq,yq,tap,slot,ages,bit,lanes,row,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,pin)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,done,s3,mq,mn,U)
    return done,skip,act

@tcl.kernel
def teamplainedge3(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[B,L],slot:i32[B],ages:i32[B,S],bit:i32[B,Ux],
        lanes:i32[B],row:i32[B],kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],vh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
        keys:tcl.MutTensor[tcl.bf16,[F,H,D]],values:tcl.MutTensor[tcl.bf16,[F,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          pin:tcl.constexpr[bool],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq=fixed_sliding_qkv(s0,s1,s2,s3,x,aq,norm,N)
    ar=residentbody(yq,yq,yq,tap,slot,ages,bit,lanes,row,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,True,pin)
    done=normalize_completed(x)
    skip,act=fixed_post_attention(x,ar,hc,wc,keep,s0,s1,s2,done,mq,mn,U)
    return done,skip,act

@tcl.kernel
def teamrecuredge1(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[B,L],slot:i32[B],ages:i32[B,S],bit:i32[B,Ux],
        lanes:i32[B],row:i32[B],kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],vh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
        keys:tcl.MutTensor[tcl.bf16,[F,H,D]],values:tcl.MutTensor[tcl.bf16,[F,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],pin:tcl.constexpr[bool],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    ar=residentbody(yq,yk,yv,tap,slot,ages,bit,lanes,row,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,pin)
    done=normalize_completed(x)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,done,s2,s3,mq,msg,md,mu,mn,U)
    return done,skip,act

@tcl.kernel
def teamrecuredge2(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[B,L],slot:i32[B],ages:i32[B,S],bit:i32[B,Ux],
        lanes:i32[B],row:i32[B],kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],vh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
        keys:tcl.MutTensor[tcl.bf16,[F,H,D]],values:tcl.MutTensor[tcl.bf16,[F,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],pin:tcl.constexpr[bool],N:tcl.Axis,U:tcl.Axis)->(f32[B,X],f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    ar=residentbody(yq,yk,yv,tap,slot,ages,bit,lanes,row,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,pin)
    done=normalize_completed(x)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,done,s3,mq,msg,md,mu,mn,U)
    return done,skip,act

