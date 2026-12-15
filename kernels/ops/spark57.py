from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.kernels.common.contract import einsum_dpe

from furiosa.kernels.common.math import binary_add,binary_mul

from furiosa.kernels.common.softmax import softmax

from furiosa.kernels.common.tensor import typecast

from lm_head_projection import head_shard

from device_head import select_token

@tcl.tensor_operation
def rms(x,w,axis):
    s=tcl.operation.mulf(x,x)
    sq=tcl.operation.reduce(s,axes=[axis],op=tcl.Addf)
    ms=tcl.operation.divf(sq,float(axis.size))
    inv=tcl.operation.divf(1.,tcl.operation.sqrt(tcl.operation.addf(ms,1e-6)))
    h=tcl.operation.mulf(tcl.operation.mulf(x,inv),w)
    return tcl.commit.typecast(h,tcl.bf16)

@tcl.tensor_operation
def mix(x,a,axis):
    y=tcl.operation.mulf(x,a)
    return tcl.operation.reduce(y,axes=[axis],op=tcl.Addf)

@tcl.tensor_operation
def spin(a,c,other):
    y=tcl.operation.subf(tcl.operation.mulf(a,c),other)
    return tcl.commit.typecast(y,tcl.bf16)

@tcl.tensor_operation
def turn(b,c,other):
    y=tcl.operation.addf(tcl.operation.mulf(b,c),other)
    return tcl.commit.typecast(y,tcl.bf16)

@tcl.kernel
def rotary(x:bf16[T,H,D],c:f32[T,J],s:f32[T,J])->bf16[T,H,D]:
    a:bf16[T,H,J]=tcl.slice(x,D,0,output_axis=J)
    b:bf16[T,H,J]=tcl.slice(x,D,J.size,output_axis=J)
    u:f32[T,H,J]=binary_mul(a,s,tcl.f32)
    v:f32[T,H,J]=binary_mul(b,s,tcl.f32)
    left:bf16[T,H,J]=spin(a,c,v)
    right:bf16[T,H,J]=turn(b,c,u)
    out:bf16[T,H,D]=tcl.concat([left,right],output_axis_at=(D,2))
    return out

@tcl.kernel
def context(x:bf16[T,I,X],a:bf16[I],norm:bf16[X],wk:bf16[H,D,X],wv:bf16[H,D,X],kn:bf16[D],c:f32[T,J],s:f32[T,J])->(bf16[T,H,D],bf16[T,H,D]):
    m:f32[T,X]=mix(x,a,I)
    y:bf16[T,X]=rms(m,norm,X)
    k:bf16[T,H,D]=einsum_dpe(y,wk,[T,H,D],tcl.bf16)
    v:bf16[T,H,D]=einsum_dpe(y,wv,[T,H,D],tcl.bf16)
    h:bf16[T,H,D]=rms(k,kn,D)
    out:bf16[T,H,D]=rotary(h,c,s)
    return out,v

@tcl.kernel
def qkv(x:f32[T,X],norm:bf16[X],wq:bf16[A,D,X],wk:bf16[H,D,X],wv:bf16[H,D,X],qn:bf16[D],kn:bf16[D],c:f32[T,J],s:f32[T,J])->(bf16[T,A,D],bf16[T,H,D],bf16[T,H,D]):
    y:bf16[T,X]=rms(x,norm,X)
    q:bf16[T,A,D]=einsum_dpe(y,wq,[T,A,D],tcl.bf16)
    k:bf16[T,H,D]=einsum_dpe(y,wk,[T,H,D],tcl.bf16)
    v:bf16[T,H,D]=einsum_dpe(y,wv,[T,H,D],tcl.bf16)
    q1:bf16[T,A,D]=rms(q,qn,D)
    k1:bf16[T,H,D]=rms(k,kn,D)
    qr:bf16[T,A,D]=rotary(q1,c,s)
    kr:bf16[T,H,D]=rotary(k1,c,s)
    return qr,kr,v

@tcl.tensor_operation
def bias_mask(x,m):
    return tcl.operation.addf(tcl.operation.mulf(x,0.08838834764831845),m)

@tcl.kernel
def attend(q:bf16[T,A,D],k:bf16[S,H,D],v:bf16[S,H,D],kc:bf16[L,H,D],vc:bf16[L,H,D],mask:f32[N],G:tcl.Axis)->bf16[T,A,D]:
    qry:bf16[T,H,G,D]=tcl.reshape(q)
    keys:bf16[N,H,D]=tcl.concat([kc,k],output_axis_at=(N,0))
    vals:bf16[N,H,D]=tcl.concat([vc,v],output_axis_at=(N,0))
    raw:f32[T,H,G,N]=einsum_dpe(qry,keys,[T,H,G,N],tcl.f32)
    scores:f32[T,H,G,N]=bias_mask(raw,mask)
    prob:bf16[T,H,G,N]=softmax(scores,[N],tcl.bf16)
    r:bf16[T,H,G,D]=einsum_dpe(prob,vals,[T,H,G,D],tcl.bf16)
    out:bf16[T,A,D]=tcl.reshape(r)
    return out

@tcl.tensor_operation
def gated(a,b):
    t=tcl.operation.mulf(tcl.operation.sigmoid(a),a)
    return tcl.commit.typecast(tcl.operation.mulf(t,b),tcl.bf16)

@tcl.kernel
def tail(x:f32[T,X],att:bf16[T,A,D],wo:bf16[X,A,D],scale:bf16[X],wg:bf16[F,X],wu:bf16[F,X],wd:bf16[X,F])->f32[T,X]:
    o:bf16[T,X]=einsum_dpe(att,wo,[T,X],tcl.bf16)
    res:bf16[T,X]=typecast(x,tcl.bf16)
    mid:f32[T,X]=binary_add(res,o,tcl.f32)
    y:bf16[T,X]=rms(mid,scale,X)
    g:bf16[T,F]=einsum_dpe(y,wg,[T,F],tcl.bf16)
    u:bf16[T,F]=einsum_dpe(y,wu,[T,F],tcl.bf16)
    z:bf16[T,F]=gated(g,u)
    d:bf16[T,X]=einsum_dpe(z,wd,[T,X],tcl.bf16)
    skip:bf16[T,X]=typecast(mid,tcl.bf16)
    out:f32[T,X]=binary_add(skip,d,tcl.f32)
    return out

@tcl.kernel
def final(x:f32[T,X],w:bf16[X],taps:bf16[One,I,X],a:bf16[I],norm:bf16[X])->(bf16[T,X],bf16[One,X]):
    y:bf16[T,X]=rms(x,w,X)
    m:f32[One,X]=mix(taps,a,I)
    h:bf16[One,X]=rms(m,norm,X)
    return y,h

@tcl.kernel
def logits(x:bf16[T,X],w:bf16[C,V,X])->bf16[T,C,V]:
    return head_shard(x,w)

@tcl.tensor_operation
def delta_state(state,u):
    return tcl.commit.typecast(tcl.operation.subf(state,u),tcl.f32)

@tcl.tensor_operation
def new_state(g,delta,u):
    p=tcl.operation.sigmoid(g)
    y=tcl.operation.addf(tcl.operation.mulf(p,delta),u)
    return tcl.commit.typecast(y,tcl.bf16)

@tcl.tensor_operation
def update_t(u):
    return tcl.commit.typecast(tcl.operation.tanh(u),tcl.f32)

@tcl.tensor_operation
def activate(v):
    return tcl.commit.typecast(tcl.operation.tanh(v),tcl.bf16)

@tcl.kernel
def markov(x:bf16[One,X],h:bf16[One,X],prev:i32[One],old:bf16[One,R],tab:bf16[Rows,R],wr:bf16[U,Z],br:bf16[U],base:bf16[One,C,V],fw:bf16[C,V,R],fb:bf16[C,V],Total:tcl.Axis,Real:tcl.Axis)->(bf16[One,R],i32[One]):
    v:bf16[One,R]=tcl.gather(tab,prev,Rows)
    inp:bf16[One,Z]=tcl.concat([old,v,x,h],output_axis_at=(Z,1))
    raw:f32[One,U]=einsum_dpe(inp,wr,[One,U],tcl.f32)
    a:f32[One,U]=binary_add(raw,br,tcl.f32)
    g:f32[One,R]=tcl.slice(a,U,0,output_axis=R)
    u:f32[One,R]=tcl.slice(a,U,R.size,output_axis=R)
    z:f32[One,R]=tcl.slice(a,U,R.size*2,output_axis=R)
    updated:f32[One,R]=update_t(u)
    diff:f32[One,R]=delta_state(old,updated)
    state:bf16[One,R]=new_state(g,diff,updated)
    l:bf16[One,R]=activate(z)
    b:f32[One,C,V]=einsum_dpe(l,fw,[One,C,V],tcl.f32)
    adj:f32[One,C,V]=binary_add(b,fb,tcl.f32)
    scores:bf16[One,C,V]=binary_add(adj,base,tcl.bf16)
    ids:i32[One]=select_token(scores,Total,Real)
    return state,ids

dims=dict(qkv=dict(T=8,X=2304,A=24,H=8,D=128,J=64),tail=dict(T=8,A=24,D=128,X=2304,F=9216),final=dict(T=8,X=2304,One=1,I=4),logits=dict(T=8,X=2304,C=2,V=100096),markov=dict(One=1,X=2304,R=256,U=768,Z=5120,Rows=201024,C=2,V=100096,Total=200192,Real=200058))

@tcl.kernel
def embed(tokens:i32[One],tab:bf16[Rows,X],mask:bf16[Seven,X],T:tcl.Axis)->f32[T,X]:
    v:bf16[One,X]=tcl.gather(tab,tokens,Rows)
    a:bf16[T,X]=tcl.concat([v,mask],output_axis_at=(T,0))
    return typecast(a,tcl.f32)

@tcl.kernel
def pack(a:bf16[T,X],b:bf16[T,X],c:bf16[T,X],d:bf16[T,X],Q:tcl.Axis,I:tcl.Axis)->bf16[T,I,X]:
    x:bf16[T,Q]=tcl.concat([a,b,c,d],output_axis_at=(Q,1))
    y:bf16[T,I,X]=tcl.reshape(x)
    return y

@tcl.kernel
def tokens(a:i32[One],b:i32[One],c:i32[One],d:i32[One],e:i32[One],f:i32[One],g:i32[One],N:tcl.Axis)->i32[N]:
    return tcl.concat([a,b,c,d,e,f,g],output_axis_at=(N,0))

@tcl.kernel
def persist(x:bf16[T,I,X],a:bf16[I],norm:bf16[X],wk:bf16[H,D,X],wv:bf16[H,D,X],kn:bf16[D],c:f32[T,J],s:f32[T,J],
      kc:tcl.MutTensor[tcl.bf16,[T,H,D]],vc:tcl.MutTensor[tcl.bf16,[T,H,D]])->bf16[T,H,D]:
    q,r=context(x,a,norm,wk,wv,kn,c,s)
    kc.copy_(q)
    vc.copy_(r)
    return q

@tcl.kernel
def writekv(k:bf16[T,H,D],v:bf16[T,H,D],kc:tcl.MutTensor[tcl.bf16,[T,H,D]],vc:tcl.MutTensor[tcl.bf16,[T,H,D]])->bf16[T,H,D]:
    kc.copy_(k)
    vc.copy_(v)
    return k

