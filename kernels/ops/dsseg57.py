from __future__ import annotations

from spark57 import *

@tcl.tensor_operation
def peak(x,axis):
    return tcl.operation.reduce(x,axes=[axis],op=tcl.Maxf)

@tcl.tensor_operation
def strength(x,maximum):
    return tcl.operation.exp(tcl.operation.subf(x,maximum))

@tcl.tensor_operation
def denom(x,axis):
    return tcl.operation.reduce(x,axes=[axis],op=tcl.Addf)

@tcl.tensor_operation
def maximum(x,y):
    return tcl.operation.maxf(x,y)

@tcl.tensor_operation
def mul(x,a):
    return tcl.operation.mulf(x,a)

@tcl.tensor_operation
def final_ratio(v,d):
    return tcl.commit.typecast(tcl.operation.divf(v,d),tcl.bf16)

@tcl.kernel
def segment(q:bf16[T,A,D],k:bf16[N,H,D],v:bf16[N,H,D],mask:f32[N],G:tcl.Axis)->(f32[T,H,G],f32[T,H,G],f32[T,H,G,D]):
    qry:bf16[T,H,G,D]=tcl.reshape(q)
    raw:f32[T,H,G,N]=einsum_dpe(qry,k,[T,H,G,N],tcl.f32)
    scores:f32[T,H,G,N]=bias_mask(raw,mask)
    pk:f32[T,H,G]=peak(scores,N)
    ex:f32[T,H,G,N]=strength(scores,pk)
    den:f32[T,H,G]=denom(ex,N)
    p:bf16[T,H,G,N]=typecast(ex,tcl.bf16)
    out:f32[T,H,G,D]=einsum_dpe(p,v,[T,H,G,D],tcl.f32)
    return pk,den,out

@tcl.kernel
def pair(a:f32[T,H,G],b:f32[T,H,G],c:f32[T,H,G,D],x:f32[T,H,G],y:f32[T,H,G],z:f32[T,H,G,D])->(f32[T,H,G],f32[T,H,G],f32[T,H,G,D]):
    pk:f32[T,H,G]=maximum(a,x)
    wa:f32[T,H,G]=strength(a,pk)
    wx:f32[T,H,G]=strength(x,pk)
    bl:f32[T,H,G]=mul(b,wa)
    br:f32[T,H,G]=mul(y,wx)
    nl:f32[T,H,G,D]=mul(c,wa)
    nr:f32[T,H,G,D]=mul(z,wx)
    den:f32[T,H,G]=binary_add(bl,br,tcl.f32)
    out:f32[T,H,G,D]=binary_add(nl,nr,tcl.f32)
    return pk,den,out

@tcl.kernel
def normalized(den:f32[T,H,G],v:f32[T,H,G,D],A:tcl.Axis)->bf16[T,A,D]:
    ans:bf16[T,H,G,D]=final_ratio(v,den)
    out:bf16[T,A,D]=tcl.reshape(ans)
    return out

