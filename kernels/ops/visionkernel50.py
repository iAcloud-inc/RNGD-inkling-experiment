from __future__ import annotations

import furiosa.tcl as tcl

from fastm import einsum_dpe_typed

from furiosa.kernels.common.contract import einsum_dpe_gelu,einsum_dpe_bias_gelu

from furiosa.kernels.common.softmax import softmax

@tcl.tensor_operation
def score50(q,k,mask,axes):
    a=tcl.operation.contract(q,k,to=axes)
    b=tcl.operation.mulf(a,0.125)
    c=tcl.operation.addf(b,mask)
    return tcl.commit.permute(tcl.commit.typecast(c,tcl.f32),axes)

@tcl.kernel
def att50(q:bf16[T,H,D],k:bf16[S,H,D],v:bf16[S,H,D],mask:f32[S])->bf16[T,H,D]:
    score:f32[T,H,S]=score50(q,k,mask,[T,H,S])
    p:bf16[T,H,S]=softmax(score,[S],output_type=tcl.bf16)
    o:bf16[T,H,D]=einsum_dpe_typed(p,v,[T,H,D],tcl.bf16)
    return o

@tcl.kernel
def proj50(x:bf16[N,X],wi:bf16[M,X],wo:bf16[Y,M])->bf16[N,Y]:
    z:bf16[N,M]=einsum_dpe_gelu(x,wi,[N,M],output_type=tcl.bf16)
    y:bf16[N,Y]=einsum_dpe_typed(z,wo,[N,Y],tcl.bf16)
    return y

@tcl.tensor_operation
def norm50(x,w,b,axis):
    total=tcl.operation.reduce(x,axes=[axis],op=tcl.Addf)
    c=tcl.operation.subf(x,tcl.operation.mulf(total,0.0009765625))
    sq=tcl.operation.reduce(tcl.operation.mulf(c,c),axes=[axis],op=tcl.Addf)
    den=tcl.operation.sqrt(tcl.operation.addf(tcl.operation.mulf(sq,0.0009765625),0.00001))
    y=tcl.operation.addf(tcl.operation.mulf(tcl.operation.divf(c,den),w),b)
    return tcl.commit.typecast(y,tcl.bf16)

@tcl.tensor_operation
def fc50(x,w,b,axes):
    u=tcl.operation.contract(x,w,to=axes)
    y=tcl.operation.addf(u,b)
    return tcl.commit.permute(tcl.commit.typecast(y,tcl.bf16),axes)

@tcl.tensor_operation
def resid50(x,ls,r):
    u=tcl.operation.mulf(x,ls)
    y=tcl.operation.addf(u,r)
    return tcl.commit.typecast(y,tcl.bf16)

@tcl.tensor_operation
def vproduct50(a,c):
    return tcl.commit.typecast(tcl.operation.mulf(a,c),tcl.f32)

@tcl.tensor_operation
def phase50(a,c,other):
    first=tcl.operation.mulf(a,c)
    y=tcl.operation.addf(first,other)
    return tcl.commit.typecast(y,tcl.bf16)

@tcl.kernel
def rope50(x:bf16[T,H,D],c:f32[T,J],s:f32[T,J],ms:f32[T,J])->bf16[T,H,D]:
    Two=tcl.Axis(2)
    One=tcl.Axis(1)
    m:bf16[T,H,J,Two]=tcl.reshape(x)
    u:bf16[T,H,J,One]=tcl.slice(m,Two,0,output_axis=One)
    v:bf16[T,H,J,One]=tcl.slice(m,Two,1,output_axis=One)
    a:bf16[T,H,J]=tcl.reshape(u)
    b:bf16[T,H,J]=tcl.reshape(v)
    ia:f32[T,H,J]=vproduct50(a,s)
    ib:f32[T,H,J]=vproduct50(b,ms)
    l:bf16[T,H,J]=phase50(a,c,ib)
    r:bf16[T,H,J]=phase50(b,c,ia)
    z:bf16[T,H,J,Two]=tcl.concat([l,r],output_axis_at=(Two,3))
    out:bf16[T,H,D]=tcl.reshape(z)
    return out

@tcl.kernel
def block50(x:bf16[T,X],cos:f32[T,J],sin:f32[T,J],msin:f32[T,J],mask:f32[S],
        n1:bf16[X],b1:bf16[X],qw:bf16[H,D,X],qb:bf16[H,D],kw:bf16[H,D,X],kb:bf16[H,D],vw:bf16[H,D,X],vb:bf16[H,D],
        ow:bf16[X,H,D],ob:bf16[X],g1:bf16[X],n2:bf16[X],b2:bf16[X],wi:bf16[M,X],bi:bf16[M],wo:bf16[X,M],bo:bf16[X],g2:bf16[X])->bf16[T,X]:
    z:bf16[T,X]=norm50(x,n1,b1,X)
    qq:bf16[T,H,D]=fc50(z,qw,qb,[T,H,D])
    kk:bf16[T,H,D]=fc50(z,kw,kb,[T,H,D])
    vv:bf16[T,H,D]=fc50(z,vw,vb,[T,H,D])
    q:bf16[T,H,D]=rope50(qq,cos,sin,msin)
    kp:bf16[T,H,D]=rope50(kk,cos,sin,msin)
    k:bf16[S,H,D]=tcl.reshape(kp)
    v:bf16[S,H,D]=tcl.reshape(vv)
    a:bf16[T,H,D]=att50(q,k,v,mask)
    o:bf16[T,X]=fc50(a,ow,ob,[T,X])
    r:bf16[T,X]=resid50(o,g1,x)
    norm:bf16[T,X]=norm50(r,n2,b2,X)
    ff:bf16[T,M]=einsum_dpe_bias_gelu(norm,wi,bi,[T,M],output_type=tcl.bf16)
    y:bf16[T,X]=fc50(ff,wo,bo,[T,X])
    out:bf16[T,X]=resid50(y,g2,r)
    return out

from inkling_kernels.inkling_input import _row_inverse_rms

from furiosa.kernels.common.math import binary_add

@tcl.kernel
def patch50(p:bf16[T,I],w:bf16[X,I],pos:bf16[T,X],gain:bf16[X],bias:bf16[X])->bf16[T,X]:
    row:bf16[T,X]=einsum_dpe_typed(p,w,[T,X],tcl.bf16)
    x:bf16[T,X]=binary_add(row,pos,output_type=tcl.bf16)
    out:bf16[T,X]=norm50(x,gain,bias,X)
    return out

@tcl.kernel
def join50(h:bf16[T,W],idx:i32[R],wi:bf16[M,X],wo:bf16[Y,M],N:tcl.Axis)->bf16[N,Y]:
    g:bf16[R,W]=tcl.gather(h,idx,T)
    x:bf16[N,X]=tcl.reshape(g)
    y:bf16[N,Y]=proj50(x,wi,wo)
    return y

@tcl.kernel
def put50(x:bf16[N,Y],rows:i32[N],page:i32[One],table:tcl.MutTensor[tcl.bf16,[V,Y]],scales:tcl.MutTensor[tcl.f32,[P,N]])->f32[N]:
    inverse:f32[N]=_row_inverse_rms(x)
    iv:f32[One,N]=tcl.reshape(inverse)
    a:bf16[V,Y]=tcl.scatter(x,rows,V,init=table)
    b:f32[P,N]=tcl.scatter(iv,page,P,init=scales)
    table.copy_(a)
    scales.copy_(b)
    return inverse

@tcl.kernel
def mask50(q:bf16[T,H,D],k:bf16[S,H,D],v:bf16[S,H,D],mask:f32[T,S])->bf16[T,H,D]:
    score:f32[T,H,S]=score50(q,k,mask,[T,H,S])
    p:bf16[T,H,S]=softmax(score,[S],output_type=tcl.bf16)
    o:bf16[T,H,D]=einsum_dpe_typed(p,v,[T,H,D],tcl.bf16)
    return o

