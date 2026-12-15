from __future__ import annotations

from phaseg import tcl,recover_tile,typecast

from lastg import joined

from phaseg import _quant,small,merge,_aged_scores,einsum_dpe_typed

from paged_attention import reduce_max,elementwise_max,elementwise_exp_diff,reduce_sum

from furiosa.kernels.common.math import binary_add

from kv4x31 import pageold,pagekey,pageval,pageboth

@tcl.kernel
def kvlold(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub],Half:tcl.Axis)->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=pageold(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,Half,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=pageold(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,Half,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=pageold(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,Half,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=pageold(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,Half,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def kvlkey(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub],kcode:u8[Pool,Page,H,Half],kg:bf16[Pool,Page,H],Half:tcl.Axis)->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=pagekey(q,p0,kcode,kg,slab_v,m0,z0,c0,tcl.f8_e4,Half,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=pagekey(q,p1,kcode,kg,slab_v,m1,z1,c1,tcl.f8_e4,Half,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=pagekey(q,p2,kcode,kg,slab_v,m2,z2,c2,tcl.f8_e4,Half,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=pagekey(q,p3,kcode,kg,slab_v,m3,z3,c3,tcl.f8_e4,Half,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def kvlval(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub],vcode:u8[Pool,Page,H,Half],vg:bf16[Pool,Page,H],Half:tcl.Axis)->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=pageval(q,p0,slab_k,vcode,vg,m0,z0,c0,tcl.f8_e4,Half,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=pageval(q,p1,slab_k,vcode,vg,m1,z1,c1,tcl.f8_e4,Half,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=pageval(q,p2,slab_k,vcode,vg,m2,z2,c2,tcl.f8_e4,Half,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=pageval(q,p3,slab_k,vcode,vg,m3,z3,c3,tcl.f8_e4,Half,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def kvlboth(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub],kcode:u8[Pool,Page,H,Half],kg:bf16[Pool,Page,H],vcode:u8[Pool,Page,H,Half],vg:bf16[Pool,Page,H],Half:tcl.Axis)->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=pageboth(q,p0,kcode,kg,vcode,vg,m0,z0,c0,tcl.f8_e4,Half,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=pageboth(q,p1,kcode,kg,vcode,vg,m1,z1,c1,tcl.f8_e4,Half,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=pageboth(q,p2,kcode,kg,vcode,vg,m2,z2,c2,tcl.f8_e4,Half,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=pageboth(q,p3,kcode,kg,vcode,vg,m3,z3,c3,tcl.f8_e4,Half,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

