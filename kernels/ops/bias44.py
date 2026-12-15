from __future__ import annotations

from phaseg import tcl,recover_tile,typecast,recover

from lastg import joined,terminal

from full23 import first_tile

@tcl.tensor_operation
def lowerbc0n128a3b1(m):
    return tcl.operation.addf(m,-1.252762968495368)

@tcl.tensor_operation
def raisebc0n128a3b1(m):
    return tcl.operation.addf(m,1.252762968495368)

@tcl.kernel
def bc0n128a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    ms:f32[H,G]=lowerbc0n128a3b1(m0)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,ms,z0,c0,tcl.f8_e4,True)
    active:f32[H,G]=raisebc0n128a3b1(m1)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z1,c1,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerbc0n256a3b1(m):
    return tcl.operation.addf(m,-0.5596157879354227)

@tcl.tensor_operation
def raisebc0n256a3b1(m):
    return tcl.operation.addf(m,0.5596157879354227)

@tcl.kernel
def bc0n256a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    ms:f32[H,G]=lowerbc0n256a3b1(m0)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,ms,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisebc0n256a3b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerbc64n128a3b1(m):
    return tcl.operation.addf(m,-1.791759469228055)

@tcl.tensor_operation
def raisebc64n128a3b1(m):
    return tcl.operation.addf(m,1.791759469228055)

@tcl.kernel
def bc64n128a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerbc64n128a3b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisebc64n128a3b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerbc64n192a3b1(m):
    return tcl.operation.addf(m,-1.0986122886681098)

@tcl.tensor_operation
def raisebc64n192a3b1(m):
    return tcl.operation.addf(m,1.0986122886681098)

@tcl.kernel
def bc64n192a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerbc64n192a3b1(m1)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisebc64n192a3b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerbc128n256a3b1(m):
    return tcl.operation.addf(m,-0.9162907318741551)

@tcl.tensor_operation
def raisebc128n256a3b1(m):
    return tcl.operation.addf(m,0.9162907318741551)

@tcl.kernel
def bc128n256a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerbc128n256a3b1(m1)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisebc128n256a3b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerbc128n320a3b1(m):
    return tcl.operation.addf(m,-0.5108256237659907)

@tcl.tensor_operation
def raisebc128n320a3b1(m):
    return tcl.operation.addf(m,0.5108256237659907)

@tcl.kernel
def bc128n320a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerbc128n320a3b1(m1)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(64)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    active:f32[H,G]=raisebc128n320a3b1(m3)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z3,c3,tcl.f8_e4,True)

