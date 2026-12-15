from __future__ import annotations

from phaseg import tcl,recover_tile,typecast,recover

from lastg import joined,terminal

from full23 import first_tile

@tcl.tensor_operation
def lowerdirectv56n128a0b1(m):
    return tcl.operation.addf(m,-0.4054651081081644)

@tcl.tensor_operation
def raisedirectv56n128a0b1(m):
    return tcl.operation.addf(m,0.4054651081081644)

@tcl.kernel
def directv56n128a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(32)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n128a0b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,32,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n128a0b1(m2)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4)

@tcl.tensor_operation
def lowerdirectv56n128a0b2(m):
    return tcl.operation.addf(m,-0.4054651081081644)

@tcl.tensor_operation
def raisedirectv56n128a0b2(m):
    return tcl.operation.addf(m,0.4054651081081644)

@tcl.kernel
def directv56n128a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(32)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n128a0b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,32,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n128a0b2(m2)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4)

@tcl.tensor_operation
def lowerdirectv56n128a1b1(m):
    return tcl.operation.addf(m,-0.4054651081081644)

@tcl.tensor_operation
def raisedirectv56n128a1b1(m):
    return tcl.operation.addf(m,0.4054651081081644)

@tcl.kernel
def directv56n128a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(32)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n128a1b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,32,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n128a1b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n128a1b2(m):
    return tcl.operation.addf(m,-0.4054651081081644)

@tcl.tensor_operation
def raisedirectv56n128a1b2(m):
    return tcl.operation.addf(m,0.4054651081081644)

@tcl.kernel
def directv56n128a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(32)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n128a1b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,32,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n128a1b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n128a2b1(m):
    return tcl.operation.addf(m,-0.4054651081081644)

@tcl.tensor_operation
def raisedirectv56n128a2b1(m):
    return tcl.operation.addf(m,0.4054651081081644)

@tcl.kernel
def directv56n128a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(32)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n128a2b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,32,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n128a2b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n128a2b2(m):
    return tcl.operation.addf(m,-0.4054651081081644)

@tcl.tensor_operation
def raisedirectv56n128a2b2(m):
    return tcl.operation.addf(m,0.4054651081081644)

@tcl.kernel
def directv56n128a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(32)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n128a2b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,32,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n128a2b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n128a3b1(m):
    return tcl.operation.addf(m,-0.4054651081081644)

@tcl.tensor_operation
def raisedirectv56n128a3b1(m):
    return tcl.operation.addf(m,0.4054651081081644)

@tcl.kernel
def directv56n128a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(32)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n128a3b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,32,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n128a3b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n128a3b2(m):
    return tcl.operation.addf(m,-0.4054651081081644)

@tcl.tensor_operation
def raisedirectv56n128a3b2(m):
    return tcl.operation.addf(m,0.4054651081081644)

@tcl.kernel
def directv56n128a3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(32)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n128a3b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,32,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n128a3b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n192a0b1(m):
    return tcl.operation.addf(m,-0.6931471805599453)

@tcl.tensor_operation
def raisedirectv56n192a0b1(m):
    return tcl.operation.addf(m,0.6931471805599453)

@tcl.kernel
def directv56n192a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n192a0b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n192a0b1(m2)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4)

@tcl.tensor_operation
def lowerdirectv56n192a0b2(m):
    return tcl.operation.addf(m,-0.6931471805599453)

@tcl.tensor_operation
def raisedirectv56n192a0b2(m):
    return tcl.operation.addf(m,0.6931471805599453)

@tcl.kernel
def directv56n192a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n192a0b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n192a0b2(m2)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4)

@tcl.tensor_operation
def lowerdirectv56n192a1b1(m):
    return tcl.operation.addf(m,-0.6931471805599453)

@tcl.tensor_operation
def raisedirectv56n192a1b1(m):
    return tcl.operation.addf(m,0.6931471805599453)

@tcl.kernel
def directv56n192a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n192a1b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n192a1b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n192a1b2(m):
    return tcl.operation.addf(m,-0.6931471805599453)

@tcl.tensor_operation
def raisedirectv56n192a1b2(m):
    return tcl.operation.addf(m,0.6931471805599453)

@tcl.kernel
def directv56n192a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n192a1b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n192a1b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n192a2b1(m):
    return tcl.operation.addf(m,-0.6931471805599453)

@tcl.tensor_operation
def raisedirectv56n192a2b1(m):
    return tcl.operation.addf(m,0.6931471805599453)

@tcl.kernel
def directv56n192a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n192a2b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n192a2b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n192a2b2(m):
    return tcl.operation.addf(m,-0.6931471805599453)

@tcl.tensor_operation
def raisedirectv56n192a2b2(m):
    return tcl.operation.addf(m,0.6931471805599453)

@tcl.kernel
def directv56n192a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n192a2b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n192a2b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n192a3b1(m):
    return tcl.operation.addf(m,-0.6931471805599453)

@tcl.tensor_operation
def raisedirectv56n192a3b1(m):
    return tcl.operation.addf(m,0.6931471805599453)

@tcl.kernel
def directv56n192a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n192a3b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n192a3b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n192a3b2(m):
    return tcl.operation.addf(m,-0.6931471805599453)

@tcl.tensor_operation
def raisedirectv56n192a3b2(m):
    return tcl.operation.addf(m,0.6931471805599453)

@tcl.kernel
def directv56n192a3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n192a3b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n192a3b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n256a0b1(m):
    return tcl.operation.addf(m,-1.0986122886681098)

@tcl.tensor_operation
def raisedirectv56n256a0b1(m):
    return tcl.operation.addf(m,1.0986122886681098)

@tcl.kernel
def directv56n256a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n256a0b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n256a0b1(m2)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4)

@tcl.tensor_operation
def lowerdirectv56n256a0b2(m):
    return tcl.operation.addf(m,-1.0986122886681098)

@tcl.tensor_operation
def raisedirectv56n256a0b2(m):
    return tcl.operation.addf(m,1.0986122886681098)

@tcl.kernel
def directv56n256a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n256a0b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n256a0b2(m2)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4)

@tcl.tensor_operation
def lowerdirectv56n256a1b1(m):
    return tcl.operation.addf(m,-1.0986122886681098)

@tcl.tensor_operation
def raisedirectv56n256a1b1(m):
    return tcl.operation.addf(m,1.0986122886681098)

@tcl.kernel
def directv56n256a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n256a1b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n256a1b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n256a1b2(m):
    return tcl.operation.addf(m,-1.0986122886681098)

@tcl.tensor_operation
def raisedirectv56n256a1b2(m):
    return tcl.operation.addf(m,1.0986122886681098)

@tcl.kernel
def directv56n256a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n256a1b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n256a1b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n256a2b1(m):
    return tcl.operation.addf(m,-1.0986122886681098)

@tcl.tensor_operation
def raisedirectv56n256a2b1(m):
    return tcl.operation.addf(m,1.0986122886681098)

@tcl.kernel
def directv56n256a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n256a2b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n256a2b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n256a2b2(m):
    return tcl.operation.addf(m,-1.0986122886681098)

@tcl.tensor_operation
def raisedirectv56n256a2b2(m):
    return tcl.operation.addf(m,1.0986122886681098)

@tcl.kernel
def directv56n256a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n256a2b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n256a2b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n256a3b1(m):
    return tcl.operation.addf(m,-1.0986122886681098)

@tcl.tensor_operation
def raisedirectv56n256a3b1(m):
    return tcl.operation.addf(m,1.0986122886681098)

@tcl.kernel
def directv56n256a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n256a3b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n256a3b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n256a3b2(m):
    return tcl.operation.addf(m,-1.0986122886681098)

@tcl.tensor_operation
def raisedirectv56n256a3b2(m):
    return tcl.operation.addf(m,1.0986122886681098)

@tcl.kernel
def directv56n256a3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n256a3b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n256a3b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n320a0b1(m):
    return tcl.operation.addf(m,-1.3862943611198906)

@tcl.tensor_operation
def raisedirectv56n320a0b1(m):
    return tcl.operation.addf(m,1.3862943611198906)

@tcl.kernel
def directv56n320a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n320a0b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n320a0b1(m2)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4)

@tcl.tensor_operation
def lowerdirectv56n320a0b2(m):
    return tcl.operation.addf(m,-1.3862943611198906)

@tcl.tensor_operation
def raisedirectv56n320a0b2(m):
    return tcl.operation.addf(m,1.3862943611198906)

@tcl.kernel
def directv56n320a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n320a0b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n320a0b2(m2)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4)

@tcl.tensor_operation
def lowerdirectv56n320a1b1(m):
    return tcl.operation.addf(m,-1.3862943611198906)

@tcl.tensor_operation
def raisedirectv56n320a1b1(m):
    return tcl.operation.addf(m,1.3862943611198906)

@tcl.kernel
def directv56n320a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n320a1b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n320a1b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n320a1b2(m):
    return tcl.operation.addf(m,-1.3862943611198906)

@tcl.tensor_operation
def raisedirectv56n320a1b2(m):
    return tcl.operation.addf(m,1.3862943611198906)

@tcl.kernel
def directv56n320a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n320a1b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n320a1b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n320a2b1(m):
    return tcl.operation.addf(m,-1.3862943611198906)

@tcl.tensor_operation
def raisedirectv56n320a2b1(m):
    return tcl.operation.addf(m,1.3862943611198906)

@tcl.kernel
def directv56n320a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n320a2b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n320a2b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n320a2b2(m):
    return tcl.operation.addf(m,-1.3862943611198906)

@tcl.tensor_operation
def raisedirectv56n320a2b2(m):
    return tcl.operation.addf(m,1.3862943611198906)

@tcl.kernel
def directv56n320a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n320a2b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n320a2b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n320a3b1(m):
    return tcl.operation.addf(m,-1.3862943611198906)

@tcl.tensor_operation
def raisedirectv56n320a3b1(m):
    return tcl.operation.addf(m,1.3862943611198906)

@tcl.kernel
def directv56n320a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n320a3b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n320a3b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n320a3b2(m):
    return tcl.operation.addf(m,-1.3862943611198906)

@tcl.tensor_operation
def raisedirectv56n320a3b2(m):
    return tcl.operation.addf(m,1.3862943611198906)

@tcl.kernel
def directv56n320a3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n320a3b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n320a3b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n384a0b1(m):
    return tcl.operation.addf(m,-1.6094379124341003)

@tcl.tensor_operation
def raisedirectv56n384a0b1(m):
    return tcl.operation.addf(m,1.6094379124341003)

@tcl.kernel
def directv56n384a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n384a0b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n384a0b1(m2)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4)

@tcl.tensor_operation
def lowerdirectv56n384a0b2(m):
    return tcl.operation.addf(m,-1.6094379124341003)

@tcl.tensor_operation
def raisedirectv56n384a0b2(m):
    return tcl.operation.addf(m,1.6094379124341003)

@tcl.kernel
def directv56n384a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n384a0b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n384a0b2(m2)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4)

@tcl.tensor_operation
def lowerdirectv56n384a1b1(m):
    return tcl.operation.addf(m,-1.6094379124341003)

@tcl.tensor_operation
def raisedirectv56n384a1b1(m):
    return tcl.operation.addf(m,1.6094379124341003)

@tcl.kernel
def directv56n384a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n384a1b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n384a1b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n384a1b2(m):
    return tcl.operation.addf(m,-1.6094379124341003)

@tcl.tensor_operation
def raisedirectv56n384a1b2(m):
    return tcl.operation.addf(m,1.6094379124341003)

@tcl.kernel
def directv56n384a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n384a1b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n384a1b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n384a2b1(m):
    return tcl.operation.addf(m,-1.6094379124341003)

@tcl.tensor_operation
def raisedirectv56n384a2b1(m):
    return tcl.operation.addf(m,1.6094379124341003)

@tcl.kernel
def directv56n384a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n384a2b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n384a2b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n384a2b2(m):
    return tcl.operation.addf(m,-1.6094379124341003)

@tcl.tensor_operation
def raisedirectv56n384a2b2(m):
    return tcl.operation.addf(m,1.6094379124341003)

@tcl.kernel
def directv56n384a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n384a2b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n384a2b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n384a3b1(m):
    return tcl.operation.addf(m,-1.6094379124341003)

@tcl.tensor_operation
def raisedirectv56n384a3b1(m):
    return tcl.operation.addf(m,1.6094379124341003)

@tcl.kernel
def directv56n384a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n384a3b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n384a3b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n384a3b2(m):
    return tcl.operation.addf(m,-1.6094379124341003)

@tcl.tensor_operation
def raisedirectv56n384a3b2(m):
    return tcl.operation.addf(m,1.6094379124341003)

@tcl.kernel
def directv56n384a3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n384a3b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n384a3b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n448a0b1(m):
    return tcl.operation.addf(m,-1.791759469228055)

@tcl.tensor_operation
def raisedirectv56n448a0b1(m):
    return tcl.operation.addf(m,1.791759469228055)

@tcl.kernel
def directv56n448a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n448a0b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n448a0b1(m2)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4)

@tcl.tensor_operation
def lowerdirectv56n448a0b2(m):
    return tcl.operation.addf(m,-1.791759469228055)

@tcl.tensor_operation
def raisedirectv56n448a0b2(m):
    return tcl.operation.addf(m,1.791759469228055)

@tcl.kernel
def directv56n448a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n448a0b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n448a0b2(m2)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4)

@tcl.tensor_operation
def lowerdirectv56n448a1b1(m):
    return tcl.operation.addf(m,-1.791759469228055)

@tcl.tensor_operation
def raisedirectv56n448a1b1(m):
    return tcl.operation.addf(m,1.791759469228055)

@tcl.kernel
def directv56n448a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n448a1b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n448a1b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n448a1b2(m):
    return tcl.operation.addf(m,-1.791759469228055)

@tcl.tensor_operation
def raisedirectv56n448a1b2(m):
    return tcl.operation.addf(m,1.791759469228055)

@tcl.kernel
def directv56n448a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n448a1b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n448a1b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n448a2b1(m):
    return tcl.operation.addf(m,-1.791759469228055)

@tcl.tensor_operation
def raisedirectv56n448a2b1(m):
    return tcl.operation.addf(m,1.791759469228055)

@tcl.kernel
def directv56n448a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n448a2b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n448a2b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

@tcl.tensor_operation
def lowerdirectv56n448a2b2(m):
    return tcl.operation.addf(m,-1.791759469228055)

@tcl.tensor_operation
def raisedirectv56n448a2b2(m):
    return tcl.operation.addf(m,1.791759469228055)

@tcl.kernel
def directv56n448a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[H,G]=lowerdirectv56n448a2b2(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[H,G]=raisedirectv56n448a2b2(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)

