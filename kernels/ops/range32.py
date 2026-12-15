from __future__ import annotations

from phaseg import tcl,recover_tile,typecast,recover

from lastg import joined,terminal

from full23 import first_tile

@tcl.kernel
def directdyna0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m0,z0,c0=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4)

@tcl.kernel
def directdyna0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m0,z0,c0=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4)

@tcl.kernel
def directdyna1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m0,z0,c0=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)

@tcl.kernel
def directdyna1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m0,z0,c0=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)

@tcl.kernel
def directdyna2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m0,z0,c0=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)

@tcl.kernel
def directdyna2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m0,z0,c0=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)

@tcl.kernel
def directdyna3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m0,z0,c0=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)

@tcl.kernel
def directdyna3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m0,z0,c0=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)

@tcl.kernel
def directp0a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4)

@tcl.kernel
def directp0a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4)

@tcl.kernel
def directp0a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)

@tcl.kernel
def directp0a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)

@tcl.kernel
def directp0a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)

@tcl.kernel
def directp0a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)

@tcl.kernel
def directp0a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)

@tcl.kernel
def directp0a3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)

@tcl.kernel
def directp4a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directp4a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directp4a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

@tcl.kernel
def directp4a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

@tcl.kernel
def directp4a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

@tcl.kernel
def directp4a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

@tcl.kernel
def directp4a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

@tcl.kernel
def directp4a3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

@tcl.kernel
def directp8a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directp8a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directp8a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

@tcl.kernel
def directp8a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

@tcl.kernel
def directp8a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

@tcl.kernel
def directp8a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

@tcl.kernel
def directp8a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

@tcl.kernel
def directp8a3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

@tcl.kernel
def directp12a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4)

@tcl.kernel
def directp12a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4)

@tcl.kernel
def directp12a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directp12a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directp12a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directp12a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directp12a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directp12a3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directp16a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4)

@tcl.kernel
def directp16a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4)

@tcl.kernel
def directp16a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directp16a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directp16a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directp16a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directp16a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directp16a3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directp20a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(64)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4)

@tcl.kernel
def directp20a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(64)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4)

@tcl.kernel
def directp20a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(64)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directp20a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(64)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directp20a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(64)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directp20a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(64)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directp20a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(64)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directp20a3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(64)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directp24a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4)

@tcl.kernel
def directp24a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4)

@tcl.kernel
def directp24a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directp24a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directp24a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directp24a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directp24a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directp24a3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directp28a0b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4)

@tcl.kernel
def directp28a0b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4)

@tcl.kernel
def directp28a1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def directp28a1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def directp28a2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def directp28a2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def directp28a3b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

