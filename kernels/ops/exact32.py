from __future__ import annotations

from phaseg import tcl,typecast,recover

from lastg import terminal

from aged_page_decode import old_tile

@tcl.kernel
def directzeroa1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m:f32[H,G]=typecast(sink,tcl.f32)
    z:f32[H,G]=tcl.full(1.)
    c:f32[H,G,D]=tcl.full(0.)
    Early=tcl.Axis(16)
    Late=tcl.Axis(16)
    x:i32[Early]=tcl.slice(ids,Pages,0,output_axis=Early)
    y:i32[Late]=tcl.slice(ids,Pages,16,output_axis=Late)
    m1,z1,c1=old_tile(q,x,slab_k,slab_v,m,z,c,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,y,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directzeroa1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m:f32[H,G]=typecast(sink,tcl.f32)
    z:f32[H,G]=tcl.full(1.)
    c:f32[H,G,D]=tcl.full(0.)
    Early=tcl.Axis(16)
    Late=tcl.Axis(32)
    x:i32[Early]=tcl.slice(ids,Pages,0,output_axis=Early)
    y:i32[Late]=tcl.slice(ids,Pages,16,output_axis=Late)
    m1,z1,c1=old_tile(q,x,slab_k,slab_v,m,z,c,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,y,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directzeroa2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m:f32[H,G]=typecast(sink,tcl.f32)
    z:f32[H,G]=tcl.full(1.)
    c:f32[H,G,D]=tcl.full(0.)
    Early=tcl.Axis(32)
    Late=tcl.Axis(16)
    x:i32[Early]=tcl.slice(ids,Pages,0,output_axis=Early)
    y:i32[Late]=tcl.slice(ids,Pages,32,output_axis=Late)
    m1,z1,c1=old_tile(q,x,slab_k,slab_v,m,z,c,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,y,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directzeroa2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m:f32[H,G]=typecast(sink,tcl.f32)
    z:f32[H,G]=tcl.full(1.)
    c:f32[H,G,D]=tcl.full(0.)
    Early=tcl.Axis(32)
    Late=tcl.Axis(32)
    x:i32[Early]=tcl.slice(ids,Pages,0,output_axis=Early)
    y:i32[Late]=tcl.slice(ids,Pages,32,output_axis=Late)
    m1,z1,c1=old_tile(q,x,slab_k,slab_v,m,z,c,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,y,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directzeroa3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m:f32[H,G]=typecast(sink,tcl.f32)
    z:f32[H,G]=tcl.full(1.)
    c:f32[H,G,D]=tcl.full(0.)
    Early=tcl.Axis(48)
    Late=tcl.Axis(32)
    x:i32[Early]=tcl.slice(ids,Pages,0,output_axis=Early)
    y:i32[Late]=tcl.slice(ids,Pages,48,output_axis=Late)
    m1,z1,c1=old_tile(q,x,slab_k,slab_v,m,z,c,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,y,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directexacta1b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m,z,c=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    Early=tcl.Axis(16)
    Late=tcl.Axis(16)
    x:i32[Early]=tcl.slice(ids,Pages,0,output_axis=Early)
    y:i32[Late]=tcl.slice(ids,Pages,16,output_axis=Late)
    m1,z1,c1=old_tile(q,x,slab_k,slab_v,m,z,c,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,y,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directexacta1b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m,z,c=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    Early=tcl.Axis(16)
    Late=tcl.Axis(32)
    x:i32[Early]=tcl.slice(ids,Pages,0,output_axis=Early)
    y:i32[Late]=tcl.slice(ids,Pages,16,output_axis=Late)
    m1,z1,c1=old_tile(q,x,slab_k,slab_v,m,z,c,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,y,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directexacta2b1(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m,z,c=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    Early=tcl.Axis(32)
    Late=tcl.Axis(16)
    x:i32[Early]=tcl.slice(ids,Pages,0,output_axis=Early)
    y:i32[Late]=tcl.slice(ids,Pages,32,output_axis=Late)
    m1,z1,c1=old_tile(q,x,slab_k,slab_v,m,z,c,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,y,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directexacta2b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m,z,c=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    Early=tcl.Axis(32)
    Late=tcl.Axis(32)
    x:i32[Early]=tcl.slice(ids,Pages,0,output_axis=Early)
    y:i32[Late]=tcl.slice(ids,Pages,32,output_axis=Late)
    m1,z1,c1=old_tile(q,x,slab_k,slab_v,m,z,c,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,y,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

@tcl.kernel
def directexacta3b2(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    m,z,c=recover(q,sink,pos,tab,slab_k,slab_v,tcl.f8_e4,4096,16384,4)
    Early=tcl.Axis(48)
    Late=tcl.Axis(32)
    x:i32[Early]=tcl.slice(ids,Pages,0,output_axis=Early)
    y:i32[Late]=tcl.slice(ids,Pages,48,output_axis=Late)
    m1,z1,c1=old_tile(q,x,slab_k,slab_v,m,z,c,tcl.f8_e4,True)
    return terminal(q,r,bank,rows,y,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4)

