from __future__ import annotations

from spark57 import *

from headops import fp

@tcl.kernel
def conditional(x:bf16[One,X],h:bf16[One,X],prev:i32[One],old:bf16[One,R],tab:bf16[Rows,R],wr:bf16[U,Z],br:bf16[U],base:bf16[One,C,V],fw:f8_e4[C,V,R],sc:bf16[C,V],fb:bf16[C,V],Total:tcl.Axis,Real:tcl.Axis)->(bf16[One,R],i32[One]):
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
    b:bf16[One,C,V]=fp(l,fw,sc)
    adj:f32[One,C,V]=binary_add(b,fb,tcl.f32)
    scores:bf16[One,C,V]=binary_add(adj,base,tcl.bf16)
    ids:i32[One]=select_token(scores,Total,Real)
    return state,ids

