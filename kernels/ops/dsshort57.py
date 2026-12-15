from __future__ import annotations

import furiosa.tcl as tcl

from spark57 import update_t,new_state,activate,delta_state

from safemany import offset

from headops import fp,_valid,_reduce_max_f,_subf,_reduce_min_i,_select_index_where_max,typecast,head_shard

from furiosa.kernels.common.math import binary_add

from furiosa.kernels.common.contract import einsum_dpe

from fastm import table_lookup

@tcl.kernel
def skim(x:bf16[T,X],pick:i16[P],w:f8_e4[C,V,P],s:bf16[C,V])->bf16[T,C,V]:
    One=tcl.Axis(1)
    features=[]
    for i in range(int(T.size)):
        vec:bf16[X]=tcl.slice(x,T,i)
        cut:bf16[P]=table_lookup(pick,vec)
        feature:bf16[One,P]=tcl.reshape(cut)
        features.append(feature)
    inputs:bf16[T,P]=tcl.concat(features,output_axis_at=(T,0))
    return fp(inputs,w,s)

@tcl.kernel
def reroute(x:bf16[One,X],h:bf16[One,X],prev:i32[One],old:bf16[One,R],tab:bf16[Rows,R],wr:bf16[U,Z],br:bf16[U],
        base:bf16[One,C,V],wh:bf16[X,R],bh:bf16[X],orig:bf16[Total,X],A:tcl.Axis,B:tcl.Axis,Real:tcl.Axis)->(bf16[One,R],i32[One]):

    Whole=tcl.Axis(A.size*B.size)
    Padding=tcl.Axis(Whole.size-Total.size)
    row:bf16[Total]=tcl.reshape(base)
    pad:bf16[Padding]=tcl.full(0.)
    flat:bf16[Whole]=tcl.concat([row,pad],output_axis_at=(Whole,0))
    ids:i32[Whole]=tcl.arange(Whole)
    valid:f32[Whole]=_valid(typecast(flat,tcl.f32),ids,Real.size)
    scores:f32[A,B]=tcl.reshape(valid)
    index:i32[A,B]=tcl.reshape(ids)
    best:f32[B]=_reduce_max_f(scores,[A])
    diff0:f32[A,B]=_subf(scores,best)
    masked:i32[A,B]=_select_index_where_max(diff0,index,Real.size)
    winners:i32[B]=_reduce_min_i(masked,[A])
    Spare=tcl.Axis(64)
    Combined=tcl.Axis(B.size+64)
    Both=tcl.Axis(Combined.size.div_exact(2))
    rank:i32[Spare]=tcl.arange(Spare)
    extra:i32[Spare]=offset(rank,Real.size-64)
    candidates:i32[Combined]=tcl.concat([winners,extra],output_axis_at=(Combined,0))
    rows:bf16[Combined,X]=tcl.gather(orig,candidates,Total)
    mat:bf16[C,Both,X]=tcl.reshape(rows)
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
    b:f32[One,X]=einsum_dpe(l,wh,[One,X],tcl.f32)
    y:f32[One,X]=binary_add(b,bh,tcl.f32)
    adjusted:bf16[One,X]=binary_add(x,y,tcl.bf16)
    exact:bf16[One,C,Both]=head_shard(adjusted,mat)
    shortlist:bf16[One,Combined]=tcl.reshape(exact)
    cap:f32[One,Combined]=typecast(shortlist,tcl.f32)
    maximum:f32[One]=_reduce_max_f(cap,[Combined])
    delta:f32[One,Combined]=_subf(cap,maximum)
    chosen:i32[One,Combined]=_select_index_where_max(delta,candidates,Real.size)
    pickid:i32[One]=_reduce_min_i(chosen,[Combined])
    return state,pickid

