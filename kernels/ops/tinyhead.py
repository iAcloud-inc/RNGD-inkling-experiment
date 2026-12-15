from __future__ import annotations

import furiosa.tcl as tcl

from headops import fp,_valid,_reduce_max_f,_subf,_reduce_min_i,_select_index_where_max,typecast,logit_softcap,head_shard

from fastm import table_lookup

@tcl.kernel
def select(x:bf16[T,D],pick:i16[P],w:f8_e4[C,V,P],s:bf16[C,V],original:bf16[Total,D],
           Real:tcl.Axis,A:tcl.Axis,B:tcl.Axis,Half:tcl.Axis)->i32[T]:
    tcl.static_assert(T.size==1)
    Whole=tcl.Axis(A.size*B.size)
    Padding=tcl.Axis(Whole.size-Total.size)
    vec:bf16[D]=tcl.reshape(x)
    cut:bf16[P]=table_lookup(pick,vec)
    first:bf16[T,P]=tcl.reshape(cut)
    logits=fp(first,w,s)
    row:bf16[Total]=tcl.reshape(logits)
    pad:bf16[Padding]=tcl.full(0.)
    flat:bf16[Whole]=tcl.concat([row,pad],output_axis_at=(Whole,0))
    ids:i32[Whole]=tcl.arange(Whole)
    valid:f32[Whole]=_valid(typecast(flat,tcl.f32),ids,Real.size)
    scores:f32[A,B]=tcl.reshape(valid)
    index:i32[A,B]=tcl.reshape(ids)
    best:f32[B]=_reduce_max_f(scores,[A])
    diff:f32[A,B]=_subf(scores,best)
    masked:i32[A,B]=_select_index_where_max(diff,index,Real.size)
    winners:i32[B]=_reduce_min_i(masked,[A])
    rows:bf16[B,D]=tcl.gather(original,winners,Total)
    mat:bf16[C,Half,D]=tcl.reshape(rows)
    exact:bf16[T,C,Half]=head_shard(x,mat)
    shortlist:bf16[T,B]=tcl.reshape(exact)
    cap:f32[T,B]=logit_softcap(typecast(shortlist,tcl.f32),30.)
    maximum:f32[T]=_reduce_max_f(cap,[B])
    delta:f32[T,B]=_subf(cap,maximum)
    chosen:i32[T,B]=_select_index_where_max(delta,winners,Real.size)
    pickid:i32[T]=_reduce_min_i(chosen,[B])
    return pickid

