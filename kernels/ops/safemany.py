from __future__ import annotations

import furiosa.tcl as tcl

from headops import fp,_valid,_reduce_max_f,_subf,_reduce_min_i,_select_index_where_max,typecast,logit_softcap,head_shard

from fastm import table_lookup

@tcl.tensor_operation
def offset(idx,base):
    return tcl.operation.addi(idx,base)

@tcl.kernel
def winner(x:bf16[T,D],logits:bf16[T,C,V],original:bf16[Total,D],
           Real:tcl.Axis,A:tcl.Axis,B:tcl.Axis,Half:tcl.Axis)->i32[T]:
    Whole=tcl.Axis(A.size*B.size)
    Padding=tcl.Axis(Whole.size-Total.size)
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
    Spare=tcl.Axis(64)
    Combined=tcl.Axis(B.size+64)
    Both=tcl.Axis(Half.size+32)
    rank:i32[Spare]=tcl.arange(Spare)
    extra:i32[Spare]=offset(rank,Real.size-64)
    candidates:i32[Combined]=tcl.concat([winners,extra],output_axis_at=(Combined,0))
    rows:bf16[Combined,D]=tcl.gather(original,candidates,Total)
    mat:bf16[C,Both,D]=tcl.reshape(rows)
    exact:bf16[T,C,Both]=head_shard(x,mat)
    shortlist:bf16[T,Combined]=tcl.reshape(exact)
    cap:f32[T,Combined]=logit_softcap(typecast(shortlist,tcl.f32),30.)
    maximum:f32[T]=_reduce_max_f(cap,[Combined])
    delta:f32[T,Combined]=_subf(cap,maximum)
    chosen:i32[T,Combined]=_select_index_where_max(delta,candidates,Real.size)
    pickid:i32[T]=_reduce_min_i(chosen,[Combined])
    return pickid

@tcl.kernel
def screen(x:bf16[T,D],pick:i16[P],w:f8_e4[C,V,P],s:bf16[C,V],original:bf16[Total,D],
           Real:tcl.Axis,A:tcl.Axis,B:tcl.Axis,Half:tcl.Axis)->i32[T]:
    One=tcl.Axis(1)
    features=[]
    for i in range(int(T.size)):
        vec:bf16[D]=tcl.slice(x,T,i)
        cut:bf16[P]=table_lookup(pick,vec)
        feature:bf16[One,P]=tcl.reshape(cut)
        features.append(feature)
    inputs:bf16[T,P]=tcl.concat(features,output_axis_at=(T,0))
    logits=fp(inputs,w,s)
    answers=[]
    for i in range(int(T.size)):
        row:bf16[One,D]=tcl.slice(x,T,i,output_axis=One)
        selected:bf16[One,C,V]=tcl.slice(logits,T,i,output_axis=One)
        answer=winner(row,selected,original,Real,A,B,Half)
        answers.append(answer)
    result:i32[T]=tcl.concat(answers,output_axis_at=(T,0))
    return result

