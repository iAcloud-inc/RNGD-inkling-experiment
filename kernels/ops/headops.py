from __future__ import annotations

from pathlib import Path

import sys,time,json,statistics,math

import torch,furiosa.torch as ft,furiosa.tcl as tcl

from device_head import project_and_select,select_token,compile_tcl

from screened_head_kernels import _quant,binary_mul,einsum_dpe_typed

from lm_head_projection import head_shard

from safetensors import safe_open

from furiosa.torch.profiler import Profiler,RecordFunction

from device_attention import _load_weights

@tcl.kernel
def fp(x:bf16[T,D],w:f8_e4[C,V,D],s:bf16[C,V])->bf16[T,C,V]:
    layout=tcl.context(layout={tcl.Cluster:C})
    qx:f8_e4[T,D]=_quant(x)
    raw:f32[T,C,V]=einsum_dpe_typed(qx,w,[T,C,V],tcl.f32,compiler_hints=layout)
    scaled:bf16[T,C,V]=binary_mul(raw,s)
    return scaled

@tcl.kernel
def pick(x:bf16[T,D],w:f8_e4[C,V,D],s:bf16[C,V],Total:tcl.Axis,Real:tcl.Axis)->i32[T]:
    logits=fp(x,w,s)
    return select_token(logits,Total,Real)

def quant(w):
    parts=[]; scales=[]
    for a in w.flatten(0,1).split(4096):
        gain=(a.float().abs().amax(-1)/448).clamp_min(1e-10).bfloat16()
        parts.append((a.float()/gain.float()[:,None]).clamp(-448,448).to(torch.float8_e4m3fn))
        scales.append(gain)
    return torch.cat(parts).reshape_as(w),torch.cat(scales).reshape(w.shape[:2])

from screened_head_kernels import _valid,_reduce_max_f,_subf,_reduce_min_i,_select_index_where_max,typecast,logit_softcap

@tcl.kernel
def rerank(x:bf16[T,D],w:f8_e4[C,V,D],s:bf16[C,V],original:bf16[Total,D],Real:tcl.Axis)->i32[T]:
    A=tcl.Axis(391)
    B=tcl.Axis(512)
    Half=tcl.Axis(256)
    logits=fp(x,w,s)
    flat:bf16[Total]=tcl.reshape(logits)
    ids:i32[Total]=tcl.arange(Total)
    valid:f32[Total]=_valid(typecast(flat,tcl.f32),ids,Real.size)
    scores:f32[A,B]=tcl.reshape(valid)
    index:i32[A,B]=tcl.reshape(ids)
    best:f32[B]=_reduce_max_f(scores,[A])
    diff:f32[A,B]=_subf(scores,best)
    masked:i32[A,B]=_select_index_where_max(diff,index,Total.size)
    winners:i32[B]=_reduce_min_i(masked,[A])
    rows:bf16[B,D]=tcl.gather(original,winners,Total)
    mat:bf16[C,Half,D]=tcl.reshape(rows)
    exact:bf16[T,C,Half]=head_shard(x,mat)
    shortlist:bf16[T,B]=tcl.reshape(exact)
    cap:f32[T,B]=logit_softcap(typecast(shortlist,tcl.f32),30.)
    maximum:f32[T]=_reduce_max_f(cap,[B])
    delta:f32[T,B]=_subf(cap,maximum)
    chosen:i32[T,B]=_select_index_where_max(delta,winners,Total.size)
    pickid:i32[T]=_reduce_min_i(chosen,[B])
    return pickid

@tcl.kernel
def winner(x:bf16[T,D],logits:bf16[T,C,V],original:bf16[Total,D],Real:tcl.Axis)->i32[T]:
    A=tcl.Axis(391)
    B=tcl.Axis(512)
    Half=tcl.Axis(256)
    flat:bf16[Total]=tcl.reshape(logits)
    ids:i32[Total]=tcl.arange(Total)
    valid:f32[Total]=_valid(typecast(flat,tcl.f32),ids,Real.size)
    scores:f32[A,B]=tcl.reshape(valid)
    index:i32[A,B]=tcl.reshape(ids)
    best:f32[B]=_reduce_max_f(scores,[A])
    diff:f32[A,B]=_subf(scores,best)
    masked:i32[A,B]=_select_index_where_max(diff,index,Total.size)
    winners:i32[B]=_reduce_min_i(masked,[A])
    rows:bf16[B,D]=tcl.gather(original,winners,Total)
    mat:bf16[C,Half,D]=tcl.reshape(rows)
    exact:bf16[T,C,Half]=head_shard(x,mat)
    shortlist:bf16[T,B]=tcl.reshape(exact)
    cap:f32[T,B]=logit_softcap(typecast(shortlist,tcl.f32),30.)
    maximum:f32[T]=_reduce_max_f(cap,[B])
    delta:f32[T,B]=_subf(cap,maximum)
    chosen:i32[T,B]=_select_index_where_max(delta,winners,Total.size)
    pickid:i32[T]=_reduce_min_i(chosen,[B])
    return pickid

@tcl.kernel
def rerank_many(x:bf16[T,D],w:f8_e4[C,V,D],s:bf16[C,V],original:bf16[Total,D],Real:tcl.Axis)->i32[T]:
    One=tcl.Axis(1)
    logits=fp(x,w,s)
    ids=[]
    for i in range(int(T.size)):
        row:bf16[One,D]=tcl.slice(x,T,i,output_axis=One)
        selected:bf16[One,C,V]=tcl.slice(logits,T,i,output_axis=One)
        top:i32[One]=winner(row,selected,original,Real)
        ids.append(top)
    result:i32[T]=tcl.concat(ids,output_axis_at=(T,0))
    return result

