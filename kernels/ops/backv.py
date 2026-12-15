from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.kernels.common.math import binary_div,reduce_sum

from route import (sigmoid,binary_add,binary_mul,at,pick_f,einsum_dpe_typed,duela,typecast,
                   _log_sigmoid,_maximum,_exp_difference,_router_sum,log,upstore,dnstore,batch_middle)

from route import many, _difference, _id_difference, earlier, pairwise, to_float

from decoder_state import fixed_post_mlp,folded_post

@tcl.kernel
def scores(x:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],K:tcl.Axis,quick:tcl.constexpr[bool])->(f32[B,K],i32[B,K]):
    A=tcl.Axis(Z.size)
    logits:f32[B,Z]=einsum_dpe_typed(x,gate,[B,Z],tcl.f32)
    probs:f32[B,Z]=sigmoid(logits)
    ranked:f32[B,Z]=binary_add(probs,bias)
    peers:f32[B,A]=tcl.reshape(ranked)
    idx:i32[Z]=tcl.arange(Z)
    others:i32[A]=tcl.arange(A)
    slots:i32[K]=tcl.arange(K)
    delta:f32[B,Z,A]=_difference(ranked,peers)
    order:i32[Z,A]=_id_difference(idx,others)
    tie:f32[Z,A]=earlier(order)
    gt:f32[B,Z,A]=pairwise(delta,tie)
    counts:f32[B,Z]=reduce_sum(gt,[A])
    indices:f32[K]=to_float(slots)
    masked:f32[B,Z,K]=_difference(counts,indices)
    ids:i32[B,K]=at(masked,idx,Z,Z.size)
    if quick:
        chosen:f32[B,K]=pick_f(probs,masked,Z)
        divisor:f32[B]=reduce_sum(chosen,[K],output_type=tcl.f32)
        norm:f32[B,K]=binary_div(chosen,divisor,output_type=tcl.f32)
        scaled:f32[B,K]=binary_mul(norm,8.)
    else:
        sel:f32[B,K]=pick_f(logits,masked,Z)
        log_probs:f32[B,K]=_log_sigmoid(sel)
        maximum:f32[B]=_maximum(log_probs,K)
        shifted:f32[B,K]=_exp_difference(log_probs,maximum)
        total:f32[B]=_router_sum(shifted)
        ltotal:f32[B]=log(total)
        logsumexp:f32[B]=binary_add(maximum,ltotal)
        normalized:f32[B,K]=_exp_difference(log_probs,logsumexp)
        scaled:f32[B,K]=binary_mul(normalized,8.)
    return scaled,ids

@tcl.kernel
def fastback(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],tree:tcl.constexpr[bool],blocks:tcl.constexpr[int])->bf16[B,X]:
    if style==0:
        out=duela(act,gate,bias,w,gu,w2,gd,K,V,F)
    else:
        gains,ids=scores(act,gate,bias,K,style==2)
        data:bf16[B,M,V]=tcl.reshape(act)
        upper:bf16[B,K,Y]=upstore(data,ids,w,gu,blocks)
        m:bf16[B,K,F]=batch_middle(upper,gains,F)
        mid:bf16[B,K,I,V]=tcl.reshape(m)
        out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,blocks)
    if tree:
        values:f32[B,K,Y]=typecast(out,tcl.f32)
        subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
        merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
        row:bf16[B,X]=tcl.reshape(merged)
        result=fixed_post_mlp(skip,row,hm,wc2)
    else:
        result=folded_post(skip,out,hm,wc2)
    return result

