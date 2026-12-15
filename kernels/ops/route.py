from __future__ import annotations

import furiosa.tcl as tcl

from inkling_kernels.inkling_router import binary_add,binary_mul,sigmoid,_log_sigmoid,_maximum,_exp_difference,_router_sum,log,router_prepacked,typecast,_id_difference,_difference,_smallest_hit,_select_logit

from fastm import einsum_dpe_typed,upstore,dnstore,batch_middle

from furiosa.kernels.common.math import reduce_sum

@tcl.tensor_operation
def to_float(x):
    return tcl.operation.to_float(x)

@tcl.tensor_operation
def earlier(diff):
    return tcl.operation.where(diff>0,1.,0.)

@tcl.tensor_operation
def pairwise(diff,tie):
    tied=tcl.operation.where(diff==0.,tie,0.)
    return tcl.operation.where(diff<0.,1.,tied)

@tcl.tensor_operation
def at(diff,indices,depth,size):
    selected=tcl.operation.where(diff==0.,indices,size)
    return tcl.operation.reduce(selected,axes=[depth],op=tcl.Mini)

@tcl.tensor_operation
def pick_f(logits,masked,axis):
    val=tcl.operation.where(masked==0.,logits,-3.4028234663852886e38)
    return tcl.operation.reduce(val,axes=[axis],op=tcl.Maxf)

@tcl.kernel
def many(logits:f32[T,E],bias:f32[E],K:tcl.Axis)->(f32[T,K],i16[T,K]):
    J=tcl.Axis(E.size)
    probs:f32[T,E]=sigmoid(logits)
    ranked:f32[T,E]=binary_add(probs,bias)
    peers:f32[T,J]=tcl.reshape(ranked)
    idx:i32[E]=tcl.arange(E)
    others:i32[J]=tcl.arange(J)
    slots:i32[K]=tcl.arange(K)
    delta:f32[T,E,J]=_difference(ranked,peers)
    order:i32[E,J]=_id_difference(idx,others)
    tie:f32[E,J]=earlier(order)
    gt:f32[T,E,J]=pairwise(delta,tie)
    counts:f32[T,E]=reduce_sum(gt,[J])
    indices:f32[K]=to_float(slots)
    masked:f32[T,E,K]=_difference(counts,indices)
    top:i32[T,K]=at(masked,idx,E,E.size)
    sel:f32[T,K]=pick_f(logits,masked,E)
    log_probs:f32[T,K]=_log_sigmoid(sel)
    maximum:f32[T]=_maximum(log_probs,K)
    shifted:f32[T,K]=_exp_difference(log_probs,maximum)
    total:f32[T]=_router_sum(shifted)
    ltotal:f32[T]=log(total)
    logsumexp:f32[T]=binary_add(maximum,ltotal)
    normalized:f32[T,K]=_exp_difference(log_probs,logsumexp)
    scaled:f32[T,K]=binary_mul(normalized,8.)
    return scaled,typecast(top,tcl.i16)

@tcl.kernel
def compact(x:bf16[T,D],gate:bf16[E,D],bias:f32[E],K:tcl.Axis)->(f32[T,K],i16[T,K]):
    logits:f32[T,E]=einsum_dpe_typed(x,gate,[T,E],tcl.f32)
    scores,ordered=many(logits,bias,K)
    return scores,ordered

@tcl.kernel
def original(
    x: bf16[T,D], w: bf16[C,E,U], bias: f32[E], K: tcl.Axis,
) -> (f32[T,K], i16[T,K]):
    """Project the reference 1024+1024+256 blocks in one grouped DPE operation."""
    tcl.static_assert(D.size == 2304)
    tcl.static_assert(C.size == 3)
    tcl.static_assert(U.size == 1024)
    Tail = tcl.Axis(256)
    Pad = tcl.Axis(768)
    x0: bf16[T,U] = tcl.slice(x, D, 0, output_axis=U)
    x1: bf16[T,U] = tcl.slice(x, D, 1024, output_axis=U)
    x2: bf16[T,Tail] = tcl.slice(x, D, 2048, output_axis=Tail)
    zeros: bf16[T,Pad] = tcl.full(0.0)
    tail: bf16[T,U] = tcl.concat([x2, zeros], output_axis_at=(U, 1))
    blocks: bf16[T,C,U] = tcl.concat([x0, x1, tail], output_axis_at=(C, 1))
    products: f32[T,C,E] = einsum_dpe_typed(blocks, w, [T,C,E], tcl.f32)
    p0: f32[T,E] = tcl.slice(products, C, 0)
    p1: f32[T,E] = tcl.slice(products, C, 1)
    p2: f32[T,E] = tcl.slice(products, C, 2)
    left: f32[T,E] = binary_add(p0, p1)
    logits: f32[T,E] = binary_add(left, p2)
    scores, ids = many(logits, bias, K)
    return scores, ids

@tcl.kernel
def duela(x:bf16[T,D],gate:bf16[E,D],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=compact(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upstore(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnstore(mid,ids,w2,gain2,1)
    return out

@tcl.kernel
def duelp(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=original(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upstore(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnstore(mid,ids,w2,gain2,1)
    return out

