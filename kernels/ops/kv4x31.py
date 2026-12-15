from __future__ import annotations

import furiosa.tcl as tcl

from sdk6_chunk import chunk_stop,chunk_stop_after

from furiosa.kernels.common.attention.flash_attention import interleaving_rescale_and_add

from furiosa.kernels.common.contract import einsum_dpe_typed

from furiosa.kernels.common.math import (
    binary_div, elementwise_exp_diff, elementwise_max, elementwise_rescale_and_add, reduce_max, reduce_sum,
)

from furiosa.kernels.common.tensor import broadcast_to, typecast

from furiosa.tcl import core

from device_attention import SCALE, _ages, _attention_scores, _relative_indices

from fastg import _spans

from screened_head_kernels import _quant

from paged_attention import _aged_scores,_merge_attention_tile

@tcl.tensor_operation
def prob8(x):
    boosted=tcl.operation.mulf(x,256.)
    return tcl.commit.typecast(boosted,tcl.f8_e4)

@tcl.tensor_operation
def correct8(value):
    return tcl.operation.mulf(value,0.00390625)

from correctop import small,merge

@tcl.tensor_operation
def stable(x):
    return tcl.operation.mulf(x,256.)

from nibbleop import contract_lut

from fastm import fp4_to_fp8_lookup_table

@tcl.tensor_operation
def with_scale(hi,lo,scale):
    dot=tcl.operation.addf(hi,tcl.operation.mulf(lo,0.0078125))
    return tcl.operation.mulf(dot,scale)

@tcl.tensor_operation
def apply_gain(prob,scale):
    return tcl.operation.mulf(prob,scale)

@tcl.kernel
def merge_packed(
    masked: f32[H,G,S], values: f4_e2[S,H,D],scales:bf16[S,H], max_state: f32[H,G], sum_state: f32[H,G],
    val_state: f32[H,G,D],
    split_heads: tcl.constexpr[bool],
) -> (f32[H,G], f32[H,G], f32[H,G,D]):
    current_max: f32[H,G] = reduce_max(masked, [S], output_type=tcl.f32)
    new_max: f32[H,G] = elementwise_max(max_state, current_max, output_type=tcl.f32)
    decay: f32[H,G] = elementwise_exp_diff(max_state, new_max, output_type=tcl.f32)
    exp: f32[H,G,S] = elementwise_exp_diff(masked, new_max, output_type=tcl.f32)
    current_sum: f32[H,G] = reduce_sum(exp, [S], output_type=tcl.f32)
    new_sum: f32[H,G] = elementwise_rescale_and_add(sum_state, decay, current_sum, output_type=tcl.f32)

    Two=tcl.Axis(2)
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    product:f32[H,G,S]=apply_gain(exp,scales)
    shi:f8_e4[H,G,S]=prob8(product)
    sx:f32[H,G,S]=stable(product)
    slo:f8_e4[H,G,S]=small(sx,shi)
    stack:f8_e4[Two,H,G,S]=tcl.concat([shi,slo],output_axis_at=(Two,0))
    probs:f8_e4[Two,Cluster,Head,G,S]=tcl.reshape(stack)
    split_value:f4_e2[S,Cluster,Head,D]=tcl.reshape(values)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    lut=fp4_to_fp8_lookup_table()
    weighted=contract_lut(split_value,probs,lut,[Two,Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
    pair:f32[Two,H,G,D]=tcl.reshape(weighted)
    first:f32[H,G,D]=tcl.slice(pair,Two,0)
    second:f32[H,G,D]=tcl.slice(pair,Two,1)
    fixed:f32[H,G,D]=merge(first,second)
    adjusted:f32[H,G,D]=correct8(fixed)
    new_value: f32[H,G,D] = interleaving_rescale_and_add(val_state, adjusted, decay, output_type=tcl.f32)
    return new_max, new_sum, new_value

@tcl.kernel
def pageold(q: bf16[H,G,D],ids: i32[P],keys: KVType[N,A,H,D],values: KVType[N,A,H,D],
             m: f32[H,G],z: f32[H,G],num: f32[H,G,D],KVType: tcl.ElementType,Half:tcl.Axis,
             split_heads: tcl.constexpr[bool]) -> (f32[H,G],f32[H,G],f32[H,G,D]):
    S=tcl.Axis(P.size*A.size)
    packed_k: KVType[P,A,H,D]=tcl.gather(keys,ids,N)
    packed_v: KVType[P,A,H,D]=tcl.gather(values,ids,N)
    flat_k: KVType[S,H,D]=tcl.reshape(packed_k)
    flat_v: KVType[S,H,D]=tcl.reshape(packed_v)
    k:f8_e4[S,H,D]=flat_k
    Two=tcl.Axis(2)
    hi:f8_e4[H,G,D]=_quant(q)
    lo:f8_e4[H,G,D]=small(q,hi)
    q8:f8_e4[Two,H,G,D]=tcl.concat([hi,lo],output_axis_at=(Two,0))
    v: bf16[S,H,D]=typecast(flat_v,tcl.bf16)
    if split_heads:
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: f8_e4[Two,Cluster,Head,G,D]=tcl.reshape(q8)
        split_k: f8_e4[S,Cluster,Head,D]=tcl.reshape(k)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        split_qk=einsum_dpe_typed(split_q,split_k,[Two,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        pair:f32[Two,H,G,S]=tcl.reshape(split_qk)
        dot0:f32[H,G,S]=tcl.slice(pair,Two,0)
        dot1:f32[H,G,S]=tcl.slice(pair,Two,1)
        qk:f32[H,G,S]=merge(dot0,dot1)
    else:
        qk=einsum_dpe_typed(q8,k,[H,G,S],tcl.f32)
    scored: f32[H,G,S]=_aged_scores(qk)
    new_m,new_z,new_n=_merge_attention_tile(scored,v,m,z,num,split_heads)
    return new_m,new_z,new_n

@tcl.kernel
def pagekey(q: bf16[H,G,D],ids: i32[P],kcode:u8[N,A,H,Half],kg:bf16[N,A,H],values: KVType[N,A,H,D],
             m: f32[H,G],z: f32[H,G],num: f32[H,G,D],KVType: tcl.ElementType,Half:tcl.Axis,
             split_heads: tcl.constexpr[bool]) -> (f32[H,G],f32[H,G],f32[H,G,D]):
    S=tcl.Axis(P.size*A.size)
    keys:f4_e2[N,A,H,D]=tcl.transmute(kcode,element_type=tcl.f4_e2,output_axis=D)
    packed_k:f4_e2[P,A,H,D]=tcl.gather(keys,ids,N)
    kgain:bf16[P,A,H]=tcl.gather(kg,ids,N)
    ks:bf16[S,H]=tcl.reshape(kgain)
    packed_v: KVType[P,A,H,D]=tcl.gather(values,ids,N)
    flat_k:f4_e2[S,H,D]=tcl.reshape(packed_k)
    flat_v: KVType[S,H,D]=tcl.reshape(packed_v)
    k:f4_e2[S,H,D]=flat_k
    Two=tcl.Axis(2)
    hi:f8_e4[H,G,D]=_quant(q)
    lo:f8_e4[H,G,D]=small(q,hi)
    q8:f8_e4[Two,H,G,D]=tcl.concat([hi,lo],output_axis_at=(Two,0))
    v: bf16[S,H,D]=typecast(flat_v,tcl.bf16)
    if split_heads:
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: f8_e4[Two,Cluster,Head,G,D]=tcl.reshape(q8)
        split_k: f4_e2[S,Cluster,Head,D]=tcl.reshape(k)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        lut=fp4_to_fp8_lookup_table()
        split_qk=contract_lut(split_k,split_q,lut,[Two,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        pair:f32[Two,H,G,S]=tcl.reshape(split_qk)
        dot0:f32[H,G,S]=tcl.slice(pair,Two,0)
        dot1:f32[H,G,S]=tcl.slice(pair,Two,1)
        merged:f32[H,G,S]=merge(dot0,dot1)
        qk:f32[H,G,S]=apply_gain(merged,ks)
    else:
        qk=einsum_dpe_typed(q8,k,[H,G,S],tcl.f32)
    scored: f32[H,G,S]=_aged_scores(qk)
    new_m,new_z,new_n=_merge_attention_tile(scored,v,m,z,num,split_heads)
    return new_m,new_z,new_n

@tcl.kernel
def pageval(q: bf16[H,G,D],ids: i32[P],keys: KVType[N,A,H,D],vcode:u8[N,A,H,Half],vg:bf16[N,A,H],
             m: f32[H,G],z: f32[H,G],num: f32[H,G,D],KVType: tcl.ElementType,Half:tcl.Axis,
             split_heads: tcl.constexpr[bool]) -> (f32[H,G],f32[H,G],f32[H,G,D]):
    S=tcl.Axis(P.size*A.size)
    packed_k: KVType[P,A,H,D]=tcl.gather(keys,ids,N)
    values:f4_e2[N,A,H,D]=tcl.transmute(vcode,element_type=tcl.f4_e2,output_axis=D)
    packed_v:f4_e2[P,A,H,D]=tcl.gather(values,ids,N)
    vgain:bf16[P,A,H]=tcl.gather(vg,ids,N)
    vs:bf16[S,H]=tcl.reshape(vgain)
    flat_k: KVType[S,H,D]=tcl.reshape(packed_k)
    flat_v:f4_e2[S,H,D]=tcl.reshape(packed_v)
    k:f8_e4[S,H,D]=flat_k
    Two=tcl.Axis(2)
    hi:f8_e4[H,G,D]=_quant(q)
    lo:f8_e4[H,G,D]=small(q,hi)
    q8:f8_e4[Two,H,G,D]=tcl.concat([hi,lo],output_axis_at=(Two,0))
    v: f4_e2[S,H,D]=flat_v
    if split_heads:
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: f8_e4[Two,Cluster,Head,G,D]=tcl.reshape(q8)
        split_k: f8_e4[S,Cluster,Head,D]=tcl.reshape(k)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        split_qk=einsum_dpe_typed(split_q,split_k,[Two,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        pair:f32[Two,H,G,S]=tcl.reshape(split_qk)
        dot0:f32[H,G,S]=tcl.slice(pair,Two,0)
        dot1:f32[H,G,S]=tcl.slice(pair,Two,1)
        qk:f32[H,G,S]=merge(dot0,dot1)
    else:
        qk=einsum_dpe_typed(q8,k,[H,G,S],tcl.f32)
    scored: f32[H,G,S]=_aged_scores(qk)
    new_m,new_z,new_n=merge_packed(scored,v,vs,m,z,num,split_heads)
    return new_m,new_z,new_n

@tcl.kernel
def pageboth(q: bf16[H,G,D],ids: i32[P],kcode:u8[N,A,H,Half],kg:bf16[N,A,H],vcode:u8[N,A,H,Half],vg:bf16[N,A,H],
             m: f32[H,G],z: f32[H,G],num: f32[H,G,D],KVType: tcl.ElementType,Half:tcl.Axis,
             split_heads: tcl.constexpr[bool]) -> (f32[H,G],f32[H,G],f32[H,G,D]):
    S=tcl.Axis(P.size*A.size)
    keys:f4_e2[N,A,H,D]=tcl.transmute(kcode,element_type=tcl.f4_e2,output_axis=D)
    packed_k:f4_e2[P,A,H,D]=tcl.gather(keys,ids,N)
    kgain:bf16[P,A,H]=tcl.gather(kg,ids,N)
    ks:bf16[S,H]=tcl.reshape(kgain)
    values:f4_e2[N,A,H,D]=tcl.transmute(vcode,element_type=tcl.f4_e2,output_axis=D)
    packed_v:f4_e2[P,A,H,D]=tcl.gather(values,ids,N)
    vgain:bf16[P,A,H]=tcl.gather(vg,ids,N)
    vs:bf16[S,H]=tcl.reshape(vgain)
    flat_k:f4_e2[S,H,D]=tcl.reshape(packed_k)
    flat_v:f4_e2[S,H,D]=tcl.reshape(packed_v)
    k:f4_e2[S,H,D]=flat_k
    Two=tcl.Axis(2)
    hi:f8_e4[H,G,D]=_quant(q)
    lo:f8_e4[H,G,D]=small(q,hi)
    q8:f8_e4[Two,H,G,D]=tcl.concat([hi,lo],output_axis_at=(Two,0))
    v: f4_e2[S,H,D]=flat_v
    if split_heads:
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: f8_e4[Two,Cluster,Head,G,D]=tcl.reshape(q8)
        split_k: f4_e2[S,Cluster,Head,D]=tcl.reshape(k)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        lut=fp4_to_fp8_lookup_table()
        split_qk=contract_lut(split_k,split_q,lut,[Two,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        pair:f32[Two,H,G,S]=tcl.reshape(split_qk)
        dot0:f32[H,G,S]=tcl.slice(pair,Two,0)
        dot1:f32[H,G,S]=tcl.slice(pair,Two,1)
        merged:f32[H,G,S]=merge(dot0,dot1)
        qk:f32[H,G,S]=apply_gain(merged,ks)
    else:
        qk=einsum_dpe_typed(q8,k,[H,G,S],tcl.f32)
    scored: f32[H,G,S]=_aged_scores(qk)
    new_m,new_z,new_n=merge_packed(scored,v,vs,m,z,num,split_heads)
    return new_m,new_z,new_n

