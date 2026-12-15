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

from lastg import joined

from phaseg import _quant,small,merge,recover_tile,twoboth_tile,prob8,correct8

from full23 import first_tile

@tcl.kernel
def _merge_one(
    masked: f32[H,G,S], values: f8_e4[S,H,D], max_state: f32[H,G], sum_state: f32[H,G],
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
    shi:f8_e4[H,G,S]=prob8(exp)
    probs:f8_e4[Cluster,Head,G,S]=tcl.reshape(shi)
    split_value:f8_e4[S,Cluster,Head,D]=tcl.reshape(values)
    layout=tcl.context(layout={tcl.Cluster:Cluster})
    weighted=einsum_dpe_typed(probs,split_value,[Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
    fixed:f32[H,G,D]=tcl.reshape(weighted)
    adjusted:f32[H,G,D]=correct8(fixed)
    new_value: f32[H,G,D] = interleaving_rescale_and_add(val_state, adjusted, decay, output_type=tcl.f32)
    return new_max, new_sum, new_value

@tcl.kernel
def prob_tile(q: bf16[H,G,D],ids: i32[P],keys: KVType[N,A,H,D],values: KVType[N,A,H,D],
             m: f32[H,G],z: f32[H,G],num: f32[H,G,D],KVType: tcl.ElementType,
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
    v:f8_e4[S,H,D]=flat_v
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
    new_m,new_z,new_n=_merge_one(scored,v,m,z,num,split_heads)
    return new_m,new_z,new_n

@tcl.kernel
def solo_tile(q: bf16[H,G,D],ids: i32[P],keys: KVType[N,A,H,D],values: KVType[N,A,H,D],
             m: f32[H,G],z: f32[H,G],num: f32[H,G,D],KVType: tcl.ElementType,
             split_heads: tcl.constexpr[bool]) -> (f32[H,G],f32[H,G],f32[H,G,D]):
    S=tcl.Axis(P.size*A.size)
    packed_k: KVType[P,A,H,D]=tcl.gather(keys,ids,N)
    packed_v: KVType[P,A,H,D]=tcl.gather(values,ids,N)
    flat_k: KVType[S,H,D]=tcl.reshape(packed_k)
    flat_v: KVType[S,H,D]=tcl.reshape(packed_v)
    k:f8_e4[S,H,D]=flat_k
    Two=tcl.Axis(2)
    hi:f8_e4[H,G,D]=_quant(q)
    v:f8_e4[S,H,D]=flat_v
    if split_heads:
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: f8_e4[Cluster,Head,G,D]=tcl.reshape(hi)
        split_k: f8_e4[S,Cluster,Head,D]=tcl.reshape(k)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        split_qk=einsum_dpe_typed(split_q,split_k,[Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        qk:f32[H,G,S]=tcl.reshape(split_qk)
    else:
        qk=einsum_dpe_typed(hi,k,[H,G,S],tcl.f32)
    scored: f32[H,G,S]=_aged_scores(qk)
    new_m,new_z,new_n=_merge_one(scored,v,m,z,num,split_heads)
    return new_m,new_z,new_n

@tcl.kernel
def probtwo(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=twoboth_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=twoboth_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=twoboth_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=twoboth_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def probfull(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=prob_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=prob_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=prob_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=prob_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def probfirst(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=prob_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=prob_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def probsolo(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=solo_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=solo_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=solo_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=solo_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def probhalf(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=solo_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=solo_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def probmid(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=solo_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=solo_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=solo_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

