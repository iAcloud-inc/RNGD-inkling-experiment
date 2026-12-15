from __future__ import annotations
from phaseg import tcl,typecast,_quant,small,merge,_aged_scores,einsum_dpe_typed
from phaseg import interleaving_rescale_and_add,broadcast_to,binary_div,elementwise_rescale_and_add
from fastg import _limit,_attention_scores
from paged_attention import reduce_max,elementwise_max,elementwise_exp_diff,reduce_sum
from furiosa.kernels.common.math import binary_add
from bias44 import lowerbc64n128a3b1,raisebc64n128a3b1

@tcl.kernel
def initial(masked: f32[O,H,G,S].shard(O), values: bf16[S,O,H,D].shard(O), max_state: f32[O,H,G].shard(O), sum_state: f32[O,H,G].shard(O),
    val_state: f32[O,H,G,D].shard(O),
    split_heads: tcl.constexpr[bool],
) -> (f32[O,H,G].shard(O), f32[O,H,G].shard(O), f32[O,H,G,D].shard(O)):
    current_max: f32[O,H,G].shard(O) = reduce_max(masked, [S], output_type=tcl.f32)
    new_max: f32[O,H,G].shard(O) = elementwise_max(max_state, current_max, output_type=tcl.f32)
    decay: f32[O,H,G].shard(O) = elementwise_exp_diff(max_state, new_max, output_type=tcl.f32)
    exp: f32[O,H,G,S].shard(O) = elementwise_exp_diff(masked, new_max, output_type=tcl.f32)
    current_sum: f32[O,H,G].shard(O) = reduce_sum(exp, [S], output_type=tcl.f32)
    new_sum: f32[O,H,G].shard(O) = binary_add(current_sum, decay, output_type=tcl.f32)

    exp_bf16: bf16[O,H,G,S].shard(O) = typecast(exp, tcl.bf16)
    if split_heads:
        Cluster = tcl.Axis(2)
        Head = tcl.Axis(H.size.div_exact(2))
        probs: bf16[O,Cluster,Head,G,S].shard(O) = tcl.reshape(exp_bf16)
        split_value: bf16[S,O,Cluster,Head,D].shard(O) = tcl.reshape(values)
        layout = tcl.compiler_hints(layout={tcl.Chip:O,tcl.Cluster: Cluster})
        split_weighted = einsum_dpe_typed(probs, split_value, [O,Cluster,Head,G,D], tcl.f32, compiler_hints=layout)
        weighted: f32[O,H,G,D].shard(O) = tcl.reshape(split_weighted)
    else:
        weighted = einsum_dpe_typed(exp_bf16, values, [O,H,G,D], tcl.f32)
    return new_max,new_sum,weighted

@tcl.kernel
def _merge_attention_tile(
    masked: f32[O,H,G,S].shard(O), values: bf16[S,O,H,D].shard(O), max_state: f32[O,H,G].shard(O), sum_state: f32[O,H,G].shard(O),
    val_state: f32[O,H,G,D].shard(O),
    split_heads: tcl.constexpr[bool],
) -> (f32[O,H,G].shard(O), f32[O,H,G].shard(O), f32[O,H,G,D].shard(O)):
    current_max: f32[O,H,G].shard(O) = reduce_max(masked, [S], output_type=tcl.f32)
    new_max: f32[O,H,G].shard(O) = elementwise_max(max_state, current_max, output_type=tcl.f32)
    decay: f32[O,H,G].shard(O) = elementwise_exp_diff(max_state, new_max, output_type=tcl.f32)
    exp: f32[O,H,G,S].shard(O) = elementwise_exp_diff(masked, new_max, output_type=tcl.f32)
    current_sum: f32[O,H,G].shard(O) = reduce_sum(exp, [S], output_type=tcl.f32)
    new_sum: f32[O,H,G].shard(O) = elementwise_rescale_and_add(sum_state, decay, current_sum, output_type=tcl.f32)

    exp_bf16: bf16[O,H,G,S].shard(O) = typecast(exp, tcl.bf16)
    if split_heads:
        Cluster = tcl.Axis(2)
        Head = tcl.Axis(H.size.div_exact(2))
        probs: bf16[O,Cluster,Head,G,S].shard(O) = tcl.reshape(exp_bf16)
        split_value: bf16[S,O,Cluster,Head,D].shard(O) = tcl.reshape(values)
        layout = tcl.compiler_hints(layout={tcl.Chip:O,tcl.Cluster: Cluster})
        split_weighted = einsum_dpe_typed(probs, split_value, [O,Cluster,Head,G,D], tcl.f32, compiler_hints=layout)
        weighted: f32[O,H,G,D].shard(O) = tcl.reshape(split_weighted)
    else:
        weighted = einsum_dpe_typed(exp_bf16, values, [O,H,G,D], tcl.f32)
    new_value: f32[O,H,G,D].shard(O) = interleaving_rescale_and_add(val_state, weighted, decay, output_type=tcl.f32)
    return new_max, new_sum, new_value

@tcl.kernel
def first_tile(q: bf16[O,H,G,D].shard(O),ids: i32[P].broadcast(),keys: KVType[N,A,O,H,D].shard(O),values: KVType[N,A,O,H,D].shard(O),
             m: f32[O,H,G].shard(O),z: f32[O,H,G].shard(O),num: f32[O,H,G,D].shard(O),KVType: tcl.ElementType,
             split_heads: tcl.constexpr[bool]) -> (f32[O,H,G].shard(O),f32[O,H,G].shard(O),f32[O,H,G,D].shard(O)):
    S=tcl.Axis(P.size*A.size)
    packed_k: KVType[P,A,O,H,D].shard(O)=tcl.gather(keys,ids,N,compiler_hints=tcl.compiler_hints(layout={tcl.Chip:O}))
    packed_v: KVType[P,A,O,H,D].shard(O)=tcl.gather(values,ids,N,compiler_hints=tcl.compiler_hints(layout={tcl.Chip:O}))
    flat_k: KVType[S,O,H,D].shard(O)=tcl.reshape(packed_k)
    flat_v: KVType[S,O,H,D].shard(O)=tcl.reshape(packed_v)
    k:f8_e4[S,O,H,D].shard(O)=flat_k
    Two=tcl.Axis(2)
    hi:f8_e4[O,H,G,D].shard(O)=_quant(q)
    lo:f8_e4[O,H,G,D].shard(O)=small(q,hi)
    q8:f8_e4[Two,O,H,G,D].shard(O)=tcl.concat([hi,lo],output_axis_at=(Two,0))
    v: bf16[S,O,H,D].shard(O)=typecast(flat_v,tcl.bf16)
    if split_heads:
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: f8_e4[Two,O,Cluster,Head,G,D].shard(O)=tcl.reshape(q8)
        split_k: f8_e4[S,O,Cluster,Head,D].shard(O)=tcl.reshape(k)
        layout=tcl.compiler_hints(layout={tcl.Chip:O,tcl.Cluster:Cluster})
        split_qk=einsum_dpe_typed(split_q,split_k,[Two,O,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        pair:f32[Two,O,H,G,S].shard(O)=tcl.reshape(split_qk)
        dot0:f32[O,H,G,S].shard(O)=tcl.slice(pair,Two,0)
        dot1:f32[O,H,G,S].shard(O)=tcl.slice(pair,Two,1)
        qk:f32[O,H,G,S].shard(O)=merge(dot0,dot1)
    else:
        qk=einsum_dpe_typed(q8,k,[O,H,G,S],tcl.f32)
    scored: f32[O,H,G,S].shard(O)=_aged_scores(qk)
    new_m,new_z,new_n=initial(scored,v,m,z,num,split_heads)
    return new_m,new_z,new_n

@tcl.kernel
def recover_tile(q: bf16[O,H,G,D].shard(O),ids: i32[P].broadcast(),keys: KVType[N,A,O,H,D].shard(O),values: KVType[N,A,O,H,D].shard(O),
             m: f32[O,H,G].shard(O),z: f32[O,H,G].shard(O),num: f32[O,H,G,D].shard(O),KVType: tcl.ElementType,
             split_heads: tcl.constexpr[bool]) -> (f32[O,H,G].shard(O),f32[O,H,G].shard(O),f32[O,H,G,D].shard(O)):
    S=tcl.Axis(P.size*A.size)
    packed_k: KVType[P,A,O,H,D].shard(O)=tcl.gather(keys,ids,N,compiler_hints=tcl.compiler_hints(layout={tcl.Chip:O}))
    packed_v: KVType[P,A,O,H,D].shard(O)=tcl.gather(values,ids,N,compiler_hints=tcl.compiler_hints(layout={tcl.Chip:O}))
    flat_k: KVType[S,O,H,D].shard(O)=tcl.reshape(packed_k)
    flat_v: KVType[S,O,H,D].shard(O)=tcl.reshape(packed_v)
    k:f8_e4[S,O,H,D].shard(O)=flat_k
    Two=tcl.Axis(2)
    hi:f8_e4[O,H,G,D].shard(O)=_quant(q)
    lo:f8_e4[O,H,G,D].shard(O)=small(q,hi)
    q8:f8_e4[Two,O,H,G,D].shard(O)=tcl.concat([hi,lo],output_axis_at=(Two,0))
    v: bf16[S,O,H,D].shard(O)=typecast(flat_v,tcl.bf16)
    if split_heads:
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        split_q: f8_e4[Two,O,Cluster,Head,G,D].shard(O)=tcl.reshape(q8)
        split_k: f8_e4[S,O,Cluster,Head,D].shard(O)=tcl.reshape(k)
        layout=tcl.compiler_hints(layout={tcl.Chip:O,tcl.Cluster:Cluster})
        split_qk=einsum_dpe_typed(split_q,split_k,[Two,O,Cluster,Head,G,S],tcl.f32,compiler_hints=layout)
        pair:f32[Two,O,H,G,S].shard(O)=tcl.reshape(split_qk)
        dot0:f32[O,H,G,S].shard(O)=tcl.slice(pair,Two,0)
        dot1:f32[O,H,G,S].shard(O)=tcl.slice(pair,Two,1)
        qk:f32[O,H,G,S].shard(O)=merge(dot0,dot1)
    else:
        qk=einsum_dpe_typed(q8,k,[O,H,G,S],tcl.f32)
    scored: f32[O,H,G,S].shard(O)=_aged_scores(qk)
    new_m,new_z,new_n=_merge_attention_tile(scored,v,m,z,num,split_heads)
    return new_m,new_z,new_n

@tcl.kernel
def joined(q:bf16[O,H,G,D].shard(O),r:bf16[O,H,G,R].shard(O),bank:bf16[E,W,R].broadcast(),rows:i32[T].broadcast(),ids:i32[Pages].broadcast(),ages:i32[U].broadcast(),
        k:KVType[N,A,O,H,D].shard(O),v:KVType[N,A,O,H,D].shard(O),m:f32[O,H,G].shard(O),z:f32[O,H,G].shard(O),num:f32[O,H,G,D].shard(O),
        KVType:tcl.ElementType,mask:tcl.constexpr[bool])->bf16[O,H,G,D].shard(O):
    S=tcl.Axis(Pages.size*A.size)
    Old=tcl.Axis(S.size-U.size)
    Lines=tcl.Axis(U.size.div_exact(W.size))
    C=tcl.Axis(2)
    J=tcl.Axis(H.size.div_exact(2))
    key0:KVType[Pages,A,O,H,D].shard(O)=tcl.gather(k,ids,N,compiler_hints=tcl.compiler_hints(layout={tcl.Chip:O}))
    value0:KVType[Pages,A,O,H,D].shard(O)=tcl.gather(v,ids,N,compiler_hints=tcl.compiler_hints(layout={tcl.Chip:O}))
    key:KVType[S,O,C,J,D].shard(O)=tcl.reshape(key0)
    value:KVType[S,O,H,D].shard(O)=tcl.reshape(value0)
    wide:bf16[S,O,C,J,D].shard(O)=typecast(key,tcl.bf16)
    val:bf16[S,O,H,D].shard(O)=typecast(value,tcl.bf16)
    splitq:bf16[O,C,J,G,D].shard(O)=tcl.reshape(q)
    hint=tcl.compiler_hints(layout={tcl.Chip:O,tcl.Cluster:C})
    split:f32[O,C,J,G,S].shard(O)=einsum_dpe_typed(splitq,wide,[O,C,J,G,S],tcl.f32,compiler_hints=hint)
    dots:f32[O,H,G,S].shard(O)=tcl.reshape(split)
    mat:i32[Lines,W].broadcast()=tcl.reshape(ages)
    lead:i32[Lines].broadcast()=tcl.slice(mat,W,0)
    index:i32[Lines].broadcast()=_limit(lead,E.size-1)
    tmp:bf16[Lines,W,R].broadcast()=tcl.gather(bank,index,E)
    profile:bf16[U,R].broadcast()=tcl.reshape(tmp)
    bias=einsum_dpe_typed(r,profile,[O,H,G,U],tcl.bf16)
    if mask:
        blank:bf16[O,H,G,Old].shard(O)=tcl.full(0.)
        first:i32[Old].broadcast()=tcl.full(1024)
        offsets:i32[S].broadcast()=tcl.concat([first,ages],output_axis_at=(S,0))
        rel:bf16[O,H,G,S].shard(O)=tcl.concat([blank,bias],output_axis_at=(S,3))
        scores:f32[O,H,G,S].shard(O)=_attention_scores(dots,rel,offsets)
    else:
        early:f32[O,H,G,Old].shard(O)=tcl.slice(dots,S,0,output_axis=Old)
        late:f32[O,H,G,U].shard(O)=tcl.slice(dots,S,Old.size,output_axis=U)
        pre:f32[O,H,G,Old].shard(O)=_aged_scores(early)
        post:f32[O,H,G,U].shard(O)=_attention_scores(late,bias,ages)
        scores:f32[O,H,G,S].shard(O)=tcl.concat([pre,post],output_axis_at=(S,3))
    mx,total,weighted=_merge_attention_tile(scores,val,m,z,num,True)
    denom:f32[O,H,G,D].shard(O)=broadcast_to(total,[O,H,G,D])
    return binary_div(weighted,denom,output_type=tcl.bf16)

@tcl.kernel
def directrest(q:bf16[O,H,G,D].shard(O),r:bf16[O,H,G,R].shard(O),bank:bf16[Ex,W,R].broadcast(),rows:i32[T].broadcast(),ids:i32[Pages].broadcast(),ages:i32[U].broadcast(),
          slab_k:f8_e4[Pool,Page,O,H,D].shard(O),slab_v:f8_e4[Pool,Page,O,H,D].shard(O),sink:bf16[O,H,G].shard(O),pos:i32[T].broadcast(),tab:i32[Blocks,Sub].broadcast())->bf16[O,H,G,D].shard(O):
    P=tcl.Axis(512)
    pages:i32[P].broadcast()=tcl.reshape(tab)
    m0:f32[O,H,G].shard(O)=typecast(sink,tcl.f32)
    z0:f32[O,H,G].shard(O)=tcl.full(1.)
    c0:f32[O,H,G,D].shard(O)=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0].broadcast()=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1].broadcast()=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2].broadcast()=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3].broadcast()=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def bc64n128a3b1(q:bf16[O,H,G,D].shard(O),r:bf16[O,H,G,R].shard(O),bank:bf16[Ex,W,R].broadcast(),rows:i32[T].broadcast(),ids:i32[Pages].broadcast(),ages:i32[U].broadcast(),
          slab_k:f8_e4[Pool,Page,O,H,D].shard(O),slab_v:f8_e4[Pool,Page,O,H,D].shard(O),sink:bf16[O,H,G].shard(O),pos:i32[T].broadcast(),tab:i32[Blocks,Sub].broadcast())->bf16[O,H,G,D].shard(O):
    P=tcl.Axis(512)
    pages:i32[P].broadcast()=tcl.reshape(tab)
    m0:f32[O,H,G].shard(O)=typecast(sink,tcl.f32)
    z0:f32[O,H,G].shard(O)=tcl.full(1.)
    c0:f32[O,H,G,D].shard(O)=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0].broadcast()=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    ms:f32[O,H,G].shard(O)=lowerbc64n128a3b1(m1)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1].broadcast()=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,ms,z1,c1,tcl.f8_e4,True)
    active:f32[O,H,G].shard(O)=raisebc64n128a3b1(m2)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,active,z2,c2,tcl.f8_e4,True)
