from __future__ import annotations

from phaseg import tcl,recover_tile,typecast

from lastg import joined

from phaseg import _quant,small,merge,_aged_scores,einsum_dpe_typed

from paged_attention import reduce_max,elementwise_max,elementwise_exp_diff,reduce_sum

from furiosa.kernels.common.math import binary_add

@tcl.kernel
def initial(masked: f32[H,G,S], values: bf16[S,H,D], max_state: f32[H,G], sum_state: f32[H,G],
    val_state: f32[H,G,D],
    split_heads: tcl.constexpr[bool],
) -> (f32[H,G], f32[H,G], f32[H,G,D]):
    current_max: f32[H,G] = reduce_max(masked, [S], output_type=tcl.f32)
    new_max: f32[H,G] = elementwise_max(max_state, current_max, output_type=tcl.f32)
    decay: f32[H,G] = elementwise_exp_diff(max_state, new_max, output_type=tcl.f32)
    exp: f32[H,G,S] = elementwise_exp_diff(masked, new_max, output_type=tcl.f32)
    current_sum: f32[H,G] = reduce_sum(exp, [S], output_type=tcl.f32)
    new_sum: f32[H,G] = binary_add(current_sum, decay, output_type=tcl.f32)

    exp_bf16: bf16[H,G,S] = typecast(exp, tcl.bf16)
    if split_heads:
        Cluster = tcl.Axis(2)
        Head = tcl.Axis(H.size.div_exact(2))
        probs: bf16[Cluster,Head,G,S] = tcl.reshape(exp_bf16)
        split_value: bf16[S,Cluster,Head,D] = tcl.reshape(values)
        layout = tcl.context(layout={tcl.Cluster: Cluster})
        split_weighted = einsum_dpe_typed(probs, split_value, [Cluster,Head,G,D], tcl.f32, compiler_hints=layout)
        weighted: f32[H,G,D] = tcl.reshape(split_weighted)
    else:
        weighted = einsum_dpe_typed(exp_bf16, values, [H,G,D], tcl.f32)
    return new_max,new_sum,weighted

@tcl.kernel
def first_tile(q: bf16[H,G,D],ids: i32[P],keys: KVType[N,A,H,D],values: KVType[N,A,H,D],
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
    new_m,new_z,new_n=initial(scored,v,m,z,num,split_heads)
    return new_m,new_z,new_n

@tcl.kernel
def directseven(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(64)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(64)
    p1:i32[Tiles1]=tcl.slice(pages,P,64,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(64)
    p2:i32[Tiles2]=tcl.slice(pages,P,128,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,192,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    Tiles4=tcl.Axis(64)
    p4:i32[Tiles4]=tcl.slice(pages,P,256,output_axis=Tiles4)
    m5,z5,c5=recover_tile(q,p4,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)
    Tiles5=tcl.Axis(64)
    p5:i32[Tiles5]=tcl.slice(pages,P,320,output_axis=Tiles5)
    m6,z6,c6=recover_tile(q,p5,slab_k,slab_v,m5,z5,c5,tcl.f8_e4,True)
    Tiles6=tcl.Axis(64)
    p6:i32[Tiles6]=tcl.slice(pages,P,384,output_axis=Tiles6)
    m7,z7,c7=recover_tile(q,p6,slab_k,slab_v,m6,z6,c6,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m7,z7,c7,tcl.f8_e4,True)

@tcl.kernel
def directfour(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(112)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(112)
    p1:i32[Tiles1]=tcl.slice(pages,P,112,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(112)
    p2:i32[Tiles2]=tcl.slice(pages,P,224,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(112)
    p3:i32[Tiles3]=tcl.slice(pages,P,336,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def directrest(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(128)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(128)
    p1:i32[Tiles1]=tcl.slice(pages,P,128,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,256,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    Tiles3=tcl.Axis(64)
    p3:i32[Tiles3]=tcl.slice(pages,P,384,output_axis=Tiles3)
    m4,z4,c4=recover_tile(q,p3,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m4,z4,c4,tcl.f8_e4,True)

@tcl.kernel
def directthree(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(160)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(160)
    p1:i32[Tiles1]=tcl.slice(pages,P,160,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    Tiles2=tcl.Axis(128)
    p2:i32[Tiles2]=tcl.slice(pages,P,320,output_axis=Tiles2)
    m3,z3,c3=recover_tile(q,p2,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m3,z3,c3,tcl.f8_e4,True)

@tcl.kernel
def directhalf(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(224)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    Tiles1=tcl.Axis(224)
    p1:i32[Tiles1]=tcl.slice(pages,P,224,output_axis=Tiles1)
    m2,z2,c2=recover_tile(q,p1,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m2,z2,c2,tcl.f8_e4,True)

@tcl.kernel
def directone(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[Ex,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
          slab_k:f8_e4[Pool,Page,H,D],slab_v:f8_e4[Pool,Page,H,D],sink:bf16[H,G],pos:i32[T],tab:i32[Blocks,Sub])->bf16[H,G,D]:
    P=tcl.Axis(512)
    pages:i32[P]=tcl.reshape(tab)
    m0:f32[H,G]=typecast(sink,tcl.f32)
    z0:f32[H,G]=tcl.full(1.)
    c0:f32[H,G,D]=tcl.full(0.)
    Tiles0=tcl.Axis(448)
    p0:i32[Tiles0]=tcl.slice(pages,P,0,output_axis=Tiles0)
    m1,z1,c1=first_tile(q,p0,slab_k,slab_v,m0,z0,c0,tcl.f8_e4,True)
    return joined(q,r,bank,rows,ids,ages,slab_k,slab_v,m1,z1,c1,tcl.f8_e4,True)

