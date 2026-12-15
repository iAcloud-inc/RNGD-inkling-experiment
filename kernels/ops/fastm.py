from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.kernels.common.math import binary_mul,reduce_sum

from furiosa.kernels.common.tensor import typecast,table_lookup

@tcl.tensor_operation
def einsum_dpe_typed(lhs,rhs,target_axes,output_type):
    result=tcl.operation.contract(lhs,rhs,to=target_axes)
    cast=tcl.commit.typecast(result,output_type)
    return tcl.commit.permute(cast,target_axes)

from furiosa.kernels.common.contract import einsum_dpe_table_operation

from furiosa.kernels.common.tensor import fp4_to_fp8_lookup_table

from inkling_kernels.inkling_router import router_prepacked

from batch_experts import batch_middle

from inkling_kernels.inkling_router import ordered_expert_sum

@tcl.kernel
def upstore(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def dnstore(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,J,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,C,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def store_slots(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upstore(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnstore(mid,ids,w2,gain2,1)
    return out

@tcl.kernel
def store_sum(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upstore(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnstore(mid,ids,w2,gain2,1)
    return ordered_expert_sum(out)

@tcl.kernel
def updense(act:bf16[T,G,B],
               ids:i32[T,J],w:bf16[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:bf16[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,G,B]=act
    ww:bf16[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,aa,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def dndense(act:bf16[T,J,G,B],
               ids:i32[T,J],w:bf16[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:bf16[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,J,G,B]=act
    ww:bf16[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,aa,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def dense_slots(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:bf16[E,R,G,B],gain:f32[E],w2:bf16[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=updense(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dndense(mid,ids,w2,gain2,1)
    return out

@tcl.kernel
def dense_sum(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:bf16[E,R,G,B],gain:f32[E],w2:bf16[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=updense(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dndense(mid,ids,w2,gain2,1)
    return ordered_expert_sum(out)

@tcl.kernel
def uplive(act:bf16[T,G,B],
               ids:i32[T,J],w:u8[E,R,G,P],s:f8_e4[E,R,G],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    weight:f4_e2[E,R,G,B]=tcl.transmute(w,element_type=tcl.f4_e2,output_axis=B)
    packed:f4_e2[Chip,T,C,Q,R,G,B]=tcl.gather(weight,index,E)
    scale:f8_e4[Chip,T,C,Q,R,G]=tcl.gather(s,index,E)
    lut=fp4_to_fp8_lookup_table()
    adaptive=tcl.compiler_hints(layout={tcl.Chip:Chip},population_mode=['from_output','from_input(0)'])
    sw:f8_e4[Chip,T,C,Q,R,G,B]=einsum_dpe_table_operation(packed,scale,lut,[Chip,T,C,Q,R,G,B],compiler_hints=adaptive)
    sa:bf16[T,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def dnlive(act:bf16[T,J,G,B],
               ids:i32[T,J],w:u8[E,R,G,P],s:f8_e4[E,R,G],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    weight:f4_e2[E,R,G,B]=tcl.transmute(w,element_type=tcl.f4_e2,output_axis=B)
    packed:f4_e2[Chip,T,C,Q,R,G,B]=tcl.gather(weight,index,E)
    scale:f8_e4[Chip,T,C,Q,R,G]=tcl.gather(s,index,E)
    lut=fp4_to_fp8_lookup_table()
    adaptive=tcl.compiler_hints(layout={tcl.Chip:Chip},population_mode=['from_output','from_input(0)'])
    sw:f8_e4[Chip,T,C,Q,R,G,B]=einsum_dpe_table_operation(packed,scale,lut,[Chip,T,C,Q,R,G,B],compiler_hints=adaptive)
    sa:bf16[T,J,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,C,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def live_slots(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:u8[E,R,G,P],s:f8_e4[E,R,G],gain:f32[E],w2:u8[E,R,L,P],s2:f8_e4[E,R,L],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=uplive(act,ids,w,s,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnlive(mid,ids,w2,s2,gain2,1)
    return out

@tcl.kernel
def live_sum(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:u8[E,R,G,P],s:f8_e4[E,R,G],gain:f32[E],w2:u8[E,R,L,P],s2:f8_e4[E,R,L],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=uplive(act,ids,w,s,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnlive(mid,ids,w2,s2,gain2,1)
    return ordered_expert_sum(out)

@tcl.kernel
def uporig(act:bf16[T,G,B],
               ids:i32[T,J],w:u8[E,R,G,P],s:f8_e4[E,R,G],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    weight:f4_e2[E,R,G,B]=tcl.transmute(w,element_type=tcl.f4_e2,output_axis=B)
    packed:f4_e2[Chip,T,C,Q,R,G,B]=tcl.gather(weight,index,E)
    scale:f8_e4[Chip,T,C,Q,R,G]=tcl.gather(s,index,E)
    lut=fp4_to_fp8_lookup_table()
    adaptive=tcl.compiler_hints(layout={tcl.Chip:Chip},population_mode=['from_output','from_input(0)'])
    sw:bf16[Chip,T,C,Q,R,G,B]=einsum_dpe_table_operation(packed,scale,lut,[Chip,T,C,Q,R,G,B],compiler_hints=adaptive)
    sa:bf16[T,G,B]=act
    ww:bf16[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,aa,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def dnorig(act:bf16[T,J,G,B],
               ids:i32[T,J],w:u8[E,R,G,P],s:f8_e4[E,R,G],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    weight:f4_e2[E,R,G,B]=tcl.transmute(w,element_type=tcl.f4_e2,output_axis=B)
    packed:f4_e2[Chip,T,C,Q,R,G,B]=tcl.gather(weight,index,E)
    scale:f8_e4[Chip,T,C,Q,R,G]=tcl.gather(s,index,E)
    lut=fp4_to_fp8_lookup_table()
    adaptive=tcl.compiler_hints(layout={tcl.Chip:Chip},population_mode=['from_output','from_input(0)'])
    sw:bf16[Chip,T,C,Q,R,G,B]=einsum_dpe_table_operation(packed,scale,lut,[Chip,T,C,Q,R,G,B],compiler_hints=adaptive)
    sa:bf16[T,J,G,B]=act
    ww:bf16[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,aa,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def orig_slots(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:u8[E,R,G,P],s:f8_e4[E,R,G],gain:f32[E],w2:u8[E,R,L,P],s2:f8_e4[E,R,L],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=uporig(act,ids,w,s,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnorig(mid,ids,w2,s2,gain2,1)
    return out

@tcl.kernel
def orig_sum(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:u8[E,R,G,P],s:f8_e4[E,R,G],gain:f32[E],w2:u8[E,R,L,P],s2:f8_e4[E,R,L],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=uporig(act,ids,w,s,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnorig(mid,ids,w2,s2,gain2,1)
    return ordered_expert_sum(out)

from furiosa.kernels.common.tensor import broadcast_to

@tcl.kernel
def store_flat(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    J=tcl.Axis(T.size*K.size)
    One=tcl.Axis(1)
    scores,route=router_prepacked(x,gate,bias,K)
    flat:i16[One,J]=tcl.reshape(route)
    ids:i32[One,J]=typecast(flat,tcl.i32)
    spread:bf16[T,K,D]=broadcast_to(x,[T,K,D])
    act:bf16[One,J,G,B]=tcl.reshape(spread)
    upper:bf16[One,J,R]=dnstore(act,ids,w,gain,1)
    shaped:bf16[T,K,R]=tcl.reshape(upper)
    m:bf16[T,K,F]=batch_middle(shaped,scores,F)
    mid:bf16[One,J,L,B]=tcl.reshape(m)
    lower:bf16[One,J,R]=dnstore(mid,ids,w2,gain2,1)
    slots:bf16[T,K,R]=tcl.reshape(lower)
    return ordered_expert_sum(slots)

@tcl.kernel
def dense_flat(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:bf16[E,R,G,B],gain:f32[E],w2:bf16[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    J=tcl.Axis(T.size*K.size)
    One=tcl.Axis(1)
    scores,route=router_prepacked(x,gate,bias,K)
    flat:i16[One,J]=tcl.reshape(route)
    ids:i32[One,J]=typecast(flat,tcl.i32)
    spread:bf16[T,K,D]=broadcast_to(x,[T,K,D])
    act:bf16[One,J,G,B]=tcl.reshape(spread)
    upper:bf16[One,J,R]=dndense(act,ids,w,gain,1)
    shaped:bf16[T,K,R]=tcl.reshape(upper)
    m:bf16[T,K,F]=batch_middle(shaped,scores,F)
    mid:bf16[One,J,L,B]=tcl.reshape(m)
    lower:bf16[One,J,R]=dndense(mid,ids,w2,gain2,1)
    slots:bf16[T,K,R]=tcl.reshape(lower)
    return ordered_expert_sum(slots)

@tcl.kernel
def live_flat(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:u8[E,R,G,P],s:f8_e4[E,R,G],gain:f32[E],w2:u8[E,R,L,P],s2:f8_e4[E,R,L],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    J=tcl.Axis(T.size*K.size)
    One=tcl.Axis(1)
    scores,route=router_prepacked(x,gate,bias,K)
    flat:i16[One,J]=tcl.reshape(route)
    ids:i32[One,J]=typecast(flat,tcl.i32)
    spread:bf16[T,K,D]=broadcast_to(x,[T,K,D])
    act:bf16[One,J,G,B]=tcl.reshape(spread)
    upper:bf16[One,J,R]=dnlive(act,ids,w,s,gain,1)
    shaped:bf16[T,K,R]=tcl.reshape(upper)
    m:bf16[T,K,F]=batch_middle(shaped,scores,F)
    mid:bf16[One,J,L,B]=tcl.reshape(m)
    lower:bf16[One,J,R]=dnlive(mid,ids,w2,s2,gain2,1)
    slots:bf16[T,K,R]=tcl.reshape(lower)
    return ordered_expert_sum(slots)

@tcl.kernel
def orig_flat(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:u8[E,R,G,P],s:f8_e4[E,R,G],gain:f32[E],w2:u8[E,R,L,P],s2:f8_e4[E,R,L],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    J=tcl.Axis(T.size*K.size)
    One=tcl.Axis(1)
    scores,route=router_prepacked(x,gate,bias,K)
    flat:i16[One,J]=tcl.reshape(route)
    ids:i32[One,J]=typecast(flat,tcl.i32)
    spread:bf16[T,K,D]=broadcast_to(x,[T,K,D])
    act:bf16[One,J,G,B]=tcl.reshape(spread)
    upper:bf16[One,J,R]=dnorig(act,ids,w,s,gain,1)
    shaped:bf16[T,K,R]=tcl.reshape(upper)
    m:bf16[T,K,F]=batch_middle(shaped,scores,F)
    mid:bf16[One,J,L,B]=tcl.reshape(m)
    lower:bf16[One,J,R]=dnorig(mid,ids,w2,s2,gain2,1)
    slots:bf16[T,K,R]=tcl.reshape(lower)
    return ordered_expert_sum(slots)

