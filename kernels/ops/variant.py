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

from inkling_kernels.inkling_router import _route_logits,binary_add,sigmoid,_maximum,_difference,_smallest_hit,_id_difference,_exclude,_select_logit

from furiosa.kernels.common.math import binary_div

@tcl.kernel
def compact(x:bf16[T,D],g:bf16[E,D],b:f32[E],K:tcl.Axis)->(f32[T,K],i16[T,K]):
    logits:f32[T,E]=einsum_dpe_typed(x,g,[T,E],tcl.f32)
    scores,ids=_route_logits(logits,b,K)
    return scores,ids

@tcl.kernel
def simple(x:bf16[T,D],g:bf16[E,D],b:f32[E],K:tcl.Axis)->(f32[T,K],i16[T,K]):
    logits:f32[T,E]=einsum_dpe_typed(x,g,[T,E],tcl.f32)
    prob:f32[T,E]=sigmoid(logits)
    ranked:f32[T,E]=binary_add(prob,b)
    ids:i32[E]=tcl.arange(E)
    slots=[]
    chosen=[]
    for _ in range(8):
        best:f32[T]=_maximum(ranked,E)
        delta:f32[T,E]=_difference(ranked,best)
        hit:i32[T]=_smallest_hit(delta,ids,E,E.size)
        idx:i32[T,E]=_id_difference(ids,hit)
        value:f32[T]=_select_logit(prob,idx,E)
        remaining:f32[T,E]=_exclude(ranked,idx)
        ranked=remaining
        chosen.append(value)
        slots.append(hit)
    values:f32[T,K]=tcl.concat(chosen,output_axis_at=(K,1))
    routes:i32[T,K]=tcl.concat(slots,output_axis_at=(K,1))
    total:f32[T]=reduce_sum(values,[K])
    normal:f32[T,K]=binary_div(values,total,output_type=tcl.f32)
    score:f32[T,K]=binary_mul(normal,8.)
    return score,typecast(routes,tcl.i16)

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
def upnone(act:bf16[T,G,B],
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
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def dnnone(act:bf16[T,J,G,B],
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
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def uprow(act:bf16[T,G,B],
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
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[R]},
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
def dnrow(act:bf16[T,J,G,B],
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
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[R]},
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
def uppart(act:bf16[T,G,B],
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
    hint=tcl.compiler_hints(layout={tcl.Partitioning:[C,Q]},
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
def dnpart(act:bf16[T,J,G,B],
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
    hint=tcl.compiler_hints(layout={tcl.Partitioning:[C,Q]},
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
def upboth(act:bf16[T,G,B],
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
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q,R]},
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
def dnboth(act:bf16[T,J,G,B],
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
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q,R]},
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
def upnob(act:bf16[T,G,B],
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
                     heuristic_hint={'broadcast_missing_partitioning_slots':False})
    inp:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def dnnob(act:bf16[T,J,G,B],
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
                     heuristic_hint={'broadcast_missing_partitioning_slots':False})
    inp:f8_e4[T,C,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def upco(act:bf16[T,G,B],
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
    hint=tcl.compiler_hints(layout={tcl.Cluster:C},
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
def dnco(act:bf16[T,J,G,B],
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
    hint=tcl.compiler_hints(layout={tcl.Cluster:C},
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
def upwcluster(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size)
    U=tcl.Axis(R.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,G,B]=act
    ww:f8_e4[T,Q,C,U,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,Q,C,U,Outer]=einsum_dpe_typed(ww,inp,[T,Q,C,U,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,Q,C,U]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def dnwcluster(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size)
    U=tcl.Axis(R.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,J,G,B]=act
    ww:f8_e4[T,Q,C,U,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,Q,C,U,Outer]=einsum_dpe_typed(ww,inp,[T,Q,C,U,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,Q,C,U]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.kernel
def store1r(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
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
def store3r(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upstore(act,ids,w,gain,3)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnstore(mid,ids,w2,gain2,3)
    return out

@tcl.kernel
def store9r(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upstore(act,ids,w,gain,9)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnstore(mid,ids,w2,gain2,9)
    return out

@tcl.kernel
def store1s(x:bf16[T,D],gate:bf16[E,D],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=simple(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upstore(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnstore(mid,ids,w2,gain2,1)
    return out

@tcl.kernel
def store1c(x:bf16[T,D],gate:bf16[E,D],bias:f32[E],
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
def none1r(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upnone(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnnone(mid,ids,w2,gain2,1)
    return out

@tcl.kernel
def row1r(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=uprow(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnrow(mid,ids,w2,gain2,1)
    return out

@tcl.kernel
def part1r(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=uppart(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnpart(mid,ids,w2,gain2,1)
    return out

@tcl.kernel
def both1r(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upboth(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnboth(mid,ids,w2,gain2,1)
    return out

@tcl.kernel
def nob1r(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upnob(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnnob(mid,ids,w2,gain2,1)
    return out

@tcl.kernel
def co1r(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upco(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnco(mid,ids,w2,gain2,1)
    return out

@tcl.kernel
def wcluster1r(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=router_prepacked(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upwcluster(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnwcluster(mid,ids,w2,gain2,1)
    return out

