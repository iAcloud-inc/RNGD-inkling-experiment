from __future__ import annotations
from fastm import (tcl,upstore,dnstore,einsum_dpe_typed,ordered_expert_sum,typecast,table_lookup,
                   batch_middle,binary_mul,reduce_sum)
from route import compact,original
from furiosa.kernels.common.tensor import broadcast_to
@tcl.tensor_operation
def small(x,hi):
    diff=tcl.operation.subf(x,hi)
    val=tcl.operation.mulf(diff,128.)
    clipped=tcl.operation.maxf(tcl.operation.minf(val,448.),-448.)
    return tcl.commit.typecast(clipped,tcl.f8_e4)
@tcl.tensor_operation
def merge(hi,lo):
    return tcl.operation.addf(hi,tcl.operation.mulf(lo,0.0078125))

@tcl.kernel
def upreduce(act:bf16[T,G,B],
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
    Two=tcl.Axis(2)
    hi:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    lo:f8_e4[T,Outer,Inner]=small(aa,hi)
    inp:f8_e4[T,Outer,Two,Inner]=tcl.concat([hi,lo],output_axis_at=(Two,2))
    raw:f32[T,C,Q,R,Outer,Two]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer,Two],tcl.f32,compiler_hints=hint)
    h:f32[T,C,Q,R,Outer]=tcl.slice(raw,Two,0)
    l:f32[T,C,Q,R,Outer]=tcl.slice(raw,Two,1)
    dots:f32[T,C,Q,R,Outer]=merge(h,l)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result


@tcl.kernel
def dnreduce(act:bf16[T,J,G,B],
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
    Two=tcl.Axis(2)
    hi:f8_e4[T,C,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    lo:f8_e4[T,C,Q,Outer,Inner]=small(aa,hi)
    inp:f8_e4[T,C,Q,Outer,Two,Inner]=tcl.concat([hi,lo],output_axis_at=(Two,4))
    raw:f32[T,C,Q,R,Outer,Two]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer,Two],tcl.f32,compiler_hints=hint)
    h:f32[T,C,Q,R,Outer]=tcl.slice(raw,Two,0)
    l:f32[T,C,Q,R,Outer]=tcl.slice(raw,Two,1)
    dots:f32[T,C,Q,R,Outer]=merge(h,l)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[T,J]=typecast(ids,tcl.i16)
    outer:f32[T,J]=table_lookup(idx,gain)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result



@tcl.kernel
def fixua(x:bf16[T,D],gate:bf16[E,D],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=compact(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upreduce(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnstore(mid,ids,w2,gain2,1)
    return out


@tcl.kernel
def fixda(x:bf16[T,D],gate:bf16[E,D],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=compact(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upstore(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnreduce(mid,ids,w2,gain2,1)
    return out


@tcl.kernel
def fixba(x:bf16[T,D],gate:bf16[E,D],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=compact(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upreduce(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnreduce(mid,ids,w2,gain2,1)
    return out


@tcl.kernel
def fixup(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=original(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upreduce(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnstore(mid,ids,w2,gain2,1)
    return out


@tcl.kernel
def fixdp(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=original(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upstore(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnreduce(mid,ids,w2,gain2,1)
    return out


@tcl.kernel
def fixbp(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,K,R]:
    scores,route=original(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upreduce(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnreduce(mid,ids,w2,gain2,1)
    return out


@tcl.kernel
def fixufp(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    J=tcl.Axis(T.size*K.size)
    One=tcl.Axis(1)
    scores,route=original(x,gate,bias,K)
    flat:i16[One,J]=tcl.reshape(route)
    ids:i32[One,J]=typecast(flat,tcl.i32)
    spread:bf16[T,K,D]=broadcast_to(x,[T,K,D])
    act:bf16[One,J,G,B]=tcl.reshape(spread)
    upper:bf16[One,J,R]=dnreduce(act,ids,w,gain,1)
    shaped:bf16[T,K,R]=tcl.reshape(upper)
    m:bf16[T,K,F]=batch_middle(shaped,scores,F)
    mid:bf16[One,J,L,B]=tcl.reshape(m)
    lower:bf16[One,J,R]=dnstore(mid,ids,w2,gain2,1)
    slots:bf16[T,K,R]=tcl.reshape(lower)
    return ordered_expert_sum(slots)


@tcl.kernel
def fixdfp(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    J=tcl.Axis(T.size*K.size)
    One=tcl.Axis(1)
    scores,route=original(x,gate,bias,K)
    flat:i16[One,J]=tcl.reshape(route)
    ids:i32[One,J]=typecast(flat,tcl.i32)
    spread:bf16[T,K,D]=broadcast_to(x,[T,K,D])
    act:bf16[One,J,G,B]=tcl.reshape(spread)
    upper:bf16[One,J,R]=dnstore(act,ids,w,gain,1)
    shaped:bf16[T,K,R]=tcl.reshape(upper)
    m:bf16[T,K,F]=batch_middle(shaped,scores,F)
    mid:bf16[One,J,L,B]=tcl.reshape(m)
    lower:bf16[One,J,R]=dnreduce(mid,ids,w2,gain2,1)
    slots:bf16[T,K,R]=tcl.reshape(lower)
    return ordered_expert_sum(slots)


@tcl.kernel
def fixbfp(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    J=tcl.Axis(T.size*K.size)
    One=tcl.Axis(1)
    scores,route=original(x,gate,bias,K)
    flat:i16[One,J]=tcl.reshape(route)
    ids:i32[One,J]=typecast(flat,tcl.i32)
    spread:bf16[T,K,D]=broadcast_to(x,[T,K,D])
    act:bf16[One,J,G,B]=tcl.reshape(spread)
    upper:bf16[One,J,R]=dnreduce(act,ids,w,gain,1)
    shaped:bf16[T,K,R]=tcl.reshape(upper)
    m:bf16[T,K,F]=batch_middle(shaped,scores,F)
    mid:bf16[One,J,L,B]=tcl.reshape(m)
    lower:bf16[One,J,R]=dnreduce(mid,ids,w2,gain2,1)
    slots:bf16[T,K,R]=tcl.reshape(lower)
    return ordered_expert_sum(slots)

