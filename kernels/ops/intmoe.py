from __future__ import annotations

import furiosa.tcl as tcl

from route import compact,original

from fastm import batch_middle,einsum_dpe_typed,typecast

from gemv import range_factor,as_int,undo_int

from decoder_state import folded_post

from furiosa.kernels.common.tensor import broadcast_to

@tcl.kernel
def up(x:bf16[T,D],ids:i32[T,J],w:i8[E,R,D],g:bf16[E,R])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    buf:i8[Chip,T,C,Q,R,D]=tcl.gather(w,index,E)
    mat:i8[T,C,Q,R,D]=tcl.reshape(buf)
    norm:f32[T]=range_factor(x,D)
    q:i8[T,D]=as_int(x,norm)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dots:i32[T,C,Q,R]=einsum_dpe_typed(mat,q,[T,C,Q,R],tcl.i32,compiler_hints=hint)
    raw:i32[T,J,R]=tcl.reshape(dots)
    gains:bf16[T,J,R]=tcl.gather(g,ids,E)
    out:bf16[T,J,R]=undo_int(raw,norm,gains)
    return out

@tcl.kernel
def down(x:bf16[T,J,D],ids:i32[T,J],w:i8[E,R,D],g:bf16[E,R])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    buf:i8[Chip,T,C,Q,R,D]=tcl.gather(w,index,E)
    mat:i8[T,C,Q,R,D]=tcl.reshape(buf)
    norm:f32[T,J]=range_factor(x,D)
    q:i8[T,J,D]=as_int(x,norm)
    lhs:i8[T,C,Q,D]=tcl.reshape(q)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dots:i32[T,C,Q,R]=einsum_dpe_typed(mat,lhs,[T,C,Q,R],tcl.i32,compiler_hints=hint)
    raw:i32[T,J,R]=tcl.reshape(dots)
    gains:bf16[T,J,R]=tcl.gather(g,ids,E)
    out:bf16[T,J,R]=undo_int(raw,norm,gains)
    return out

@tcl.kernel
def imoe(x:bf16[T,D],gate:bf16[E,D],bias:f32[E],
         w:i8[E,R,D],gain:bf16[E,R],w2:i8[E,R,F],gain2:bf16[E,R],
         K:tcl.Axis)->bf16[T,K,R]:
    scores,route=compact(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    upper:bf16[T,K,R]=up(x,ids,w,gain)
    mid:bf16[T,K,F]=batch_middle(upper,scores,F)
    out:bf16[T,K,R]=down(mid,ids,w2,gain2)
    return out

@tcl.kernel
def iback(skip:f32[T,D],act:bf16[T,D],gate:bf16[E,D],bias:f32[E],w:i8[E,R,D],gu:bf16[E,R],
          w2:i8[E,R,F],gd:bf16[E,R],
          hm:tcl.MutTensor[tcl.bf16,[T,C,D]],wc2:f32[D,L],K:tcl.Axis)->bf16[T,D]:
    y=imoe(act,gate,bias,w,gu,w2,gd,K)
    h=folded_post(skip,y,hm,wc2)
    return h

