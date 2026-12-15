from __future__ import annotations

import furiosa.tcl as tcl

from fastm import dnstore,ordered_expert_sum,broadcast_to,typecast,batch_middle

from route import compact,original

@tcl.kernel
def duelfa(x:bf16[T,D],gate:bf16[E,D],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    J=tcl.Axis(T.size*K.size)
    One=tcl.Axis(1)
    scores,route=compact(x,gate,bias,K)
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
def duelfp(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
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
    lower:bf16[One,J,R]=dnstore(mid,ids,w2,gain2,1)
    slots:bf16[T,K,R]=tcl.reshape(lower)
    return ordered_expert_sum(slots)

