from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.tcl import core

from furiosa.kernels.common.tensor import broadcast_to

from furiosa.kernels.common.math import binary_div

from fastg import _spans, _token_positions, _ages, aligned_packed_with_ages

from aged_page_decode import old_tile

@core.imperative
def _origin(start:tcl.i32[M])->tcl.i32[M]:
    bases:tcl.i32[M]=core.scratchpad()
    for i in range(M):
        x:tcl.i32=start[i]
        bases[i]=x*4096
    return bases

@tcl.kernel
def endplan(position:i32[T],table:i32[C,P],
        Old:tcl.Axis,New:tcl.Axis,OldPages:tcl.Axis,NewPages:tcl.Axis,S:tcl.Axis,
        extra:tcl.constexpr[int])->(i32[OldPages],i32[NewPages],i32[S]):
    count,offset,rest,start,tail=core.call(_spans,position,Step=4096,Block=16384,Ratio=4)
    origin_pos:tcl.Tensor[tcl.i32,[]]=tcl.reshape(start)
    pos:tcl.Tensor[tcl.i32,[]]=tcl.reshape(position)
    off:tcl.Tensor[tcl.i32,[]]=tcl.reshape(offset)
    bases=core.call(_origin,start)
    base:tcl.Tensor[tcl.i32,[]]=tcl.reshape(bases)
    ords:i32[S]=tcl.arange(S)
    tokens:i32[S]=_token_positions(base,ords)
    ages:i32[S]=_ages(pos,tokens)
    if extra>0:
        prev_idx:i32[Old]=tcl.arange(Old)
        first:i32[Old]=_token_positions(off,prev_idx)
        previous:i32[Old,P]=tcl.gather(table,first,C)
        rows:i32[OldPages]=tcl.reshape(previous)
    else:
        rows:i32[OldPages]=tcl.reshape(position)
    idx:i32[New]=tcl.arange(New)
    final:i32[New]=_token_positions(origin_pos,idx)
    recent:i32[New,P]=tcl.gather(table,final,C)
    ids:i32[NewPages]=tcl.reshape(recent)
    return rows,ids,ages

@tcl.kernel
def endatt(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[E,W,R],
        rows:i32[OldPages],ids:i32[NewPages],ages:i32[S],
        k:KVType[N,A,H,D],v:KVType[N,A,H,D],m0:f32[H,G],z0:f32[H,G],num0:f32[H,G,D],
        KVType:tcl.ElementType,extra:tcl.constexpr[int])->bf16[H,G,D]:
    if extra>0:
        m,z,num=old_tile(q,rows,k,v,m0,z0,num0,KVType,True)
    else:
        m=m0
        z=z0
        num=num0
    key0:KVType[NewPages,A,H,D]=tcl.gather(k,ids,N)
    value0:KVType[NewPages,A,H,D]=tcl.gather(v,ids,N)
    key:KVType[S,H,D]=tcl.reshape(key0)
    value:KVType[S,H,D]=tcl.reshape(value0)
    mx,total,weighted=aligned_packed_with_ages(q,r,bank,ages,key,value,m,z,num,KVType,True)
    denom:f32[H,G,D]=broadcast_to(total,[H,G,D])
    return binary_div(weighted,denom,output_type=tcl.bf16)

