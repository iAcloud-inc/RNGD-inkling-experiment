from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.tcl import core

from gatherop import grid_count,token_id

from fastm import typecast,table_lookup,ordered_expert_sum

from mxlocal import mx_quantize,block_scale_from_u8,fine_grained_fp8_einsum_ve,mx_swiglu_and_gamma

@tcl.kernel
def local(x:bf16[J,P,G,B],which:i32[J],w:f8_e4[E,R,G,B],e:u8[E,R,G])->bf16[J,P,R]:
    q,qs=mx_quantize(x,B)
    bank:f8_e4[J,R,G,B]=tcl.gather(w,which,E)
    exponent_bytes:u8[J,R,G]=tcl.gather(e,which,E)
    exponents:i8[J,R,G]=tcl.transmute(exponent_bytes,element_type=tcl.i8)
    scale32:f32[J,R,G]=block_scale_from_u8(exponents)
    scale:bf16[J,R,G]=typecast(scale32,tcl.bf16)
    y:bf16[J,P,R]=fine_grained_fp8_einsum_ve(bank,q,qs,scale,[J,P,R,G],[G])
    return y

@tcl.kernel
def mxgroup(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],
    w13:f8_e4[E,F2,Do,B],e13:u8[E,F2,Do],w2:f8_e4[E,D,Fo,B],e2:u8[E,D,Fo],
    J:tcl.Axis,F:tcl.Axis)->bf16[T,D]:
    Slot=tcl.Axis(T.size*K.size)
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    Pair=tcl.Axis(2)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,D]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        lookup:i16[J,P]=typecast(cols,tcl.i16)
        factor:f32[J,P]=table_lookup(lookup,gain)
        xblocks:bf16[J,P,Do,B]=tcl.reshape(rows)
        upper:bf16[J,P,F2]=local(xblocks,selected,w13,e13)
        paired:bf16[J,P,F,Pair]=tcl.reshape(upper)
        gate:bf16[J,P,F]=tcl.slice(paired,Pair,0)
        up:bf16[J,P,F]=tcl.slice(paired,Pair,1)
        m:bf16[J,P,F]=mx_swiglu_and_gamma(gate,up,factor)
        hidden:bf16[J,P,Fo,B]=tcl.reshape(m)
        lower:bf16[J,P,D]=local(hidden,selected,w2,e2)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,D]=tcl.reshape(result)
    chosen:bf16[T,K,D]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

@tcl.kernel
def mxcarry(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],
    w13:f8_e4[E,F2,Do,B],e13:u8[E,F2,Do],w2:f8_e4[E,D,Fo,B],e2:u8[E,D,Fo],
    J:tcl.Axis,F:tcl.Axis)->bf16[T,D]:
    Slot=tcl.Axis(T.size*K.size)
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    Pair=tcl.Axis(2)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    address:i16[Block,J,P]=typecast(slots,tcl.i16)
    factors:f32[Block,J,P]=table_lookup(address,gain)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,D]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.index_read(factors,n,axis=Block)
        xblocks:bf16[J,P,Do,B]=tcl.reshape(rows)
        upper:bf16[J,P,F2]=local(xblocks,selected,w13,e13)
        paired:bf16[J,P,F,Pair]=tcl.reshape(upper)
        gate:bf16[J,P,F]=tcl.slice(paired,Pair,0)
        up:bf16[J,P,F]=tcl.slice(paired,Pair,1)
        m:bf16[J,P,F]=mx_swiglu_and_gamma(gate,up,factor)
        hidden:bf16[J,P,Fo,B]=tcl.reshape(m)
        lower:bf16[J,P,D]=local(hidden,selected,w2,e2)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,D]=tcl.reshape(result)
    chosen:bf16[T,K,D]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

