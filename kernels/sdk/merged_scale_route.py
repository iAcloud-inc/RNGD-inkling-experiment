from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.kernels.common.math import binary_mul,multiply_3
from furiosa.kernels.common.tensor import typecast
from bounded_quant import inverse_normal
from inkling_kernels.inkling_nvfp4_activation import (absolute_error,block_absmax,choose,pairwise_sum16,row_scales_rne,scale_for_limit,subtract)
from inkling_kernels.inkling_router import router_prepacked
from inkling_tile import tree_grid_values
from quant_split import finish_quant

@tcl.tensor_operation
def _max_groups(blocks,axis):
    return tcl.operation.reduce(blocks,axes=[axis],op=tcl.Maxf)

@tcl.kernel
def merged_prepare(x:bf16[T,D],G:tcl.Axis,B:tcl.Axis)->(f32[T,G],f32[T,G],f32[T,G],f32[T,G],f32[T]):
    Pair=tcl.Axis(2)
    Joined=tcl.Axis(int(G.size)*2)
    v:bf16[T,G,B]=tcl.reshape(x)
    block:f32[T,G]=block_absmax(v,[B])
    maximum:f32[T]=_max_groups(block,G)
    encoder,_=row_scales_rne(maximum)
    pref4:f32[T]=binary_mul(encoder,0.25)
    pref6:f32[T]=binary_mul(encoder,1.0/6.0)
    four:f8_e4[T,G]=scale_for_limit(block,pref4)
    six:f8_e4[T,G]=scale_for_limit(block,pref6)
    s4:f32[T,G]=typecast(four,tcl.f32)
    s6:f32[T,G]=typecast(six,tcl.f32)
    both:f32[T,Pair,G]=tcl.concat([s4,s6],output_axis_at=(Pair,1))
    flat:f32[T,Joined]=tcl.reshape(both)
    inverse:f32[T,Joined]=inverse_normal(flat,maximum)
    split:f32[T,Pair,G]=tcl.reshape(inverse)
    i4:f32[T,G]=tcl.slice(split,Pair,0)
    i6:f32[T,G]=tcl.slice(split,Pair,1)
    return s4,i4,s6,i6,maximum

@tcl.kernel
def merged_finish(x:bf16[T,D],s4:f32[T,G],i4:f32[T,G],s6:f32[T,G],i6:f32[T,G],m:f32[T],B:tcl.Axis)->(f8_e4[T,G,B],f8_e4[T,G]):
    Pair=tcl.Axis(2)
    Rows=tcl.Axis(int(T.size)*2)
    v:bf16[T,G,B]=tcl.reshape(x)
    coeffs:f32[T,Pair,G]=tcl.concat([i4,i6],output_axis_at=(Pair,1))
    scales:f32[T,Pair,G]=tcl.concat([s4,s6],output_axis_at=(Pair,1))
    outer:f32[T]=binary_mul(m,1.0/1536.0)
    scaled:f32[T,Pair,G,B]=binary_mul(v,coeffs)
    flat:f32[Rows,G,B]=tcl.reshape(scaled)
    rounded:f32[Rows,G,B]=tree_grid_values(flat,False)
    qs:f32[T,Pair,G,B]=tcl.reshape(rounded)
    restored:f32[T,Pair,G,B]=multiply_3(qs,scales,outer)
    errors:f32[T,Pair,G,B]=absolute_error(restored,v)
    flat_errors:f32[Rows,G,B]=tcl.reshape(errors)
    loss:f32[Rows,G]=pairwise_sum16(flat_errors)
    split_loss:f32[T,Pair,G]=tcl.reshape(loss)
    four:f32[T,G]=tcl.slice(split_loss,Pair,0)
    six:f32[T,G]=tcl.slice(split_loss,Pair,1)
    diff:f32[T,G]=subtract(four,six)
    q4:f32[T,G,B]=tcl.slice(qs,Pair,0)
    q6:f32[T,G,B]=tcl.slice(qs,Pair,1)
    values:f8_e4[T,G,B]=choose(q4,q6,diff,tcl.f8_e4)
    sizes:f8_e4[T,G]=choose(s4,s6,diff,tcl.f8_e4)
    return values,sizes

@tcl.kernel
def merged_route(x:bf16[T,D],w:bf16[C,E,U],bias:f32[E],K:tcl.Axis,G:tcl.Axis,B:tcl.Axis,joint:tcl.constexpr[bool])->(f32[T,K],i32[K],f8_e4[T,G,B],f8_e4[T,G],f32[T]):
    scores,ids=router_prepacked(x,w,bias,K)
    flat:i16[K]=tcl.reshape(ids)
    route:i32[K]=typecast(flat,tcl.i32)
    s4,i4,s6,i6,maximum=merged_prepare(x,G,B)
    if joint:
        vals,scale=merged_finish(x,s4,i4,s6,i6,maximum,B)
    else:
        vals,scale=finish_quant(x,s4,i4,s6,i6,maximum,B)
    return scores,route,vals,scale,maximum
