from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.kernels.common.math import binary_mul
from furiosa.kernels.common.tensor import table_lookup,typecast
from quant_table import _INV_PRODUCT_BITS,_shift_with_overflow
from inkling_kernels.inkling_nvfp4_activation import (
    block_absmax,row_scales_rne,scale_for_limit,inverse_row_prefix,inverse_scale_tail,
    inverse_table_index,exponent_delta,inverse_delta,select_zero_inverse)
from quant_split import finish_quant
from inkling_kernels.inkling_router import router_prepacked
from batch_experts import batch_middle

@tcl.kernel
def inverse_normal(scale:f32[T,G],maximum:f32[T])->f32[T,G]:


    Table=tcl.Axis(1024)
    lut:i32[Table]=tcl.vector(_INV_PRODUCT_BITS)
    rb:i32[T]=tcl.transmute(maximum,element_type=tcl.i32)
    sb:i32[T,G]=tcl.transmute(scale,element_type=tcl.i32)
    prefix:i32[T]=inverse_row_prefix(rb)
    tail:i32[T,G]=inverse_scale_tail(sb)
    index:i32[T,G]=inverse_table_index(prefix,tail,[T,G])
    idx:i16[T,G]=typecast(index,tcl.i16)
    rd:i32[T]=exponent_delta(rb)
    sd:i32[T,G]=exponent_delta(sb)
    delta:i32[T,G]=inverse_delta(rd,sd)
    base:i32[T,G]=table_lookup(idx,lut)
    bits:i32[T,G]=_shift_with_overflow(base,delta)
    value:f32[T,G]=tcl.transmute(bits,element_type=tcl.f32)
    result:f32[T,G]=select_zero_inverse(scale,value)
    return result

@tcl.kernel
def bounded_scale(block:f32[T,G],maximum:f32[T],encoder:f32[T],inv:tcl.constexpr[float])->(f32[T,G],f32[T,G]):
    pref:f32[T]=binary_mul(encoder,inv)
    sc:f8_e4[T,G]=scale_for_limit(block,pref)
    scale:f32[T,G]=typecast(sc,tcl.f32)
    return scale,inverse_normal(scale,maximum)

@tcl.kernel
def bounded_prepare(x:bf16[T,D],G:tcl.Axis,B:tcl.Axis)->(f32[T,G],f32[T,G],f32[T,G],f32[T,G],f32[T]):
    v:bf16[T,G,B]=tcl.reshape(x)
    block:f32[T,G]=block_absmax(v,[B])
    maximum:f32[T]=block_absmax(v,[G,B])
    encoder,_=row_scales_rne(maximum)
    s4,i4=bounded_scale(block,maximum,encoder,0.25)
    s6,i6=bounded_scale(block,maximum,encoder,1.0/6.0)
    return s4,i4,s6,i6,maximum

@tcl.kernel
def bounded_route(x:bf16[T,D],w:bf16[C,E,U],bias:f32[E],K:tcl.Axis,G:tcl.Axis,B:tcl.Axis)->(f32[T,K],i32[K],f8_e4[T,G,B],f8_e4[T,G],f32[T]):
    scores,ids=router_prepacked(x,w,bias,K)
    flat:i16[K]=tcl.reshape(ids)
    route:i32[K]=typecast(flat,tcl.i32)
    s4,i4,s6,i6,maximum=bounded_prepare(x,G,B)
    vals,scale=finish_quant(x,s4,i4,s6,i6,maximum,B)
    return scores,route,vals,scale,maximum

@tcl.kernel
def bounded_middle(packed:bf16[T,K,R],scores:f32[T,K],F:tcl.Axis,G:tcl.Axis,B:tcl.Axis)->(bf16[K,F],f32[K,G],f32[K,G],f32[K,G],f32[K,G],f32[K]):
    activated=batch_middle(packed,scores,F)
    rows:bf16[K,F]=tcl.reshape(activated)
    s4,i4,s6,i6,m=bounded_prepare(rows,G,B)
    return rows,s4,i4,s6,i6,m
