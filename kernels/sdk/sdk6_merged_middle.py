from __future__ import annotations
import furiosa.tcl as tcl
from batch_experts import batch_middle
from merged_scale_route import merged_prepare
from quant_split import finish_quant

@tcl.kernel
def merged_middle(packed:bf16[T,K,R],scores:f32[T,K],F:tcl.Axis,G:tcl.Axis,B:tcl.Axis)->(bf16[K,F],f32[K,G],f32[K,G],f32[K,G],f32[K,G],f32[K]):
    activated = batch_middle(packed,scores,F)
    rows:bf16[K,F] = tcl.reshape(activated)
    s4,i4,s6,i6,maximum = merged_prepare(rows,G,B)
    return rows,s4,i4,s6,i6,maximum

@tcl.kernel
def merged_middle_finish(packed:bf16[T,K,R],scores:f32[T,K],F:tcl.Axis,G:tcl.Axis,B:tcl.Axis)->(f8_e4[K,G,B],f8_e4[K,G],f32[K]):
    rows,s4,i4,s6,i6,maximum = merged_middle(packed,scores,F,G,B)
    values,scale = finish_quant(rows,s4,i4,s6,i6,maximum,B)
    return values,scale,maximum
