from __future__ import annotations
import furiosa.tcl as tcl
from batch_experts import batch_middle
from quant_table import prepare_table_quant

@tcl.kernel
def middle_prepare(packed: bf16[T,K,R], scores: f32[T,K], F:tcl.Axis, G:tcl.Axis, B:tcl.Axis) -> (bf16[K,F],f32[K,G],f32[K,G],f32[K,G],f32[K,G],f32[K]):
    activated = batch_middle(packed,scores,F)
    rows: bf16[K,F] = tcl.reshape(activated)
    s4,i4,s6,i6,m = prepare_table_quant(rows,G,B)
    return rows,s4,i4,s6,i6,m
