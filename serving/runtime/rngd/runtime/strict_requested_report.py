from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.kernels.common.logit_softcap import logit_softcap
from furiosa.kernels.common.math import log
from furiosa.kernels.common.softmax import softmax
from furiosa.kernels.common.tensor import typecast
from device_sampling import _valid_scores

@tcl.kernel
def requested_values(logits:bf16[Rows,Total],requested:i32[Requested],Real:tcl.Axis)->f32[Rows,Requested]:
    wide:f32[Rows,Total]=typecast(logits,tcl.f32)
    capped:f32[Rows,Total]=logit_softcap(wide,30.0)
    token_ids:i32[Total]=tcl.arange(Total)
    scores:f32[Rows,Total]=_valid_scores(capped,token_ids,int(Real.size))
    probs:f32[Rows,Total]=softmax(scores,[Total])
    selected:f32[Rows,Requested]=tcl.gather(probs,requested,Total)
    result:f32[Rows,Requested]=log(selected)
    return result
