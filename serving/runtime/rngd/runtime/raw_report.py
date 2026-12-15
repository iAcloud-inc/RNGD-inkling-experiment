from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.kernels.common.logit_softcap import logit_softcap
from furiosa.kernels.common.math import log
from furiosa.kernels.common.naive.argmax import _reduce_max_f, _subf
from furiosa.kernels.common.ops import subi_sat
from furiosa.kernels.common.softmax import softmax
from furiosa.kernels.common.tensor import typecast

from device_sampling import _selected_probability, _valid_scores, compact_logprobs


@tcl.tensor_operation
def _count_at_or_above(difference, axis):
    return tcl.operation.reduce(tcl.operation.where(difference >= 0.0, 1, 0), axes=[axis], op=tcl.Addi)


@tcl.kernel
def raw_logprob_report(logits: bf16[Rows,Total], chosen: i32[Rows], Real: tcl.Axis, Report: tcl.Axis
                       ) -> (i32[Rows,Report], f32[Rows,Report], i32[Rows]):
    wide: f32[Rows,Total] = typecast(logits, tcl.f32)
    capped: f32[Rows,Total] = logit_softcap(wide, 30.0)
    token_ids: i32[Total] = tcl.arange(Total)
    scores: f32[Rows,Total] = _valid_scores(capped, token_ids, int(Real.size))
    probs: f32[Rows,Total] = softmax(scores, [Total])
    delta: i32[Rows,Total] = subi_sat(token_ids, chosen)
    selected: f32[Rows,Total] = _selected_probability(probs, delta)
    picked: f32[Rows] = _reduce_max_f(selected, [Total])
    chosen_log: f32[Rows] = log(picked)
    full_log: f32[Rows,Total] = log(probs)
    differences: f32[Rows,Total] = _subf(full_log, chosen_log)
    ranks: i32[Rows] = _count_at_or_above(differences, Total)
    if int(Report.size) == 1:
        ids: i32[Rows,Report] = tcl.reshape(chosen)
        values: f32[Rows,Report] = tcl.reshape(chosen_log)
    else:
        ids, values = compact_logprobs(probs, chosen, Report)
    return ids, values, ranks
