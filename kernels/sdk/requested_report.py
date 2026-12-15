"""Gather chosen and explicitly requested raw log probabilities on RNGD."""
from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.kernels.common.logit_softcap import logit_softcap
from furiosa.kernels.common.math import log
from furiosa.kernels.common.naive.argmax import _reduce_max_f, _subf
from furiosa.kernels.common.ops import subi_sat
from furiosa.kernels.common.softmax import softmax
from furiosa.kernels.common.tensor import typecast
from device_sampling import _selected_probability, _valid_scores
from raw_report import _count_at_or_above


@tcl.kernel
def gather_requested(logits: bf16[Rows, Total], chosen: i32[Rows], requested: i32[Requested],
                     Real: tcl.Axis) -> (f32[Rows], f32[Rows, Requested], i32[Rows]):
    wide: f32[Rows, Total] = typecast(logits, tcl.f32)
    capped: f32[Rows, Total] = logit_softcap(wide, 30.0)
    token_ids: i32[Total] = tcl.arange(Total)
    scores: f32[Rows, Total] = _valid_scores(capped, token_ids, int(Real.size))
    probs: f32[Rows, Total] = softmax(scores, [Total])
    delta: i32[Rows, Total] = subi_sat(token_ids, chosen)
    selected: f32[Rows, Total] = _selected_probability(probs, delta)
    picked: f32[Rows] = _reduce_max_f(selected, [Total])
    chosen_log: f32[Rows] = log(picked)
    full_log: f32[Rows, Total] = log(probs)
    differences: f32[Rows, Total] = _subf(full_log, chosen_log)
    ranks: i32[Rows] = _count_at_or_above(differences, Total)
    requested_log: f32[Rows, Requested] = tcl.gather(full_log, requested, Total)
    return chosen_log, requested_log, ranks
