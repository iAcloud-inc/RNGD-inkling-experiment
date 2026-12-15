from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.kernels.common.activation import sigmoid
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.math import binary_add, binary_mul, exp, log
from furiosa.kernels.common.tensor import typecast
from furiosa.kernels.common.weight_stationary_moe_index import active_expert_ids_and_valid_eo

_MIN_F32 = -3.4028234663852886e38


@tcl.tensor_operation
def _maximum(x, axis):
    return tcl.operation.reduce(x, axes=[axis], op=tcl.Maxf)


@tcl.tensor_operation
def _difference(x, y):
    return tcl.operation.subf(x, y)


@tcl.tensor_operation
def _smallest_hit(difference, ids, axis, sentinel):
    hits = tcl.operation.where(difference == 0.0, ids, sentinel)
    return tcl.operation.reduce(hits, axes=[axis], op=tcl.Mini)


@tcl.tensor_operation
def _id_difference(ids, selected):
    return tcl.operation.subi_sat(ids, selected)


@tcl.tensor_operation
def _select_logit(logits, difference, axis):
    masked = tcl.operation.where(difference == 0, logits, _MIN_F32)
    return tcl.operation.reduce(masked, axes=[axis], op=tcl.Maxf)


@tcl.tensor_operation
def _exclude(scores, difference):
    return tcl.operation.where(difference == 0, _MIN_F32, scores)


@tcl.tensor_operation
def _absolute(x):
    return tcl.operation.absf(x)


@tcl.tensor_operation
def _cap_at_zero(x):
    return tcl.operation.minf(x, 0.0)


@tcl.tensor_operation
def _log1p_correction(x, increment):
    divisor = tcl.operation.maxf(increment, 2.0**-23)
    return tcl.operation.divf(x, divisor)


@tcl.tensor_operation
def _log1p_or_input(increment, x, corrected):

    return tcl.operation.where(increment > 0.0, corrected, x)


@tcl.kernel
def _log_sigmoid(x: f32[T,K]) -> f32[T,K]:
    magnitude: f32[T,K] = _absolute(x)
    negative: f32[T,K] = binary_mul(magnitude, -1.0)
    positive: f32[T,K] = exp(negative)
    denominator: f32[T,K] = binary_add(positive, 1.0)
    logged: f32[T,K] = log(denominator)
    increment: f32[T,K] = _difference(denominator, 1.0)
    correction: f32[T,K] = _log1p_correction(positive, increment)
    corrected: f32[T,K] = binary_mul(logged, correction)
    stable: f32[T,K] = _log1p_or_input(increment, positive, corrected)
    nonpositive: f32[T,K] = _cap_at_zero(x)
    result: f32[T,K] = _difference(nonpositive, stable)
    return result


@tcl.tensor_operation
def _exp_difference(x, y):
    return tcl.operation.exp(tcl.operation.subf(x, y))


@tcl.kernel
def _router_sum(values: f32[T,K]) -> f32[T]:
    tcl.static_assert(K.size == 8)
    terms = []
    for i in range(8):
        value: f32[T] = tcl.slice(values, K, i)
        terms.append(value)
    a: f32[T] = binary_add(terms[0], terms[2])
    b: f32[T] = binary_add(terms[1], terms[3])
    c: f32[T] = binary_add(terms[4], terms[6])
    d: f32[T] = binary_add(terms[5], terms[7])
    lo: f32[T] = binary_add(a, b)
    hi: f32[T] = binary_add(c, d)
    result: f32[T] = binary_add(lo, hi)
    return result


@tcl.kernel
def router_prepacked(
    x: bf16[T,D], w: bf16[C,E,U], bias: f32[E], K: tcl.Axis,
) -> (f32[T,K], i16[T,K]):
    """Project the reference 1024+1024+256 blocks in one grouped DPE operation."""
    tcl.static_assert(D.size == 2304)
    tcl.static_assert(C.size == 3)
    tcl.static_assert(U.size == 1024)
    Tail = tcl.Axis(256)
    Pad = tcl.Axis(768)
    x0: bf16[T,U] = tcl.slice(x, D, 0, output_axis=U)
    x1: bf16[T,U] = tcl.slice(x, D, 1024, output_axis=U)
    x2: bf16[T,Tail] = tcl.slice(x, D, 2048, output_axis=Tail)
    zeros: bf16[T,Pad] = tcl.full(0.0)
    tail: bf16[T,U] = tcl.concat([x2, zeros], output_axis_at=(U, 1))
    blocks: bf16[T,C,U] = tcl.concat([x0, x1, tail], output_axis_at=(C, 1))
    products: f32[T,C,E] = einsum_dpe_typed(blocks, w, [T,C,E], tcl.f32)
    p0: f32[T,E] = tcl.slice(products, C, 0)
    p1: f32[T,E] = tcl.slice(products, C, 1)
    p2: f32[T,E] = tcl.slice(products, C, 2)
    left: f32[T,E] = binary_add(p0, p1)
    logits: f32[T,E] = binary_add(left, p2)
    scores, ids = _route_logits(logits, bias, K)
    return scores, ids


@tcl.kernel
def _route_logits(logits: f32[T,E], bias: f32[E], K: tcl.Axis) -> (f32[T,K], i16[T,K]):
    tcl.static_assert(K.size == 8)
    probs: f32[T,E] = sigmoid(logits)
    initial: f32[T,E] = binary_add(probs, bias)
    ids: i32[E] = tcl.arange(E)
    ranked = initial
    slots = []
    chosen = []
    for _ in range(8):
        best: f32[T] = _maximum(ranked, E)
        diff: f32[T,E] = _difference(ranked, best)
        index: i32[T] = _smallest_hit(diff, ids, E, E.size)
        index_diff: i32[T,E] = _id_difference(ids, index)
        value: f32[T] = _select_logit(logits, index_diff, E)
        remaining: f32[T,E] = _exclude(ranked, index_diff)
        ranked = remaining
        chosen.append(value)
        slots.append(index)
    selected: f32[T,K] = tcl.concat(chosen, output_axis_at=(K, 1))
    log_probs: f32[T,K] = _log_sigmoid(selected)
    maximum: f32[T] = _maximum(log_probs, K)
    shifted: f32[T,K] = _exp_difference(log_probs, maximum)
    total: f32[T] = _router_sum(shifted)
    log_total: f32[T] = log(total)
    logsumexp: f32[T] = binary_add(maximum, log_total)
    normalized: f32[T,K] = _exp_difference(log_probs, logsumexp)
    scaled: f32[T,K] = binary_mul(normalized, 8.0)
    slot_indices: i32[T,K] = tcl.concat(slots, output_axis_at=(K, 1))
    cast_indices: i16[T,K] = typecast(slot_indices, tcl.i16)
    return scaled, cast_indices


@tcl.tensor_operation
def softcap(value, inv_cap, cap):
    bounded = tcl.operation.tanh(tcl.operation.mulf(value, inv_cap))
    return tcl.operation.mulf(bounded, cap)


@tcl.kernel
def swiglu_and_gamma(gate: bf16[T,K,F], up: bf16[T,K,F], scores: f32[T,K]) -> bf16[T,K,F]:
    g: f32[T,K,F] = softcap(gate, 0.25, 4.0)
    u: f32[T,K,F] = softcap(up, 0.04, 25.0)
    p: f32[T,K,F] = sigmoid(gate)
    gp: f32[T,K,F] = binary_mul(g, p)
    raw: f32[T,K,F] = binary_mul(gp, u)
    result: bf16[T,K,F] = binary_mul(raw, scores)
    return result


@tcl.kernel
def ordered_expert_sum(projected: bf16[T,K,D]) -> bf16[T,D]:
    tcl.static_assert(K.size == 8)
    first: bf16[T,D] = tcl.slice(projected, K, 0)
    acc = typecast(first, tcl.f32)
    for j in range(1, 8):
        value: bf16[T,D] = tcl.slice(projected, K, j)
        acc = binary_add(acc, value, output_type=tcl.f32)
    result: bf16[T,D] = typecast(acc, tcl.bf16)
    return result
