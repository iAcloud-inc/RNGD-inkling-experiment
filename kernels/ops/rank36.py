from __future__ import annotations

import furiosa.tcl as tcl

from decoder_state import *

from pitch29 import rapidback,orderxpitchpaired,einsum_dpe_typed

from furiosa.kernels.common.math import binary_add

@tcl.kernel
def rank0pair_qkv(
    s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    raw: f32[B, Q, D] = read_fixed_matrix(states, query)
    tcl.static_assert(Q.size==1)
    shared: f32[B, D] = tcl.reshape(raw)
    target: f32[B, A, D] = broadcast_to(shared, [B, A, D])
    source: f32[B, A, D] = tcl.slice(messages, M, 0, output_axis=A)
    m_norm: bf16[B, A, D] = unweighted_rms(source, D, tcl.bf16)
    msg_w: bf16[A, R,D]=tcl.slice(down,PairD,D.size,output_axis=D)
    earlier: f32[B, A, R]=einsum_dpe_typed(m_norm,msg_w,[B, A, R],tcl.f32)
    h_norm: bf16[B,D]=unweighted_rms(shared,D,tcl.bf16)
    dyn_w: bf16[A, R,D]=tcl.slice(down,PairD,0,output_axis=D)
    latest: f32[B, A, R]=einsum_dpe_typed(h_norm,dyn_w,[B, A, R],tcl.f32)
    reduced: bf16[B, A, R]=binary_add(earlier,latest,output_type=tcl.bf16)
    gates: f32[B,A,Z,D] = project_tanh(reduced, up, [B,A,Z,D])
    forget_gate: f32[B,A,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,A,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, A, D] = one_minus(forget_gate)
    kept: f32[B, A, D] = binary_mul(target, keep)
    incoming: f32[B, A, D] = binary_mul(source, message_gate)
    mixed: f32[B, A, D] = binary_add(kept, incoming)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def rank0packed_recurrent_gate(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    msg_w: bf16[R,D]=tcl.slice(down,PairD,D.size,output_axis=D)
    earlier: f32[B, R]=einsum_dpe_typed(m_norm,msg_w,[B, R],tcl.f32)
    h_norm: bf16[B,D]=unweighted_rms(hidden,D,tcl.bf16)
    dyn_w: bf16[R,D]=tcl.slice(down,PairD,0,output_axis=D)
    latest: f32[B, R]=einsum_dpe_typed(h_norm,dyn_w,[B, R],tcl.f32)
    reduced: bf16[B, R]=binary_add(earlier,latest,output_type=tcl.bf16)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, D] = one_minus(forget_gate)
    kept: f32[B, D] = binary_mul(hidden, keep)
    incoming: f32[B, D] = binary_mul(message, message_gate)
    result: f32[B, D] = binary_add(kept, incoming)
    return result

@tcl.kernel
def rank0packed_recurrent_gate_norm(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = rank0packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def rank0packed_post_attention_gate(
    block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = rank0packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def rank2pair_qkv(
    s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    raw: f32[B, Q, D] = read_fixed_matrix(states, query)
    tcl.static_assert(Q.size==1)
    shared: f32[B, D] = tcl.reshape(raw)
    target: f32[B, A, D] = broadcast_to(shared, [B, A, D])
    source: f32[B, A, D] = tcl.slice(messages, M, 0, output_axis=A)
    h_norm: bf16[B, A, D] = unweighted_rms(target, D, tcl.bf16)
    m_norm: bf16[B, A, D] = unweighted_rms(source, D, tcl.bf16)
    paired: bf16[B, A, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 2))
    Pieces=tcl.Axis(2)
    Span=tcl.Axis(PairD.size.div_exact(2))
    hm: bf16[B, A, Pieces,Span]=tcl.reshape(paired)
    wk: bf16[A, R,Pieces,Span]=tcl.reshape(down)
    partials: f32[B, A, Pieces,R]=einsum_dpe_typed(hm,wk,[B, A, Pieces,R],tcl.f32)
    reduced: bf16[B, A, R]=reduce_sum(partials,[Pieces],output_type=tcl.bf16)
    gates: f32[B,A,Z,D] = project_tanh(reduced, up, [B,A,Z,D])
    forget_gate: f32[B,A,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,A,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, A, D] = one_minus(forget_gate)
    kept: f32[B, A, D] = binary_mul(target, keep)
    incoming: f32[B, A, D] = binary_mul(source, message_gate)
    mixed: f32[B, A, D] = binary_add(kept, incoming)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def rank2packed_recurrent_gate(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    h_m: bf16[B, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 1))
    Pieces=tcl.Axis(2)
    Span=tcl.Axis(PairD.size.div_exact(2))
    hm: bf16[B, Pieces,Span]=tcl.reshape(h_m)
    wk: bf16[R,Pieces,Span]=tcl.reshape(down)
    partials: f32[B, Pieces,R]=einsum_dpe_typed(hm,wk,[B, Pieces,R],tcl.f32)
    reduced: bf16[B, R]=reduce_sum(partials,[Pieces],output_type=tcl.bf16)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, D] = one_minus(forget_gate)
    kept: f32[B, D] = binary_mul(hidden, keep)
    incoming: f32[B, D] = binary_mul(message, message_gate)
    result: f32[B, D] = binary_add(kept, incoming)
    return result

@tcl.kernel
def rank2packed_recurrent_gate_norm(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = rank2packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def rank2packed_post_attention_gate(
    block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = rank2packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def rank4pair_qkv(
    s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    raw: f32[B, Q, D] = read_fixed_matrix(states, query)
    tcl.static_assert(Q.size==1)
    shared: f32[B, D] = tcl.reshape(raw)
    target: f32[B, A, D] = broadcast_to(shared, [B, A, D])
    source: f32[B, A, D] = tcl.slice(messages, M, 0, output_axis=A)
    h_norm: bf16[B, A, D] = unweighted_rms(target, D, tcl.bf16)
    m_norm: bf16[B, A, D] = unweighted_rms(source, D, tcl.bf16)
    paired: bf16[B, A, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 2))
    Pieces=tcl.Axis(4)
    Span=tcl.Axis(PairD.size.div_exact(4))
    hm: bf16[B, A, Pieces,Span]=tcl.reshape(paired)
    wk: bf16[A, R,Pieces,Span]=tcl.reshape(down)
    partials: f32[B, A, Pieces,R]=einsum_dpe_typed(hm,wk,[B, A, Pieces,R],tcl.f32)
    reduced: bf16[B, A, R]=reduce_sum(partials,[Pieces],output_type=tcl.bf16)
    gates: f32[B,A,Z,D] = project_tanh(reduced, up, [B,A,Z,D])
    forget_gate: f32[B,A,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,A,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, A, D] = one_minus(forget_gate)
    kept: f32[B, A, D] = binary_mul(target, keep)
    incoming: f32[B, A, D] = binary_mul(source, message_gate)
    mixed: f32[B, A, D] = binary_add(kept, incoming)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def rank4packed_recurrent_gate(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    h_m: bf16[B, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 1))
    Pieces=tcl.Axis(4)
    Span=tcl.Axis(PairD.size.div_exact(4))
    hm: bf16[B, Pieces,Span]=tcl.reshape(h_m)
    wk: bf16[R,Pieces,Span]=tcl.reshape(down)
    partials: f32[B, Pieces,R]=einsum_dpe_typed(hm,wk,[B, Pieces,R],tcl.f32)
    reduced: bf16[B, R]=reduce_sum(partials,[Pieces],output_type=tcl.bf16)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, D] = one_minus(forget_gate)
    kept: f32[B, D] = binary_mul(hidden, keep)
    incoming: f32[B, D] = binary_mul(message, message_gate)
    result: f32[B, D] = binary_add(kept, incoming)
    return result

@tcl.kernel
def rank4packed_recurrent_gate_norm(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = rank4packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def rank4packed_post_attention_gate(
    block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = rank4packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def rank8pair_qkv(
    s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    raw: f32[B, Q, D] = read_fixed_matrix(states, query)
    tcl.static_assert(Q.size==1)
    shared: f32[B, D] = tcl.reshape(raw)
    target: f32[B, A, D] = broadcast_to(shared, [B, A, D])
    source: f32[B, A, D] = tcl.slice(messages, M, 0, output_axis=A)
    h_norm: bf16[B, A, D] = unweighted_rms(target, D, tcl.bf16)
    m_norm: bf16[B, A, D] = unweighted_rms(source, D, tcl.bf16)
    paired: bf16[B, A, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 2))
    Pieces=tcl.Axis(8)
    Span=tcl.Axis(PairD.size.div_exact(8))
    hm: bf16[B, A, Pieces,Span]=tcl.reshape(paired)
    wk: bf16[A, R,Pieces,Span]=tcl.reshape(down)
    partials: f32[B, A, Pieces,R]=einsum_dpe_typed(hm,wk,[B, A, Pieces,R],tcl.f32)
    reduced: bf16[B, A, R]=reduce_sum(partials,[Pieces],output_type=tcl.bf16)
    gates: f32[B,A,Z,D] = project_tanh(reduced, up, [B,A,Z,D])
    forget_gate: f32[B,A,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,A,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, A, D] = one_minus(forget_gate)
    kept: f32[B, A, D] = binary_mul(target, keep)
    incoming: f32[B, A, D] = binary_mul(source, message_gate)
    mixed: f32[B, A, D] = binary_add(kept, incoming)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def rank8packed_recurrent_gate(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    h_m: bf16[B, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 1))
    Pieces=tcl.Axis(8)
    Span=tcl.Axis(PairD.size.div_exact(8))
    hm: bf16[B, Pieces,Span]=tcl.reshape(h_m)
    wk: bf16[R,Pieces,Span]=tcl.reshape(down)
    partials: f32[B, Pieces,R]=einsum_dpe_typed(hm,wk,[B, Pieces,R],tcl.f32)
    reduced: bf16[B, R]=reduce_sum(partials,[Pieces],output_type=tcl.bf16)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, D] = one_minus(forget_gate)
    kept: f32[B, D] = binary_mul(hidden, keep)
    incoming: f32[B, D] = binary_mul(message, message_gate)
    result: f32[B, D] = binary_add(kept, incoming)
    return result

@tcl.kernel
def rank8packed_recurrent_gate_norm(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = rank8packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def rank8packed_post_attention_gate(
    block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = rank8packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def rank16pair_qkv(
    s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    raw: f32[B, Q, D] = read_fixed_matrix(states, query)
    tcl.static_assert(Q.size==1)
    shared: f32[B, D] = tcl.reshape(raw)
    target: f32[B, A, D] = broadcast_to(shared, [B, A, D])
    source: f32[B, A, D] = tcl.slice(messages, M, 0, output_axis=A)
    h_norm: bf16[B, A, D] = unweighted_rms(target, D, tcl.bf16)
    m_norm: bf16[B, A, D] = unweighted_rms(source, D, tcl.bf16)
    paired: bf16[B, A, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 2))
    Pieces=tcl.Axis(16)
    Span=tcl.Axis(PairD.size.div_exact(16))
    hm: bf16[B, A, Pieces,Span]=tcl.reshape(paired)
    wk: bf16[A, R,Pieces,Span]=tcl.reshape(down)
    partials: f32[B, A, Pieces,R]=einsum_dpe_typed(hm,wk,[B, A, Pieces,R],tcl.f32)
    reduced: bf16[B, A, R]=reduce_sum(partials,[Pieces],output_type=tcl.bf16)
    gates: f32[B,A,Z,D] = project_tanh(reduced, up, [B,A,Z,D])
    forget_gate: f32[B,A,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,A,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, A, D] = one_minus(forget_gate)
    kept: f32[B, A, D] = binary_mul(target, keep)
    incoming: f32[B, A, D] = binary_mul(source, message_gate)
    mixed: f32[B, A, D] = binary_add(kept, incoming)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def rank16packed_recurrent_gate(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    h_m: bf16[B, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 1))
    Pieces=tcl.Axis(16)
    Span=tcl.Axis(PairD.size.div_exact(16))
    hm: bf16[B, Pieces,Span]=tcl.reshape(h_m)
    wk: bf16[R,Pieces,Span]=tcl.reshape(down)
    partials: f32[B, Pieces,R]=einsum_dpe_typed(hm,wk,[B, Pieces,R],tcl.f32)
    reduced: bf16[B, R]=reduce_sum(partials,[Pieces],output_type=tcl.bf16)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, D] = one_minus(forget_gate)
    kept: f32[B, D] = binary_mul(hidden, keep)
    incoming: f32[B, D] = binary_mul(message, message_gate)
    result: f32[B, D] = binary_add(kept, incoming)
    return result

@tcl.kernel
def rank16packed_recurrent_gate_norm(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = rank16packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def rank16packed_post_attention_gate(
    block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = rank16packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def rank32pair_qkv(
    s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    raw: f32[B, Q, D] = read_fixed_matrix(states, query)
    tcl.static_assert(Q.size==1)
    shared: f32[B, D] = tcl.reshape(raw)
    target: f32[B, A, D] = broadcast_to(shared, [B, A, D])
    source: f32[B, A, D] = tcl.slice(messages, M, 0, output_axis=A)
    h_norm: bf16[B, A, D] = unweighted_rms(target, D, tcl.bf16)
    m_norm: bf16[B, A, D] = unweighted_rms(source, D, tcl.bf16)
    paired: bf16[B, A, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 2))
    Pieces=tcl.Axis(32)
    Span=tcl.Axis(PairD.size.div_exact(32))
    hm: bf16[B, A, Pieces,Span]=tcl.reshape(paired)
    wk: bf16[A, R,Pieces,Span]=tcl.reshape(down)
    partials: f32[B, A, Pieces,R]=einsum_dpe_typed(hm,wk,[B, A, Pieces,R],tcl.f32)
    reduced: bf16[B, A, R]=reduce_sum(partials,[Pieces],output_type=tcl.bf16)
    gates: f32[B,A,Z,D] = project_tanh(reduced, up, [B,A,Z,D])
    forget_gate: f32[B,A,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,A,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, A, D] = one_minus(forget_gate)
    kept: f32[B, A, D] = binary_mul(target, keep)
    incoming: f32[B, A, D] = binary_mul(source, message_gate)
    mixed: f32[B, A, D] = binary_add(kept, incoming)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def rank32packed_recurrent_gate(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    h_m: bf16[B, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 1))
    Pieces=tcl.Axis(32)
    Span=tcl.Axis(PairD.size.div_exact(32))
    hm: bf16[B, Pieces,Span]=tcl.reshape(h_m)
    wk: bf16[R,Pieces,Span]=tcl.reshape(down)
    partials: f32[B, Pieces,R]=einsum_dpe_typed(hm,wk,[B, Pieces,R],tcl.f32)
    reduced: bf16[B, R]=reduce_sum(partials,[Pieces],output_type=tcl.bf16)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, D] = one_minus(forget_gate)
    kept: f32[B, D] = binary_mul(hidden, keep)
    incoming: f32[B, D] = binary_mul(message, message_gate)
    result: f32[B, D] = binary_add(kept, incoming)
    return result

@tcl.kernel
def rank32packed_recurrent_gate_norm(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = rank32packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def rank32packed_post_attention_gate(
    block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = rank32packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def rankpartsrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=rank0pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=orderxpitchpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=rank0packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def rankpartsrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=rankpartsrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def rankfirstrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=rank0pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=orderxpitchpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def rankfirstrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=rankfirstrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def ranklastrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=orderxpitchpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=rank0packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def ranklastrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=ranklastrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def ranktworecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=rank2pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=orderxpitchpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=rank2packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def ranktworecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=ranktworecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def rankfourrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=rank4pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=orderxpitchpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=rank4packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def rankfourrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=rankfourrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def rankeightrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=rank8pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=orderxpitchpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=rank8packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def rankeightrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=rankeightrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def ranksixteenrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=rank16pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=orderxpitchpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=rank16packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def ranksixteenrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=ranksixteenrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def rankmanyrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=rank32pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=orderxpitchpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=rank32packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def rankmanyrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=rankmanyrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def rankdualrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=rank0pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=orderxpitchpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=rank8packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def rankdualrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=rankdualrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def rankhalfrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=rank8pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=orderxpitchpaired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=rank0packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def rankhalfrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=rankhalfrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

