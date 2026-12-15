from __future__ import annotations

import math
from collections.abc import Callable

import torch
import inkling_profile as profile
import furiosa.tcl as tcl
from inkling_kernels.inkling_input import inkling_input_lookup
from inkling_kernels.inkling_router import ordered_expert_sum
from inkling_kernels.inkling_state_slots import active_states
from inkling_compile import compile_tcl_module
from furiosa.kernels.common.contract import einsum_dpe
from furiosa.kernels.common.math import binary_add, binary_mul, reduce_sum
from furiosa.kernels.common.rms_norm import rms_norm_bf16_naive
from furiosa.kernels.common.softmax import softmax
from furiosa.kernels.common.tensor import broadcast_to, typecast

NORM_EPS = 1e-6
CONV_TAPS = 4


@tcl.tensor_operation
def unweighted_rms(x, axis, output_type):
    square = tcl.operation.mulf(x, x)
    variance = tcl.operation.reduce(square, axes=[axis], op=tcl.Addf)
    variance = tcl.operation.mulf(variance, 1.0 / float(axis.size))
    std = tcl.operation.sqrt(tcl.operation.addf(variance, NORM_EPS))
    normalized = tcl.operation.divf(x, std)
    return tcl.commit.typecast(normalized, output_type)


@tcl.tensor_operation
def vector_dot(x, y, reduction_axis, axes):
    product = tcl.operation.mulf(x, y)
    combined = tcl.operation.reduce(product, axes=[reduction_axis], op=tcl.Addf)
    return tcl.commit.permute(combined, axes)


@tcl.tensor_operation
def residual_scale(activation, residual, output_type):
    total = tcl.operation.addf(activation, residual)
    result = tcl.operation.mulf(total, 1.0 / math.sqrt(CONV_TAPS + 1))
    return tcl.commit.typecast(result, output_type)


@tcl.tensor_operation
def project_tanh(x, weight, axes):
    projected = tcl.operation.contract(x, weight, to=axes)
    return tcl.operation.tanh(projected)


@tcl.tensor_operation
def one_minus(x):
    return tcl.operation.subf(1.0, x)


@tcl.kernel
def recurrent_gate(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], forget: bf16[D, R], gain: bf16[D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    h_m: bf16[B, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 1))
    reduced: bf16[B, R] = einsum_dpe(h_m, down, [B, R], tcl.bf16)
    forget_gate: f32[B, D] = project_tanh(reduced, forget, [B, D])
    message_gate: f32[B, D] = project_tanh(reduced, gain, [B, D])
    keep: f32[B, D] = one_minus(forget_gate)
    kept: f32[B, D] = binary_mul(hidden, keep)
    incoming: f32[B, D] = binary_mul(message, message_gate)
    result: f32[B, D] = binary_add(kept, incoming)
    return result


@tcl.kernel
def recurrent_gate_norm(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], forget: bf16[D, R], gain: bf16[D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = recurrent_gate(hidden, message, down, forget, gain)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result


@tcl.kernel
def normalize_completed(hidden: bf16[B,D]) -> f32[B,D]:
    widened: f32[B,D] = typecast(hidden, tcl.f32)
    normalized: f32[B,D] = unweighted_rms(widened, D, tcl.f32)
    return normalized


@tcl.kernel
def read_fixed_matrix(states: f32[B,N,D], query: f32[Q,D]) -> f32[B,Q,D]:
    pairs: f32[B,Q,N,D] = binary_mul(states, query, target_axes=[B,Q,N,D])
    scores: f32[B,Q,N] = reduce_sum(pairs, [D])
    prob: f32[B,Q,N] = softmax(scores, [N])
    weighted: f32[B,Q,N,D] = binary_mul(states, prob, target_axes=[B,Q,N,D])
    result: f32[B,Q,D] = reduce_sum(weighted, [N])
    return result


@tcl.kernel
def read_fixed_one(states: f32[B,N,D], query: f32[Q,D]) -> f32[B,D]:
    tcl.static_assert(Q.size == 1)
    matrix: f32[B,Q,D] = read_fixed_matrix(states, query)
    result: f32[B,D] = tcl.reshape(matrix)
    return result


@tcl.kernel
def fixed_qkv(
    s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D], gain: bf16[Q, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    matrix: f32[B,Q,D] = read_fixed_matrix(states, query)
    normed: bf16[B,Q,D] = rms_norm_bf16_naive(matrix, gain, [D], NORM_EPS, float(D.size))
    q: bf16[B,D] = tcl.slice(normed, Q, 0)
    k: bf16[B,D] = tcl.slice(normed, Q, 1)
    v: bf16[B,D] = tcl.slice(normed, Q, 2)
    return q, k, v


@tcl.kernel
def fixed_sliding_qkv(
    s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D], gain: bf16[D], N: tcl.Axis,
) -> bf16[B, D]:
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B,D] = read_fixed_one(states, query)
    normalized: bf16[B,D] = rms_norm_bf16_naive(pulled, gain, [D], NORM_EPS, float(D.size))
    return normalized


@tcl.kernel
def fixed_cross_pass(
    completed: f32[B,D], last: f32[B,D], query: f32[Q,D],
) -> f32[B,Q,D]:
    N = tcl.Axis(2)
    states: f32[B,N,D] = tcl.concat([completed, last], output_axis_at=(N, 1))
    return read_fixed_matrix(states, query)


@tcl.kernel
def gate_qkv(
    s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], forget: bf16[A, D, R],
    gain: bf16[A, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    raw: f32[B, Q, D] = read_fixed_matrix(states, query)
    if int(Q.size) == 1:
        shared: f32[B, D] = tcl.reshape(raw)
        target: f32[B, A, D] = broadcast_to(shared, [B, A, D])
    else:
        target: f32[B, A, D] = tcl.reshape(raw)
    source: f32[B, A, D] = tcl.slice(messages, M, 0, output_axis=A)
    h_norm: bf16[B, A, D] = unweighted_rms(target, D, tcl.bf16)
    m_norm: bf16[B, A, D] = unweighted_rms(source, D, tcl.bf16)
    paired: bf16[B, A, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 2))
    reduced: bf16[B, A, R] = einsum_dpe(paired, down, [B, A, R], tcl.bf16)
    forget_gate: f32[B, A, D] = project_tanh(reduced, forget, [B, A, D])
    message_gate: f32[B, A, D] = project_tanh(reduced, gain, [B, A, D])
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
def post_conv_bf16_history(
    x: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]], weight: f32[D, K],
) -> bf16[B,D]:
    tcl.static_assert(K.size == CONV_TAPS)
    tcl.static_assert(H.size == CONV_TAPS - 1)
    One = tcl.Axis(1)
    current: bf16[B, One, D] = tcl.reshape(x)
    window: bf16[B, K, D] = tcl.concat([history, current], output_axis_at=(K, 1))
    conv: f32[B, D] = vector_dot(window, weight, K, [B, D])
    mixed: bf16[B, D] = residual_scale(conv, x, tcl.bf16)
    updated: bf16[B, H, D] = tcl.slice(window, K, 1, output_axis=H)
    history.copy_(updated)
    return mixed


@tcl.tensor_operation
def _causal_conv_rows(rows, taps):
    return tcl.operation.addi(rows, taps)


@tcl.kernel
def prepare_prefill_conv_history(
    x: bf16[B,D], history: tcl.MutTensor[tcl.bf16,[H,D]],
) -> bf16[B,H,D]:
    tcl.static_assert(H.size == CONV_TAPS - 1)
    Rows = tcl.Axis(H.size + B.size)
    extended: bf16[Rows,D] = tcl.concat([history, x], output_axis_at=(Rows, 0))
    offsets: i32[B] = tcl.arange(B)
    taps: i32[H] = tcl.arange(H)
    indices: i32[B,H] = _causal_conv_rows(offsets, taps)
    windows: bf16[B,H,D] = tcl.gather(extended, indices, Rows)
    updated: bf16[H,D] = tcl.slice(extended, Rows, B.size, output_axis=H)
    history.copy_(updated)
    return windows


@tcl.kernel
def fixed_post_mlp(
    residual: f32[B, D], x: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]], weight: f32[D, K],
) -> bf16[B,D]:
    mixed: bf16[B,D] = post_conv_bf16_history(x, history, weight)
    final: bf16[B, D] = binary_add(residual, mixed)
    return final


@tcl.kernel
def fixed_post_attention(
    block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D],
    query: f32[Q, D], gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B,D] = read_fixed_one(states, query)
    normalized: bf16[B,D] = rms_norm_bf16_naive(pulled, gain, [D], NORM_EPS, float(D.size))
    return residual, normalized


@tcl.kernel
def fixed_post_attention_gate(
    block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], forget: bf16[D, R], gain: bf16[D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = recurrent_gate_norm(pulled, message, down, forget, gain, norm_gain)
    return residual, normalized


@tcl.kernel
def folded_post(
    residual: f32[B, D], slots: bf16[B, J, D],
    history: tcl.MutTensor[tcl.bf16, [B, H, D]], weight: f32[D, K],
) -> bf16[B, D]:
    summed = ordered_expert_sum(slots)
    return fixed_post_mlp(residual, summed, history, weight)


@tcl.kernel
def _next_hidden(
    residual: f32[B, D], slots: bf16[B, J, D],
    history: tcl.MutTensor[tcl.bf16, [B, H, D]], weight: f32[D, K],
) -> bf16[B, D]:
    if int(J.size) == 1:
        row: bf16[B, D] = tcl.reshape(slots)
        return fixed_post_mlp(residual, row, history, weight)
    return folded_post(residual, slots, history, weight)


@tcl.kernel
def post_shared(
    residual: f32[B, D], slots: bf16[B, J, D],
    history: tcl.MutTensor[tcl.bf16, [B, H, D]], weight: f32[D, K],
    s0: f32[B, D], s1: f32[B, D], s2: f32[B, D], s3: f32[B, D],
    query: f32[Q, D], gain: bf16[D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D]):
    hidden = _next_hidden(residual, slots, history, weight)
    return hidden, fixed_sliding_qkv(s0, s1, s2, s3, hidden, query, gain, N)


@tcl.kernel
def post_full(
    residual: f32[B, D], slots: bf16[B, J, D],
    history: tcl.MutTensor[tcl.bf16, [B, H, D]], weight: f32[D, K],
    s0: f32[B, D], s1: f32[B, D], s2: f32[B, D], s3: f32[B, D],
    query: f32[Q, D], gain: bf16[Q, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D], bf16[B, D]):
    hidden = _next_hidden(residual, slots, history, weight)
    q, k, v = fixed_qkv(s0, s1, s2, s3, hidden, query, gain, N)
    return hidden, q, k, v


@tcl.kernel
def packed_recurrent_gate(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    h_m: bf16[B, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 1))
    reduced: bf16[B, R] = einsum_dpe(h_m, down, [B, R], tcl.bf16)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, D] = one_minus(forget_gate)
    kept: f32[B, D] = binary_mul(hidden, keep)
    incoming: f32[B, D] = binary_mul(message, message_gate)
    result: f32[B, D] = binary_add(kept, incoming)
    return result


@tcl.kernel
def packed_recurrent_gate_norm(
    hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result


@tcl.kernel
def packed_post_attention_gate(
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
    normalized: bf16[B, D] = packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized


class DecoderStateKernels:
    """Keep model tensors on the NPU and compile one executable per static shape."""

    def __init__(self, device: str = 'furiosa:0'):
        self.device = torch.device(device)
        self.modules = {}
        self.prefill = False

    def _prepare(self, kernel: Callable, axes: dict[str, int], args):
        input_layouts = tuple((tuple(x.shape), tuple(x.stride()), x.dtype) for x in args)
        key = (kernel, tuple(axes.items()), input_layouts)
        if key not in self.modules:
            compiled = compile_tcl_module(kernel, axes, args)
            self.modules[key] = profile.call("decoder_load", compiled.to, self.device)
        return self.modules[key]

    def _execute(self, kernel: Callable, axes: dict[str, int], *args):
        if any(x.device != self.device for x in args):
            raise ValueError(f'Every decoder runtime input must stay on {self.device}')
        module = self._prepare(kernel, axes, args)
        return tuple(profile.call(kernel.__name__, module, *args, device=self.device))

    def first_inputs(self, ids, residual, inverse, first_gain):
        axes = dict(T=ids.shape[0], V=residual.shape[0], D=residual.shape[1],
                    Page=inverse.shape[0], Lane=inverse.shape[1])
        return self._execute(inkling_input_lookup, axes, ids, residual, inverse, first_gain)

    @staticmethod
    def _bank_axes(hidden, count):
        batch, width = hidden.shape
        return dict(B=batch, D=width, N=count + 1)

    def completed_block(self, row):
        return self._execute(normalize_completed, dict(B=row.shape[0], D=row.shape[1]), row)[0]

    def fixed_attention_input(self, bank, count, hidden, query, norm_gain, message, controllers):
        axes = dict(self._bank_axes(hidden, count), Q=query.shape[0])
        if message is not None:
            axes.update(M=4, A=3, R=64, PairD=hidden.shape[-1]*2)
            if len(controllers)==2:
                return self._execute(pair_qkv,dict(axes,Z=2),*bank,hidden,query,message,*controllers,norm_gain)
            return self._execute(gate_qkv, axes, *bank, hidden, query, message, *controllers, norm_gain)
        if query.shape[0] == 1:
            (shared,) = self._execute(fixed_sliding_qkv, axes, *bank, hidden, query, norm_gain)
            return (shared,) * 3
        return self._execute(fixed_qkv, axes, *bank, hidden, query, norm_gain)

    def cross_pass(self, completed, last, query):
        axes = dict(B=last.shape[0], D=last.shape[1], Q=query.shape[0])
        if last.dtype==torch.bfloat16:
            return self._execute(cross_norm,axes,completed,last,query)[0]
        return self._execute(fixed_cross_pass, axes, completed, last, query)[0]

    def fixed_attention_output(self, bank, count, hidden, attention, history, weight,
                               keep_previous, query, norm_gain, message, controller):
        axes = dict(self._bank_axes(hidden, count), H=3, K=4, Q=1)
        if self.prefill:
            history = self._prefill_history(attention, history)
        common = (hidden, attention, history, weight, keep_previous, *bank, query)
        if message is None:
            return self._execute(fixed_post_attention, axes, *common, norm_gain)
        axes.update(M=4, R=64, PairD=hidden.shape[-1]*2)
        if len(controller) == 2:
            return self._execute(packed_post_attention_gate, dict(axes, Z=2), *common, message, *controller, norm_gain)
        return self._execute(fixed_post_attention_gate, axes, *common, message, *controller, norm_gain)

    def post_with_next_input(self, residual, activation, history, weight, bank, completed, query, gain):
        batch, channels = residual.shape
        slots = activation if activation.ndim == 3 else activation.reshape(batch, 1, channels)
        axes = dict(B=batch, J=slots.shape[1], D=channels, H=history.shape[1], K=weight.shape[1],
                    Q=query.shape[0], N=completed + 1)
        args = (residual, slots, history, weight, *bank, query, gain)
        if query.shape[0] == 1:
            hidden, shared = self._execute(post_shared, axes, *args)
            return hidden, (shared, shared, shared)
        hidden, q, k, v = self._execute(post_full, axes, *args)
        return hidden, (q, k, v)

    def fixed_mlp_output(self, residual, activation, history, weight):
        if activation.ndim == 3:
            batch, count, width = activation.shape
            axes = dict(B=batch, J=count, D=width, H=history.shape[1], K=weight.shape[1])
            return self._execute(folded_post, axes, residual, activation, history, weight)[0]
        axes = dict(B=activation.shape[0], D=activation.shape[1], H=3, K=4)
        if self.prefill:
            history = self._prefill_history(activation, history)
        return self._execute(fixed_post_mlp, axes, residual, activation, history, weight)[0]

    def _prefill_history(self, activation, history):
        width, channels = activation.shape
        return self._execute(prepare_prefill_conv_history, dict(B=width, H=3, D=channels),
                             activation, history.reshape(3, channels))[0]

@tcl.kernel
def pair_qkv(
    s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    raw: f32[B, Q, D] = read_fixed_matrix(states, query)
    if int(Q.size) == 1:
        shared: f32[B, D] = tcl.reshape(raw)
        target: f32[B, A, D] = broadcast_to(shared, [B, A, D])
    else:
        target: f32[B, A, D] = tcl.reshape(raw)
    source: f32[B, A, D] = tcl.slice(messages, M, 0, output_axis=A)
    h_norm: bf16[B, A, D] = unweighted_rms(target, D, tcl.bf16)
    m_norm: bf16[B, A, D] = unweighted_rms(source, D, tcl.bf16)
    paired: bf16[B, A, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 2))
    reduced: bf16[B, A, R] = einsum_dpe(paired, down, [B, A, R], tcl.bf16)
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
def reduce_post(residual:f32[B,D],slots:bf16[B,J,D],history:tcl.MutTensor[tcl.bf16,[B,H,D]], weight:f32[D,K])->bf16[B,D]:
    wide:f32[B,J,D]=typecast(slots,tcl.f32)
    acc:f32[B,D]=reduce_sum(wide,[J],output_type=tcl.f32)
    summed:bf16[B,D]=typecast(acc,tcl.bf16)
    return fixed_post_mlp(residual,summed,history,weight)



@tcl.kernel
def boundary_post(x:bf16[B,D], att:bf16[B,D],hist:tcl.MutTensor[tcl.bf16,[B,H,D]],w:f32[D,K],
                  keep:f32[B],s0:f32[B,D],s1:f32[B,D],s2:f32[B,D],s3:f32[B,D],query:f32[Q,D],gain:bf16[D],N:tcl.Axis
                  )->(f32[B,D],f32[B,D],bf16[B,D]):
    done:f32[B,D]=normalize_completed(x)
    if int(N.size)==2:
        res,act=fixed_post_attention(x,att,hist,w,keep,done,s1,s2,s3,query,gain,N)
    elif int(N.size)==3:
        res,act=fixed_post_attention(x,att,hist,w,keep,s0,done,s2,s3,query,gain,N)
    elif int(N.size)==4:
        res,act=fixed_post_attention(x,att,hist,w,keep,s0,s1,done,s3,query,gain,N)
    else:
        res,act=fixed_post_attention(x,att,hist,w,keep,s0,s1,s2,done,query,gain,N)
    return done,res,act



@tcl.kernel
def cross_norm(completed:f32[B,D],hidden:bf16[B,D],query:f32[Q,D])->f32[B,Q,D]:
    norm:f32[B,D]=normalize_completed(hidden)
    return fixed_cross_pass(completed,norm,query)
