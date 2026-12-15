from __future__ import annotations

import furiosa.tcl as tcl
import torch
import inkling_profile as profile
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.math import binary_add, binary_mul
from furiosa.kernels.common.rms_norm import rms_norm_no_scale_bf16_naive
from furiosa.kernels.common.softmax import softmax_with_sink_exp_sink, softmax_with_sink_normalize
from furiosa.kernels.common.tensor import broadcast_to

from device_attention import (
    DTYPE, FULL_LAYERS, GROUPS, HEAD_DIM, HIDDEN, KV_HEADS, QK_THRESHOLD, REL_DIM, REL_EXTENT, REL_THRESHOLD,
    TAPS, VIRTUAL_LAYERS, AttentionState, _ages, _allocate_visit_caches, _attention_scores, _cache_length, _compile, _convolve,
    _gate_output, _l2_clip, _position_log_scale, _relative_indices, _ring_slot,
    _scaled_l2_clip, _tap_slots,
)


@tcl.tensor_operation
def _flattened_slot(row, slot, stride):
    row_base = tcl.operation.muli(row, stride)
    return tcl.operation.addi(row_base, slot)


@tcl.kernel
def _update_batched_conv(
    hidden: bf16[B, X],
    residual: bf16[B, H, D],
    static_taps: bf16[P, H, D],
    dynamic_taps: bf16[P, H, X],
    tap_slots: i32[B, P],
    conv_slot: i32[B, T],
    history: tcl.MutTensor[tcl.bf16, [B, P, H, D]],
    dynamic: tcl.constexpr[bool],
) -> bf16[B, H, D]:
    tcl.static_assert(T.size == 1)
    Flat = tcl.Axis(B.size * P.size)
    rows: i32[B] = tcl.arange(B)
    slot_index: i32[B, T] = _flattened_slot(rows, conv_slot, 4)
    write: i32[B] = tcl.reshape(slot_index)
    tap_index: i32[B, P] = _flattened_slot(rows, tap_slots, 4)
    flat_history: bf16[Flat, H, D] = tcl.reshape(history)
    flat_updated: bf16[Flat, H, D] = tcl.scatter(residual, write, Flat, init=flat_history)
    updated: bf16[B, P, H, D] = tcl.reshape(flat_updated)
    windows: bf16[B, P, H, D] = tcl.gather(flat_updated, tap_index, Flat)
    if dynamic:
        per_head = einsum_dpe_typed(hidden, dynamic_taps, [B, P, H], tcl.bf16)
        per_channel: bf16[B, P, H, D] = broadcast_to(per_head, [B, P, H, D])
        per_request: bf16[B, P, H, D] = broadcast_to(static_taps, [B, P, H, D])
        taps: f32[B, P, H, D] = binary_add(per_request, per_channel, output_type=tcl.f32)
        mixed: bf16[B, H, D] = _convolve(windows, taps, residual, P, 1.0 / 3.0)
    else:
        mixed: bf16[B, H, D] = _convolve(windows, static_taps, residual, P, 5.0**-0.5)
    history.copy_(updated)
    return mixed


@tcl.kernel
def _kv_values_batch(
    key_input: bf16[B, X],
    val_input: bf16[B, X],
    pos: i32[B, T],
    kv_proj: bf16[A,H,D,X],
    k_taps: bf16[P, H, D],
    v_taps: bf16[P, H, D],
    k_dynamic: bf16[P, H, X],
    v_dynamic: bf16[P, H, X],
    k_history: tcl.MutTensor[tcl.bf16, [B, P, H, D]],
    v_history: tcl.MutTensor[tcl.bf16, [B, P, H, D]],
    dynamic: tcl.constexpr[bool],
    shared: tcl.constexpr[bool],
) -> (bf16[B,H,D], bf16[B,H,D]):
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size == 4)
    row_pos: i32[B] = tcl.reshape(pos)
    lags: i32[P] = tcl.arange(P)
    tap_index: i32[B, P] = _tap_slots(row_pos, lags)
    conv_slot: i32[B, T] = _ring_slot(pos, 3)
    if shared:
        pair = einsum_dpe_typed(key_input, kv_proj, [B,A,H,D], tcl.bf16)
        k_raw: bf16[B,H,D] = tcl.slice(pair, A, 0)
        v_raw: bf16[B,H,D] = tcl.slice(pair, A, 1)
    else:
        key_weight: bf16[H,D,X] = tcl.slice(kv_proj, A, 0)
        val_weight: bf16[H,D,X] = tcl.slice(kv_proj, A, 1)
        k_raw = einsum_dpe_typed(key_input, key_weight, [B,H,D], tcl.bf16)
        v_raw = einsum_dpe_typed(val_input, val_weight, [B,H,D], tcl.bf16)
    k_mixed = _update_batched_conv(key_input, k_raw, k_taps, k_dynamic, tap_index, conv_slot, k_history, dynamic)
    v_mixed = _update_batched_conv(val_input, v_raw, v_taps, v_dynamic, tap_index, conv_slot, v_history, dynamic)
    k: bf16[B, H, D] = _l2_clip(k_mixed, D)
    v: bf16[B, H, D] = rms_norm_no_scale_bf16_naive(v_mixed, [D], 1.e-6, 128.0)
    return k, v


@tcl.kernel
def _project_kv_batch(
    key_input: bf16[B,X], val_input: bf16[B,X], pos: i32[B,T], kv_proj: bf16[A,H,D,X],
    k_taps: bf16[P,H,D], v_taps: bf16[P,H,D], k_dynamic: bf16[P,H,X], v_dynamic: bf16[P,H,X],
    k_history: tcl.MutTensor[tcl.bf16, [B,P,H,D]], v_history: tcl.MutTensor[tcl.bf16, [B,P,H,D]],
    k_cache: tcl.MutTensor[tcl.bf16, [S,B,H,D]], v_cache: tcl.MutTensor[tcl.bf16, [S,B,H,D]],
    capacity_mask: tcl.constexpr[int], dynamic: tcl.constexpr[bool], shared: tcl.constexpr[bool],
) -> bf16[B,H,D]:
    k, v = _kv_values_batch(key_input, val_input, pos, kv_proj, k_taps, v_taps, k_dynamic, v_dynamic,
                            k_history, v_history, dynamic, shared)
    Flat = tcl.Axis(B.size * S.size)
    rows: i32[B] = tcl.arange(B)
    slot: i32[B, T] = _ring_slot(pos, capacity_mask)
    slot_index: i32[B, T] = _flattened_slot(slot, rows, B.size)
    write: i32[B] = tcl.reshape(slot_index)
    k_flat: bf16[Flat, H, D] = tcl.reshape(k_cache)
    v_flat: bf16[Flat, H, D] = tcl.reshape(v_cache)
    key_updates: bf16[Flat, H, D] = tcl.scatter(k, write, Flat, init=k_flat)
    value_updates: bf16[Flat, H, D] = tcl.scatter(v, write, Flat, init=v_flat)
    keys: bf16[S,B,H,D] = tcl.reshape(key_updates)
    values: bf16[S,B,H,D] = tcl.reshape(value_updates)
    k_cache.copy_(keys)
    v_cache.copy_(values)
    return k


@tcl.kernel
def _project_kv_batch_row(
    key_input: bf16[B,X], val_input: bf16[B,X], pos: i32[B,T], kv_proj: bf16[A,H,D,X],
    k_taps: bf16[P,H,D], v_taps: bf16[P,H,D], k_dynamic: bf16[P,H,X], v_dynamic: bf16[P,H,X],
    k_history: tcl.MutTensor[tcl.bf16, [B,P,H,D]], v_history: tcl.MutTensor[tcl.bf16, [B,P,H,D]],
    k_row: tcl.MutTensor[tcl.bf16, [T,B,H,D]], v_row: tcl.MutTensor[tcl.bf16, [T,B,H,D]],
    dynamic: tcl.constexpr[bool], shared: tcl.constexpr[bool],
) -> bf16[B,H,D]:
    k, v = _kv_values_batch(key_input, val_input, pos, kv_proj, k_taps, v_taps, k_dynamic, v_dynamic,
                            k_history, v_history, dynamic, shared)
    keys: bf16[T,B,H,D] = tcl.reshape(k)
    values: bf16[T,B,H,D] = tcl.reshape(v)
    k_row.copy_(keys)
    v_row.copy_(values)
    return k


@tcl.kernel
def _packed_query_batch(
    x: bf16[B,X], packed: bf16[P,X], H: tcl.Axis, G: tcl.Axis, D: tcl.Axis, R: tcl.Axis,
) -> (bf16[B,H,G,D], bf16[B,H,G,R], bf16[B,H,G], bf16[B,H,G,D]):
    Query = tcl.Axis(H.size * G.size * D.size)
    Relative = tcl.Axis(H.size * G.size * R.size)
    Sink = tcl.Axis(H.size * G.size)
    SinkPadded = tcl.Axis(32)
    tcl.static_assert(P.size == 2 * Query.size + Relative.size + SinkPadded.size)
    result = einsum_dpe_typed(x, packed, [B,P], tcl.bf16)
    q_flat: bf16[B,Query] = tcl.slice(result, P, 0, output_axis=Query)
    r_flat: bf16[B,Relative] = tcl.slice(result, P, Query.size, output_axis=Relative)
    s_flat: bf16[B,Sink] = tcl.slice(result, P, Query.size + Relative.size, output_axis=Sink)
    g_flat: bf16[B,Query] = tcl.slice(result, P, Query.size + Relative.size + SinkPadded.size, output_axis=Query)
    q: bf16[B,H,G,D] = tcl.reshape(q_flat)
    relative: bf16[B,H,G,R] = tcl.reshape(r_flat)
    sink: bf16[B,H,G] = tcl.reshape(s_flat)
    gate: bf16[B,H,G,D] = tcl.reshape(g_flat)
    return q, relative, sink, gate


@tcl.kernel
def _attend_batch(
    q_input: bf16[B, X],
    pos: i32[B, T],
    packed: bf16[P,X],
    q_gain: bf16[H,G,D],
    rel_gain: bf16[H,G,R],
    rel_bank: bf16[E,R],
    o_proj: bf16[X, H, G, D],
    keys: bf16[S, B, H, D],
    values: bf16[S, B, H, D],
    capacity_mask: tcl.constexpr[int],
    sliding: tcl.constexpr[bool],
) -> bf16[B, X]:
    tcl.static_assert(T.size == 1)
    row_pos: i32[B] = tcl.reshape(pos)
    slots: i32[S] = tcl.arange(S)
    ages: i32[B, S] = _ages(row_pos, slots)
    relative_indices: i32[B, S] = _relative_indices(ages, sliding, capacity_mask)
    profiles: bf16[B, S, R] = tcl.gather(rel_bank, relative_indices, E)
    q_raw, r_raw, sink, gate = _packed_query_batch(q_input, packed, H, G, D, R)
    q_clipped: bf16[B, H, G, D] = _scaled_l2_clip(q_raw, q_gain, D, QK_THRESHOLD)
    r_clipped: bf16[B, H, G, R] = _scaled_l2_clip(r_raw, rel_gain, R, REL_THRESHOLD)
    if sliding:
        q = q_clipped
        relative = r_clipped
    else:
        scale: f32[B] = _position_log_scale(row_pos)
        scale_q: f32[B, H, G, D] = broadcast_to(scale, [B, H, G, D])
        scale_r: f32[B, H, G, R] = broadcast_to(scale, [B, H, G, R])
        q: bf16[B, H, G, D] = binary_mul(q_clipped, scale_q, output_type=tcl.bf16)
        relative: bf16[B, H, G, R] = binary_mul(r_clipped, scale_r, output_type=tcl.bf16)
    qk = einsum_dpe_typed(q, keys, [B,H,G,S], tcl.f32)
    bias = einsum_dpe_typed(relative, profiles, [B,H,G,S], tcl.bf16)
    masked: f32[B,H,G,S] = _attention_scores(qk, bias, ages)
    exp_sink: f32[B, H, G] = softmax_with_sink_exp_sink(masked, sink, [S])
    prob: bf16[B, H, G, S] = softmax_with_sink_normalize(masked, sink, exp_sink, [S])
    attended = einsum_dpe_typed(prob, values, [B, H, G, D], tcl.bf16)
    gated: bf16[B, H, G, D] = _gate_output(attended, gate)
    return einsum_dpe_typed(gated, o_proj, [B, X], tcl.bf16)


class BatchedDeviceAttention:
    """Allocate cache buckets and compile B4's direct KV writes and GQA."""

    def __init__(self, attention, batch_size, capacity):
        self.weights = attention.weights
        self.device = attention.device
        self.capacity = capacity
        if self.capacity < 2 or self.capacity & (self.capacity - 1) or self.capacity > 1_048_576:
            raise ValueError('capacity must be a power of two between 2 and 1048576')
        if batch_size not in (2, 4):
            raise ValueError('expected physical attention batch 2 or 4')
        self.batch_size = batch_size
        self._owner = object()
        self._compiled = {}
        self._row_programs = attention._row_programs

    def _programs(self, layer, shared):
        sliding = layer not in FULL_LAYERS
        kv_programs = self._row_programs
        kv_key = ('kv', self.batch_size, sliding, shared)
        attention_key = ('gqa', sliding)
        if kv_key not in kv_programs or attention_key not in self._compiled:
            vector = torch.empty(self.batch_size, HIDDEN, dtype=DTYPE)
            position = torch.empty(self.batch_size, 1, dtype=torch.int32)
            length = _cache_length(self.capacity, sliding)
            history = tuple(torch.empty(self.batch_size, TAPS, KV_HEADS, HEAD_DIM, dtype=DTYPE) for _ in range(2))
            cache = tuple(torch.empty(length, self.batch_size, KV_HEADS, HEAD_DIM, dtype=DTYPE) for _ in range(2))
            weights = self.weights[layer]
            if kv_key not in kv_programs:
                kv_weights = tuple(torch.empty(x.shape, dtype=x.dtype) for x in weights.key_value)
                axes = dict(B=self.batch_size, X=HIDDEN, T=1, A=2, P=TAPS, H=KV_HEADS, D=HEAD_DIM)
                variants = dict(dynamic=not sliding, shared=shared)
                rows = tuple(x[:1] for x in cache)
                operands = vector, vector.clone(), position, *kv_weights, *history, *rows
                kv_programs[kv_key] = _compile(_project_kv_batch_row, operands, self.device, axes=axes, **variants)
            if attention_key not in self._compiled:
                query = tuple(torch.empty(x.shape, dtype=x.dtype) for x in weights.query)
                self._compiled[attention_key] = _compile(
                    _attend_batch, (vector, position, *query, *cache), self.device,
                    axes=dict(B=self.batch_size, X=HIDDEN, T=1, P=query[0].shape[0], H=KV_HEADS,
                              G=GROUPS, D=HEAD_DIM, R=REL_DIM, E=REL_EXTENT + 1, S=length),
                    capacity_mask=length - 1, sliding=sliding,
                )
        return kv_programs[kv_key], self._compiled[attention_key]

    def new_state(self):
        with profile.span("dense_cache_allocate"):
            caches = _allocate_visit_caches(self.capacity, self.device, batch=self.batch_size)
        for layer, (kh, vh, keys, vals) in zip(VIRTUAL_LAYERS, caches, strict=True):
            profile.allocate("kv_conv", (kh, vh))
            profile.allocate("dense_full_kv" if layer in FULL_LAYERS else "sliding_kv", (keys, vals))
        return AttentionState(caches=caches, owner=self._owner)

    def _position(self, state, positions):
        ids = tuple(positions)
        if len(ids) != self.batch_size or any(not isinstance(p, int) or not 0 <= p < self.capacity for p in ids):
            raise ValueError(f'positions must be one integer per request in [0, {self.capacity})')
        if state.position_id != ids:
            state.position_tensor = torch.tensor(ids, dtype=torch.int32).reshape(self.batch_size, 1).to(self.device)
            state.position_id = ids
        return state.position_tensor
