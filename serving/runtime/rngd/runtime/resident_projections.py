from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.math import binary_add
from furiosa.kernels.common.rms_norm import rms_norm_no_scale_bf16_naive
from furiosa.kernels.common.softmax import softmax_with_sink_exp_sink, softmax_with_sink_normalize
from furiosa.kernels.common.tensor import broadcast_to

from batched_attention import _flattened_slot
from device_attention import _ages, _attention_scores, _convolve, _l2_clip, _relative_indices, _ring_slot, _tap_slots
from paged_attention import _quantize
from paged_projections import project_kv_batch


@tcl.kernel
def _resident_conv(
    hidden: bf16[B,X], residual: bf16[B,H,D], static_taps: bf16[P,H,D], dynamic_taps: bf16[P,H,X],
    tap_indices: i32[B,P], write: i32[B], history: bf16[L,P,H,D], full: tcl.constexpr[bool],
) -> (bf16[B,H,D], bf16[L,P,H,D]):
    Flat = tcl.Axis(L.size * P.size)
    flat_history: bf16[Flat,H,D] = tcl.reshape(history)
    flat_updated: bf16[Flat,H,D] = tcl.scatter(residual, write, Flat, init=flat_history)
    windows: bf16[B,P,H,D] = tcl.gather(flat_updated, tap_indices, Flat)
    if full:
        per_head = einsum_dpe_typed(hidden, dynamic_taps, [B,P,H], tcl.bf16)
        channel_taps: bf16[B,P,H,D] = broadcast_to(per_head, [B,P,H,D])
        request_taps: bf16[B,P,H,D] = broadcast_to(static_taps, [B,P,H,D])
        taps: f32[B,P,H,D] = binary_add(request_taps, channel_taps, output_type=tcl.f32)
        mixed: bf16[B,H,D] = _convolve(windows, taps, residual, P, 1.0 / 3.0)
    else:
        mixed: bf16[B,H,D] = _convolve(windows, static_taps, residual, P, 5.0**-0.5)
    updated: bf16[L,P,H,D] = tcl.reshape(flat_updated)
    return mixed, updated


@tcl.kernel
def _append_resident_kv(
    key_input: bf16[B,X], val_input: bf16[B,X], pos: i32[B,T], kv_proj: bf16[A,H,D,X],
    k_taps: bf16[P,H,D], v_taps: bf16[P,H,D], k_dynamic: bf16[P,H,X], v_dynamic: bf16[P,H,X],
    k_history: tcl.MutTensor[tcl.bf16, [L,P,H,D]], v_history: tcl.MutTensor[tcl.bf16, [L,P,H,D]],
    k_cache: tcl.MutTensor[KVType, [S,H,D]], v_cache: tcl.MutTensor[KVType, [S,H,D]],
    lanes: i32[B], write: i32[B], KVType: tcl.ElementType,
    full: tcl.constexpr[bool], shared: tcl.constexpr[bool],
) -> (bf16[B,H,D], KVType[B,H,D], KVType[B,H,D]):
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size == 4)
    key_raw, value_raw = project_kv_batch(key_input, val_input, kv_proj, shared)
    row_pos: i32[B] = tcl.reshape(pos)
    lags: i32[P] = tcl.arange(P)
    taps: i32[B,P] = _tap_slots(row_pos, lags)
    tap_indices: i32[B,P] = _flattened_slot(lanes, taps, 4)
    slot: i32[B,T] = _ring_slot(pos, 3)
    slot_index: i32[B,T] = _flattened_slot(lanes, slot, 4)
    conv_write: i32[B] = tcl.reshape(slot_index)
    k_mixed, next_k_history = _resident_conv(key_input, key_raw, k_taps, k_dynamic, tap_indices, conv_write, k_history, full)
    v_mixed, next_v_history = _resident_conv(val_input, value_raw, v_taps, v_dynamic, tap_indices, conv_write, v_history, full)
    k_history.copy_(next_k_history)
    v_history.copy_(next_v_history)
    key: bf16[B,H,D] = _l2_clip(k_mixed, D)
    value: bf16[B,H,D] = rms_norm_no_scale_bf16_naive(v_mixed, [D], 1.e-6, 128.0)
    if KVType == tcl.f8_e4:
        key_rows: KVType[B,H,D] = _quantize(key)
        val_rows: KVType[B,H,D] = _quantize(value)
    else:
        key_rows = key
        val_rows = value
    next_k: KVType[S,H,D] = tcl.scatter(key_rows, write, S, init=k_cache)
    next_v: KVType[S,H,D] = tcl.scatter(val_rows, write, S, init=v_cache)
    k_cache.copy_(next_k)
    v_cache.copy_(next_v)
    return key, key_rows, val_rows


@tcl.kernel
def append_resident_kv(
    key_input: bf16[B,X], val_input: bf16[B,X], pos: i32[B,T], kv_proj: bf16[A,H,D,X],
    k_taps: bf16[P,H,D], v_taps: bf16[P,H,D], k_dynamic: bf16[P,H,X], v_dynamic: bf16[P,H,X],
    k_history: tcl.MutTensor[tcl.bf16, [L,P,H,D]], v_history: tcl.MutTensor[tcl.bf16, [L,P,H,D]],
    k_cache: tcl.MutTensor[KVType, [S,H,D]], v_cache: tcl.MutTensor[KVType, [S,H,D]],
    lanes: i32[B], write: i32[B], KVType: tcl.ElementType,
    full: tcl.constexpr[bool], shared: tcl.constexpr[bool],
) -> bf16[B,H,D]:
    key, _, _ = _append_resident_kv(key_input, val_input, pos, kv_proj, k_taps, v_taps, k_dynamic, v_dynamic,
                                   k_history, v_history, k_cache, v_cache, lanes, write, KVType, full, shared)
    return key


@tcl.kernel
def append_resident_kv_rows(
    key_input: bf16[B,X], val_input: bf16[B,X], pos: i32[B,T], kv_proj: bf16[A,H,D,X],
    k_taps: bf16[P,H,D], v_taps: bf16[P,H,D], k_dynamic: bf16[P,H,X], v_dynamic: bf16[P,H,X],
    k_history: tcl.MutTensor[tcl.bf16, [L,P,H,D]], v_history: tcl.MutTensor[tcl.bf16, [L,P,H,D]],
    k_cache: tcl.MutTensor[KVType, [S,H,D]], v_cache: tcl.MutTensor[KVType, [S,H,D]],
    lanes: i32[B], write: i32[B], KVType: tcl.ElementType,
    full: tcl.constexpr[bool], shared: tcl.constexpr[bool],
) -> (KVType[B,H,D], KVType[B,H,D]):
    _, keys, values = _append_resident_kv(key_input, val_input, pos, kv_proj, k_taps, v_taps, k_dynamic, v_dynamic,
                                         k_history, v_history, k_cache, v_cache, lanes, write, KVType, full, shared)
    return keys, values


@tcl.kernel
def attend_resident_sliding(
    q: bf16[B,H,G,D], relative: bf16[B,H,G,R], sink: bf16[B,H,G],
    pos: i32[B], rel_bank: bf16[E,R], lanes: i32[B], keys: bf16[L,S,H,D], values: bf16[L,S,H,D],
    capacity_mask: tcl.constexpr[int],
) -> bf16[B,H,G,D]:
    slots: i32[S] = tcl.arange(S)
    ages: i32[B,S] = _ages(pos, slots)
    relative_indices: i32[B,S] = _relative_indices(ages, True, capacity_mask)
    profiles: bf16[B,S,R] = tcl.gather(rel_bank, relative_indices, E)
    k_active: bf16[B,S,H,D] = tcl.gather(keys, lanes, L)
    v_active: bf16[B,S,H,D] = tcl.gather(values, lanes, L)
    qk = einsum_dpe_typed(q, k_active, [B,H,G,S], tcl.f32)
    bias = einsum_dpe_typed(relative, profiles, [B,H,G,S], tcl.bf16)
    masked: f32[B,H,G,S] = _attention_scores(qk, bias, ages)
    exp_sink: f32[B,H,G] = softmax_with_sink_exp_sink(masked, sink, [S])
    prob: bf16[B,H,G,S] = softmax_with_sink_normalize(masked, sink, exp_sink, [S])
    return einsum_dpe_typed(prob, v_active, [B,H,G,D], tcl.bf16)

from paged_projections import narrow_query,narrow_output
@tcl.kernel
def slide_finish(hidden:bf16[B,X],pos:i32[B],packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],
                 bank:bf16[E,R],w:bf16[X,H,G,D],lanes:i32[B],keys:bf16[L,S,H,D],values:bf16[L,S,H,D],
                 capacity_mask:tcl.constexpr[int])->bf16[B,X]:
    q,r,sink,gate=narrow_query(hidden,pos,packed,qg,rg,False)
    attended=attend_resident_sliding(q,r,sink,pos,bank,lanes,keys,values,capacity_mask)
    return narrow_output(attended,gate,w)
