from __future__ import annotations

import os

import furiosa.tcl as tcl
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.math import binary_mul
from furiosa.kernels.common.rms_norm import rms_norm_no_scale_bf16_naive
from furiosa.kernels.common.softmax import softmax_with_sink_exp_sink, softmax_with_sink_normalize
from furiosa.kernels.common.tensor import broadcast_to

from batched_attention import _packed_query_batch
from device_attention import (
    QK_THRESHOLD, REL_THRESHOLD, _ages, _attention_scores, _gate_output, _l2_clip,
    _position_log_scale, _relative_indices, _ring_slot, _scaled_l2_clip, _tap_slots, _update_conv,
)
from paged_attention import _quantize





QUERY_PAD_WIDTH = int(os.environ.get("INKLING_QUERY_PAD_WIDTH", "128"))

OUTPUT_PAD_WIDTH = 32


@tcl.tensor_operation
def _pad_rows(indices, limit):
    return tcl.operation.mini(indices, limit)


@tcl.kernel
def _normalize_query_batch(
    q_raw: bf16[B, H, G, D], r_raw: bf16[B, H, G, R], positions: i32[B],
    q_gain: bf16[H, G, D], r_gain: bf16[H, G, R], full: tcl.constexpr[bool],
) -> (bf16[B,H,G,D], bf16[B,H,G,R]):
    query: bf16[B, H, G, D] = _scaled_l2_clip(q_raw, q_gain, D, QK_THRESHOLD)
    relative: bf16[B, H, G, R] = _scaled_l2_clip(r_raw, r_gain, R, REL_THRESHOLD)
    if full:
        scale: f32[B] = _position_log_scale(positions)
        q_scale: f32[B, H, G, D] = broadcast_to(scale, [B, H, G, D])
        r_scale: f32[B, H, G, R] = broadcast_to(scale, [B, H, G, R])
        q_scaled: bf16[B, H, G, D] = binary_mul(query, q_scale, output_type=tcl.bf16)
        r_scaled: bf16[B, H, G, R] = binary_mul(relative, r_scale, output_type=tcl.bf16)
        return q_scaled, r_scaled
    return query, relative


@tcl.kernel
def project_query_batch(
    hidden: bf16[B, X], positions: i32[B], packed: bf16[P, X],
    q_gain: bf16[H, G, D], r_gain: bf16[H, G, R], full: tcl.constexpr[bool],
) -> (bf16[B, H, G, D], bf16[B, H, G, R], bf16[B, H, G], bf16[B, H, G, D]):
    """Project a fixed row count so one row cannot depend on batch width.

    The einsum used to see B rows, and the NPU picks a different reduction
    order per row count, so identical rows projected differently at width 4
    versus width 8 (H4). Padding up to QUERY_PAD_WIDTH rows and slicing back to
    B before the row-wise normalisation removes the width from the maths and
    keeps the full-layer log-scale path on the operand positions.
    """
    Pad = tcl.Axis(QUERY_PAD_WIDTH)
    One = tcl.Axis(1)
    Source = tcl.Axis(B.size + 1)
    blank: tcl.MutTensor[tcl.bf16, [One, X]] = tcl.full(0.0)
    source: bf16[Source, X] = tcl.concat([hidden, blank], output_axis_at=(Source, 0))
    wanted: i32[Pad] = tcl.arange(Pad)
    rows: i32[Pad] = _pad_rows(wanted, B.size - 1)
    padded: bf16[Pad, X] = tcl.gather(source, rows, Source)
    q_raw, r_raw, sink, gate = _packed_query_batch(padded, packed, H, G, D, R)
    q_rows: bf16[B, H, G, D] = tcl.slice(q_raw, Pad, 0)
    r_rows: bf16[B, H, G, R] = tcl.slice(r_raw, Pad, 0)
    sink_rows: bf16[B, H, G] = tcl.slice(sink, Pad, 0)
    gate_rows: bf16[B, H, G, D] = tcl.slice(gate, Pad, 0)
    query, relative = _normalize_query_batch(q_rows, r_rows, positions, q_gain, r_gain, full)
    return query, relative, sink_rows, gate_rows


@tcl.kernel
def project_sharded_query_batch(
    hidden: bf16[B, X], positions: i32[B], packed: bf16[C, P, X],
    q_gain: bf16[H, G, D], r_gain: bf16[H, G, R], full: tcl.constexpr[bool],
) -> (bf16[B, H, G, D], bf16[B, H, G, R], bf16[B, H, G], bf16[B, H, G, D]):
    Shard = tcl.Axis(H.size.div_exact(C.size))
    QRows = tcl.Axis(Shard.size * G.size * D.size)
    RRows = tcl.Axis(Shard.size * G.size * R.size)
    SRows = tcl.Axis(Shard.size * G.size)
    tcl.static_assert(P.size == 2 * QRows.size + RRows.size + 16)
    layout = tcl.context(layout={tcl.Cluster: C})
    result: bf16[B, C, P] = einsum_dpe_typed(hidden, packed, [B, C, P], tcl.bf16, compiler_hints=layout)
    q_flat: bf16[B, C, QRows] = tcl.slice(result, P, 0, output_axis=QRows)
    r_flat: bf16[B, C, RRows] = tcl.slice(result, P, QRows.size, output_axis=RRows)
    sink_flat: bf16[B, C, SRows] = tcl.slice(result, P, QRows.size + RRows.size, output_axis=SRows)
    gate_flat: bf16[B, C, QRows] = tcl.slice(result, P, QRows.size + RRows.size + 16, output_axis=QRows)
    q: bf16[B, H, G, D] = tcl.reshape(q_flat)
    relative: bf16[B, H, G, R] = tcl.reshape(r_flat)
    sink: bf16[B, H, G] = tcl.reshape(sink_flat)
    gate: bf16[B, H, G, D] = tcl.reshape(gate_flat)
    query, relative = _normalize_query_batch(q, relative, positions, q_gain, r_gain, full)
    return query, relative, sink, gate


@tcl.kernel
def project_kv_batch(
    key_input: bf16[B, X], val_input: bf16[B, X], kv_proj: bf16[A, H, D, X],
    shared: tcl.constexpr[bool],
) -> (bf16[B, H, D], bf16[B, H, D]):
    if shared:
        pair = einsum_dpe_typed(key_input, kv_proj, [B, A, H, D], tcl.bf16)
        key: bf16[B, H, D] = tcl.slice(pair, A, 0)
        value: bf16[B, H, D] = tcl.slice(pair, A, 1)
    else:
        key_weight: bf16[H, D, X] = tcl.slice(kv_proj, A, 0)
        val_weight: bf16[H, D, X] = tcl.slice(kv_proj, A, 1)
        key = einsum_dpe_typed(key_input, key_weight, [B, H, D], tcl.bf16)
        value = einsum_dpe_typed(val_input, val_weight, [B, H, D], tcl.bf16)
    return key, value


@tcl.kernel
def _projected_cache_rows(
    key_input: bf16[X], val_input: bf16[X], key: bf16[H, D], value: bf16[H, D], pos: i32[T],
    k_taps: bf16[P, H, D], v_taps: bf16[P, H, D], k_dynamic: bf16[P, H, X], v_dynamic: bf16[P, H, X],
    k_history: tcl.MutTensor[tcl.bf16, [P, H, D]], v_history: tcl.MutTensor[tcl.bf16, [P, H, D]],
    KVType: tcl.ElementType, full: tcl.constexpr[bool],
) -> (KVType[T, H, D], KVType[T, H, D], bf16[H, D]):
    tcl.static_assert(T.size == 1)
    scalar: tcl.Tensor[tcl.i32, []] = tcl.reshape(pos)
    lags: i32[P] = tcl.arange(P)
    tap_index: i32[P] = _tap_slots(scalar, lags)
    conv_slot: i32[T] = _ring_slot(pos, 3)
    k_mixed = _update_conv(key_input, key, k_taps, k_dynamic, tap_index, conv_slot, k_history, full)
    v_mixed = _update_conv(val_input, value, v_taps, v_dynamic, tap_index, conv_slot, v_history, full)
    clipped: bf16[H, D] = _l2_clip(k_mixed, D)
    normalized: bf16[H, D] = rms_norm_no_scale_bf16_naive(v_mixed, [D], 1.e-6, 128.0)
    keys: bf16[T, H, D] = tcl.reshape(clipped)
    values: bf16[T, H, D] = tcl.reshape(normalized)
    if KVType == tcl.f8_e4:
        out_keys: KVType[T, H, D] = _quantize(keys)
        out_values: KVType[T, H, D] = _quantize(values)
    else:
        out_keys, out_values = keys, values
    return out_keys, out_values, clipped


@tcl.kernel
def append_projected_kv(
    key_input: bf16[X], val_input: bf16[X], key: bf16[H, D], value: bf16[H, D], pos: i32[T],
    k_taps: bf16[P, H, D], v_taps: bf16[P, H, D], k_dynamic: bf16[P, H, X], v_dynamic: bf16[P, H, X],
    k_history: tcl.MutTensor[tcl.bf16, [P, H, D]], v_history: tcl.MutTensor[tcl.bf16, [P, H, D]],
    k_row: tcl.MutTensor[KVType, [T, H, D]], v_row: tcl.MutTensor[KVType, [T, H, D]],
    KVType: tcl.ElementType, full: tcl.constexpr[bool],
) -> bf16[H, D]:
    keys, values, clipped = _projected_cache_rows(key_input, val_input, key, value, pos, k_taps, v_taps,
                                                 k_dynamic, v_dynamic, k_history, v_history, KVType, full)
    k_row.copy_(keys)
    v_row.copy_(values)
    return clipped


@tcl.kernel
def append_projected_cache(
    key_input: bf16[X], val_input: bf16[X], key: bf16[H, D], value: bf16[H, D], pos: i32[T],
    k_taps: bf16[P, H, D], v_taps: bf16[P, H, D], k_dynamic: bf16[P, H, X], v_dynamic: bf16[P, H, X],
    k_history: tcl.MutTensor[tcl.bf16, [P, H, D]], v_history: tcl.MutTensor[tcl.bf16, [P, H, D]],
    k_cache: tcl.MutTensor[KVType, [S, H, D]], v_cache: tcl.MutTensor[KVType, [S, H, D]],
    slot: i32[T], KVType: tcl.ElementType, full: tcl.constexpr[bool],
) -> bf16[H, D]:
    keys, values, clipped = _projected_cache_rows(key_input, val_input, key, value, pos, k_taps, v_taps,
                                                 k_dynamic, v_dynamic, k_history, v_history, KVType, full)
    key_update: KVType[S, H, D] = tcl.scatter(keys, slot, S, init=k_cache)
    value_update: KVType[S, H, D] = tcl.scatter(values, slot, S, init=v_cache)
    k_cache.copy_(key_update)
    v_cache.copy_(value_update)
    return clipped


@tcl.kernel
def sliding_projected_attention(
    q: bf16[H, G, D], relative: bf16[H, G, R], sink: bf16[H, G],
    pos: i32[T], rel_bank: bf16[E, R], keys: bf16[S, H, D], values: bf16[S, H, D],
    capacity_mask: tcl.constexpr[int],
) -> bf16[H, G, D]:
    tcl.static_assert(T.size == 1)
    scalar: tcl.Tensor[tcl.i32, []] = tcl.reshape(pos)
    slots: i32[S] = tcl.arange(S)
    ages: i32[S] = _ages(scalar, slots)
    relative_indices: i32[S] = _relative_indices(ages, True, capacity_mask)
    profiles: bf16[S, R] = tcl.gather(rel_bank, relative_indices, E)
    qk = einsum_dpe_typed(q, keys, [H, G, S], tcl.f32)
    bias = einsum_dpe_typed(relative, profiles, [H, G, S], tcl.bf16)
    masked: f32[H, G, S] = _attention_scores(qk, bias, ages)
    exp_sink: f32[H, G] = softmax_with_sink_exp_sink(masked, sink, [S])
    prob: bf16[H, G, S] = softmax_with_sink_normalize(masked, sink, exp_sink, [S])
    return einsum_dpe_typed(prob, values, [H, G, D], tcl.bf16)


@tcl.kernel
def sliding_append_attention(
    key_input: bf16[X], val_input: bf16[X], key: bf16[H, D], value: bf16[H, D], pos: i32[T],
    k_taps: bf16[P, H, D], v_taps: bf16[P, H, D], k_dynamic: bf16[P, H, X], v_dynamic: bf16[P, H, X],
    k_history: tcl.MutTensor[tcl.bf16, [P, H, D]], v_history: tcl.MutTensor[tcl.bf16, [P, H, D]],
    k_cache: tcl.MutTensor[tcl.bf16, [S, H, D]], v_cache: tcl.MutTensor[tcl.bf16, [S, H, D]],
    slot: i32[T], q: bf16[H, G, D], relative: bf16[H, G, R], sink: bf16[H, G], rel_bank: bf16[E, R],
    capacity_mask: tcl.constexpr[int],
) -> bf16[H, G, D]:
    _ = append_projected_cache(key_input, val_input, key, value, pos, k_taps, v_taps, k_dynamic, v_dynamic,
                               k_history, v_history, k_cache, v_cache, slot, tcl.bf16, False)
    return sliding_projected_attention(q, relative, sink, pos, rel_bank, k_cache, v_cache, capacity_mask)


@tcl.kernel
def output_projection_batch(
    attended: bf16[B, H, G, D], gate: bf16[B, H, G, D], out_proj: bf16[X, H, G, D],
) -> bf16[B, X]:
    """Keep the final projection on a fixed row count for width-independent logits."""
    Pad = tcl.Axis(OUTPUT_PAD_WIDTH)
    One = tcl.Axis(1)
    Source = tcl.Axis(B.size + 1)
    blank: tcl.MutTensor[tcl.bf16, [One, H, G, D]] = tcl.full(0.0)
    gate_blank: tcl.MutTensor[tcl.bf16, [One, H, G, D]] = tcl.full(0.0)
    source: bf16[Source, H, G, D] = tcl.concat([attended, blank], output_axis_at=(Source, 0))
    gate_source: bf16[Source, H, G, D] = tcl.concat([gate, gate_blank], output_axis_at=(Source, 0))
    wanted: i32[Pad] = tcl.arange(Pad)
    rows: i32[Pad] = _pad_rows(wanted, B.size - 1)
    padded: bf16[Pad, H, G, D] = tcl.gather(source, rows, Source)
    padded_gate: bf16[Pad, H, G, D] = tcl.gather(gate_source, rows, Source)
    gated: bf16[Pad, H, G, D] = _gate_output(padded, padded_gate)
    out: bf16[Pad, X] = einsum_dpe_typed(gated, out_proj, [Pad, X], tcl.bf16)
    rows_out: bf16[B, X] = tcl.slice(out, Pad, 0)
    return rows_out


@tcl.kernel
def project_query_without_gate(
    hidden: bf16[B, X], positions: i32[B], weight: bf16[P, X],
    q_gain: bf16[H, G, D], r_gain: bf16[H, G, R], full: tcl.constexpr[bool],
) -> (bf16[B, H, G, D], bf16[B, H, G, R], bf16[B, H, G]):
    Q = tcl.Axis(H.size * G.size * D.size)
    Rel = tcl.Axis(H.size * G.size * R.size)
    Sink = tcl.Axis(H.size * G.size)
    tcl.static_assert(P.size == Q.size + Rel.size + 32)
    raw: bf16[B, P] = einsum_dpe_typed(hidden, weight, [B, P], tcl.bf16)
    q_flat: bf16[B, Q] = tcl.slice(raw, P, 0, output_axis=Q)
    r_flat: bf16[B, Rel] = tcl.slice(raw, P, Q.size, output_axis=Rel)
    s_flat: bf16[B, Sink] = tcl.slice(raw, P, Q.size + Rel.size, output_axis=Sink)
    q: bf16[B, H, G, D] = tcl.reshape(q_flat)
    relative: bf16[B, H, G, R] = tcl.reshape(r_flat)
    sink: bf16[B, H, G] = tcl.reshape(s_flat)
    normalized_q, normalized_r = _normalize_query_batch(q, relative, positions, q_gain, r_gain, full)
    return normalized_q, normalized_r, sink


@tcl.kernel
def project_gate_and_output(
    hidden: bf16[B, X], attended: bf16[B, H, G, D],
    gate_weight: bf16[Q, X], out_weight: bf16[X, H, G, D],
) -> bf16[B, X]:
    gate_flat: bf16[B, Q] = einsum_dpe_typed(hidden, gate_weight, [B, Q], tcl.bf16)
    gate: bf16[B, H, G, D] = tcl.reshape(gate_flat)
    return output_projection_batch(attended, gate, out_weight)

@tcl.kernel
def narrow_query(hidden:bf16[B,X],positions:i32[B],packed:bf16[P,X],
                 q_gain:bf16[H,G,D],r_gain:bf16[H,G,R],full:tcl.constexpr[bool])->(bf16[B,H,G,D],bf16[B,H,G,R],bf16[B,H,G],bf16[B,H,G,D]):
    q,r,sink,gate=_packed_query_batch(hidden,packed,H,G,D,R)
    query,relative=_normalize_query_batch(q,r,positions,q_gain,r_gain,full)
    return query,relative,sink,gate

@tcl.kernel
def narrow_output(attended:bf16[B,H,G,D],gate:bf16[B,H,G,D],out_proj:bf16[X,H,G,D])->bf16[B,X]:
    gated:bf16[B,H,G,D]=_gate_output(attended,gate)
    return einsum_dpe_typed(gated,out_proj,[B,X],tcl.bf16)
