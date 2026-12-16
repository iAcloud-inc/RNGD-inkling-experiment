from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.kernels.common.contract import einsum_dpe_typed

from batched_attention import _packed_query_batch
from device_attention import _gate_output
from paged_projections import _normalize_query_batch
from resident_projections import _append_resident_kv


@tcl.kernel
def append_narrow_query(
    key_input: bf16[B,X], val_input: bf16[B,X], pos: i32[B,T], kv_proj: bf16[A,H,D,X],
    k_taps: bf16[P,H,D], v_taps: bf16[P,H,D], k_dynamic: bf16[P,H,X], v_dynamic: bf16[P,H,X],
    k_history: tcl.MutTensor[tcl.bf16, [L,P,H,D]], v_history: tcl.MutTensor[tcl.bf16, [L,P,H,D]],
    k_cache: tcl.MutTensor[KVType, [S,H,D]], v_cache: tcl.MutTensor[KVType, [S,H,D]],
    lanes: i32[B], write: i32[B], hidden: bf16[B,X], positions: i32[B], packed: bf16[Q,X],
    q_gain: bf16[H,G,D], r_gain: bf16[H,G,R], KVType: tcl.ElementType,
    full: tcl.constexpr[bool], shared: tcl.constexpr[bool],
) -> (bf16[B,H,D], bf16[B,H,G,D], bf16[B,H,G,R], bf16[B,H,G], bf16[B,H,G,D]):
    """append_resident_kv followed by narrow_query in one task (full-attention visit, batch decode)."""
    key, _, _ = _append_resident_kv(key_input, val_input, pos, kv_proj, k_taps, v_taps, k_dynamic, v_dynamic,
                                    k_history, v_history, k_cache, v_cache, lanes, write, KVType, full, shared)
    q, r, sink, gate = _packed_query_batch(hidden, packed, H, G, D, R)
    query, relative = _normalize_query_batch(q, r, positions, q_gain, r_gain, full)
    return key, query, relative, sink, gate


@tcl.kernel
def join_narrow_output(first: bf16[O,H,G,D], second: bf16[O,H,G,D], gate: bf16[B,H,G,D],
                       out_proj: bf16[X,H,G,D]) -> bf16[B,X]:
    """experts_join of the two per-lane attention rows followed by narrow_output in one task."""
    attended: bf16[B,H,G,D] = tcl.concat([first, second], output_axis_at=(B, 0))
    gated: bf16[B,H,G,D] = _gate_output(attended, gate)
    return einsum_dpe_typed(gated, out_proj, [B,X], tcl.bf16)
