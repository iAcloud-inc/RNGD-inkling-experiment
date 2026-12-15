from __future__ import annotations

import furiosa.tcl as tcl

from batched_attention import _attend_batch, _project_kv_batch


@tcl.kernel
def dense_kv_gqa(
    q: bf16[B,X], k: bf16[B,X], v: bf16[B,X], pos: i32[B,T],
    kv_proj: bf16[A,H,D,X], k_taps: bf16[L,H,D], v_taps: bf16[L,H,D],
    k_dynamic: bf16[L,H,X], v_dynamic: bf16[L,H,X],
    k_history: tcl.MutTensor[tcl.bf16,[B,L,H,D]], v_history: tcl.MutTensor[tcl.bf16,[B,L,H,D]],
    packed: bf16[P,X], q_gain: bf16[H,G,D], rel_gain: bf16[H,G,R], rel_bank: bf16[E,R],
    o_proj: bf16[X,H,G,D],
    keys: tcl.MutTensor[tcl.bf16,[S,B,H,D]], values: tcl.MutTensor[tcl.bf16,[S,B,H,D]],
    capacity_mask: tcl.constexpr[int], sliding: tcl.constexpr[bool], shared: tcl.constexpr[bool],
) -> bf16[B,X]:
    _project_kv_batch(k, v, pos, kv_proj, k_taps, v_taps, k_dynamic, v_dynamic,
                      k_history, v_history, keys, values, capacity_mask, not sliding, shared)
    return _attend_batch(q, pos, packed, q_gain, rel_gain, rel_bank, o_proj,
                         keys, values, capacity_mask, sliding)


def specialization(weights, width, length):
    return dict(B=width, X=2304, T=1, A=2, L=4, H=8, D=128,
                P=weights.query[0].shape[0], G=3, R=16, E=1025, S=length)
