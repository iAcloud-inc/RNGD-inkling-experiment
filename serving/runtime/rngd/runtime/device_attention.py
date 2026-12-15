from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import furiosa.tcl as tcl
import furiosa.torch as ft
import torch
import inkling_profile as profile
from inkling_compile import compile_tcl_module
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.math import binary_add, binary_mul
from furiosa.kernels.common.rms_norm import rms_norm_no_scale_bf16_naive
from furiosa.kernels.common.softmax import softmax_with_sink_exp_sink, softmax_with_sink_normalize
from furiosa.kernels.common.tensor import broadcast_to
from safetensors import safe_open

HIDDEN = 2304
KV_HEADS = 8
GROUPS = 3
HEAD_DIM = 128
REL_DIM = 16
REL_EXTENT = 1024
TAPS = 4
QK_THRESHOLD = 22.627416997969522
REL_THRESHOLD = 8.0
SCALE = HEAD_DIM**-0.5
FULL_LAYERS = frozenset((5, 11, 17, 23))
VIRTUAL_LAYERS = (*range(24), *range(6, 18), *range(6, 18))
DTYPE = torch.bfloat16


@tcl.tensor_operation
def _position_log_scale(position):
    value = tcl.operation.to_float(position)
    one_indexed = tcl.operation.addf(value, 1.0)
    normalized = tcl.operation.mulf(one_indexed, 1.0 / 8192.0)
    bounded = tcl.operation.maxf(normalized, 1.0)
    logged = tcl.operation.log(bounded)
    scaled = tcl.operation.mulf(logged, 0.1)
    return tcl.operation.addf(scaled, 1.0)


@tcl.tensor_operation
def _ring_slot(position, mask):
    return tcl.operation.bit_andi(position, mask)


@tcl.tensor_operation
def _tap_slots(position, lag):
    age = tcl.operation.subi(position, lag)
    return tcl.operation.bit_andi(age, 3)


@tcl.tensor_operation
def _ages(position, slots):
    return tcl.operation.subi(position, slots)


@tcl.tensor_operation
def _relative_indices(ages, sliding, capacity_mask):
    if sliding:
        return tcl.operation.bit_andi(ages, capacity_mask)
    nonnegative = tcl.operation.maxi(ages, 0)
    return tcl.operation.mini(nonnegative, REL_EXTENT)


@tcl.tensor_operation
def _scaled_l2_clip(states, gain, axis, threshold):
    scaled = tcl.operation.mulf(states, gain)
    sq = tcl.operation.mulf(scaled, scaled)
    var = tcl.operation.reduce(sq, axes=[axis], op=tcl.Addf)
    length = tcl.operation.sqrt(var)
    nonzero = tcl.operation.addf(length, 1.e-6)
    factor = tcl.operation.divf(threshold, nonzero)
    clamped = tcl.operation.minf(factor, 1.0)
    value = tcl.operation.mulf(scaled, clamped)
    return tcl.commit.typecast(value, tcl.bf16)


@tcl.tensor_operation
def _l2_clip(states, axis):
    sq = tcl.operation.mulf(states, states)
    var = tcl.operation.reduce(sq, axes=[axis], op=tcl.Addf)
    length = tcl.operation.sqrt(var)
    nonzero = tcl.operation.addf(length, 1.e-6)
    factor = tcl.operation.divf(QK_THRESHOLD, nonzero)
    clamped = tcl.operation.minf(factor, 1.0)
    value = tcl.operation.mulf(states, clamped)
    return tcl.commit.typecast(value, tcl.bf16)


@tcl.tensor_operation
def _convolve(history, weights, residual, taps, gain):
    products = tcl.operation.mulf(history, weights)
    mixed = tcl.operation.reduce(products, axes=[taps], op=tcl.Addf)
    merged = tcl.operation.addf(mixed, residual)
    normalized = tcl.operation.mulf(merged, gain)
    return tcl.commit.typecast(normalized, tcl.bf16)


@tcl.kernel
def _update_conv(
    hidden: bf16[X],
    residual: bf16[H, D],
    static_taps: bf16[P, H, D],
    dynamic_taps: bf16[P, H, X],
    tap_slots: i32[P],
    conv_slot: i32[T],
    history: tcl.MutTensor[tcl.bf16, [P, H, D]],
    dynamic: tcl.constexpr[bool],
) -> bf16[H, D]:
    tcl.static_assert(T.size == 1)
    update: bf16[T, H, D] = tcl.reshape(residual)
    updated: bf16[P, H, D] = tcl.scatter(update, conv_slot, P, init=history)
    windows: bf16[P, H, D] = tcl.gather(updated, tap_slots, P)
    if dynamic:
        per_head = einsum_dpe_typed(hidden, dynamic_taps, [P, H], tcl.bf16)
        per_channel: bf16[P, H, D] = broadcast_to(per_head, [P, H, D])
        taps: f32[P, H, D] = binary_add(static_taps, per_channel, output_type=tcl.f32)
        result: bf16[H, D] = _convolve(windows, taps, residual, P, 1.0 / 3.0)
    else:
        result: bf16[H, D] = _convolve(windows, static_taps, residual, P, 5.0**-0.5)
    history.copy_(updated)
    return result


@tcl.kernel
def _kv_values(
    key_input: bf16[X],
    val_input: bf16[X],
    pos: i32[T],
    kv_proj: bf16[A,H,D,X],
    k_taps: bf16[P, H, D],
    v_taps: bf16[P, H, D],
    k_dynamic: bf16[P, H, X],
    v_dynamic: bf16[P, H, X],
    k_history: tcl.MutTensor[tcl.bf16, [P, H, D]],
    v_history: tcl.MutTensor[tcl.bf16, [P, H, D]],
    dynamic: tcl.constexpr[bool],
    shared: tcl.constexpr[bool],
) -> (bf16[H, D], bf16[H, D]):
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size == 4)
    scalar: tcl.Tensor[tcl.i32, []] = tcl.reshape(pos)
    lags: i32[P] = tcl.arange(P)
    tap_index: i32[P] = _tap_slots(scalar, lags)
    conv_slot: i32[T] = _ring_slot(pos, 3)
    if shared:
        pair = einsum_dpe_typed(key_input, kv_proj, [A,H,D], tcl.bf16)
        kr: bf16[H,D] = tcl.slice(pair, A, 0)
        vr: bf16[H,D] = tcl.slice(pair, A, 1)
    else:
        key_weight: bf16[H,D,X] = tcl.slice(kv_proj, A, 0)
        val_weight: bf16[H,D,X] = tcl.slice(kv_proj, A, 1)
        kr = einsum_dpe_typed(key_input, key_weight, [H,D], tcl.bf16)
        vr = einsum_dpe_typed(val_input, val_weight, [H,D], tcl.bf16)
    k_mixed = _update_conv(key_input, kr, k_taps, k_dynamic, tap_index, conv_slot, k_history, dynamic)
    v_mixed = _update_conv(val_input, vr, v_taps, v_dynamic, tap_index, conv_slot, v_history, dynamic)
    k: bf16[H, D] = _l2_clip(k_mixed, D)
    v: bf16[H, D] = rms_norm_no_scale_bf16_naive(v_mixed, [D], 1.e-6, 128.0)
    return k, v


@tcl.kernel
def _project_kv_row(
    key_input: bf16[X], val_input: bf16[X], pos: i32[T], kv_proj: bf16[A,H,D,X],
    k_taps: bf16[P,H,D], v_taps: bf16[P,H,D], k_dynamic: bf16[P,H,X], v_dynamic: bf16[P,H,X],
    k_history: tcl.MutTensor[tcl.bf16, [P,H,D]], v_history: tcl.MutTensor[tcl.bf16, [P,H,D]],
    k_row: tcl.MutTensor[tcl.bf16, [T,H,D]], v_row: tcl.MutTensor[tcl.bf16, [T,H,D]],
    dynamic: tcl.constexpr[bool], shared: tcl.constexpr[bool],
) -> bf16[H,D]:
    k, v = _kv_values(key_input, val_input, pos, kv_proj, k_taps, v_taps, k_dynamic, v_dynamic,
                      k_history, v_history, dynamic, shared)
    keys: bf16[T,H,D] = tcl.reshape(k)
    values: bf16[T,H,D] = tcl.reshape(v)
    k_row.copy_(keys)
    v_row.copy_(values)
    return k


@tcl.tensor_operation
def _scale_logits(scores):
    result = tcl.operation.mulf(scores, SCALE)
    return tcl.commit.typecast(result, tcl.bf16)


@tcl.tensor_operation
def _mask_logits(scores, relative, ages):
    with_bias = tcl.operation.addf(scores, relative)
    masked = tcl.operation.where(ages >= 0, with_bias, tcl.bf16.MIN)
    return tcl.commit.typecast(masked, tcl.bf16)


@tcl.tensor_operation
def _attention_scores(qk, relative, ages):
    scaled = tcl.operation.mulf(qk, SCALE)
    logits = tcl.operation.addf(scaled, relative)
    return tcl.operation.where(ages >= 0, logits, -3.4028234663852886e38)


@tcl.tensor_operation
def _gate_output(attended, gate):
    probability = tcl.operation.sigmoid(gate)
    result = tcl.operation.mulf(attended, probability)
    return tcl.commit.typecast(result, tcl.bf16)


@tcl.kernel
def _packed_query(
    x: bf16[X], packed: bf16[P,X], H: tcl.Axis, G: tcl.Axis, D: tcl.Axis, R: tcl.Axis,
) -> (bf16[H,G,D], bf16[H,G,R], bf16[H,G], bf16[H,G,D]):
    Query = tcl.Axis(H.size * G.size * D.size)
    Relative = tcl.Axis(H.size * G.size * R.size)
    Sink = tcl.Axis(H.size * G.size)
    SinkPadded = tcl.Axis(32)
    tcl.static_assert(P.size == 2 * Query.size + Relative.size + SinkPadded.size)
    result = einsum_dpe_typed(x, packed, [P], tcl.bf16)
    q_flat: bf16[Query] = tcl.slice(result, P, 0, output_axis=Query)
    r_flat: bf16[Relative] = tcl.slice(result, P, Query.size, output_axis=Relative)
    s_flat: bf16[Sink] = tcl.slice(result, P, Query.size + Relative.size, output_axis=Sink)
    g_flat: bf16[Query] = tcl.slice(result, P, Query.size + Relative.size + SinkPadded.size, output_axis=Query)
    q: bf16[H,G,D] = tcl.reshape(q_flat)
    relative: bf16[H,G,R] = tcl.reshape(r_flat)
    sink: bf16[H,G] = tcl.reshape(s_flat)
    gate: bf16[H,G,D] = tcl.reshape(g_flat)
    return q, relative, sink, gate


@tcl.kernel
def _attend(
    q_input: bf16[X],
    pos: i32[T],
    packed: bf16[P,X],
    q_gain: bf16[H,G,D],
    rel_gain: bf16[H,G,R],
    rel_bank: bf16[E,R],
    o_proj: bf16[X, H, G, D],
    keys: bf16[S, H, D],
    values: bf16[S, H, D],
    capacity_mask: tcl.constexpr[int],
    sliding: tcl.constexpr[bool],
) -> bf16[X]:
    tcl.static_assert(T.size == 1)
    scalar: tcl.Tensor[tcl.i32, []] = tcl.reshape(pos)
    slots: i32[S] = tcl.arange(S)
    ages: i32[S] = _ages(scalar, slots)
    relative_indices: i32[S] = _relative_indices(ages, sliding, capacity_mask)
    profiles: bf16[S, R] = tcl.gather(rel_bank, relative_indices, E)
    q_raw, r_raw, sink, gate = _packed_query(q_input, packed, H, G, D, R)
    q_clipped: bf16[H, G, D] = _scaled_l2_clip(q_raw, q_gain, D, QK_THRESHOLD)
    r_clipped: bf16[H, G, R] = _scaled_l2_clip(r_raw, rel_gain, R, REL_THRESHOLD)
    if sliding:
        q = q_clipped
        relative = r_clipped
    else:
        log_scale: tcl.Tensor[tcl.f32, []] = _position_log_scale(scalar)
        q: bf16[H, G, D] = binary_mul(q_clipped, log_scale, output_type=tcl.bf16)
        relative: bf16[H, G, R] = binary_mul(r_clipped, log_scale, output_type=tcl.bf16)
    qk = einsum_dpe_typed(q, keys, [H,G,S], tcl.f32)
    bias = einsum_dpe_typed(relative, profiles, [H,G,S], tcl.bf16)
    masked: f32[H,G,S] = _attention_scores(qk, bias, ages)
    exp_sink: f32[H, G] = softmax_with_sink_exp_sink(masked, sink, [S])
    prob: bf16[H, G, S] = softmax_with_sink_normalize(masked, sink, exp_sink, [S])
    attended = einsum_dpe_typed(prob, values, [H, G, D], tcl.bf16)
    gated: bf16[H, G, D] = _gate_output(attended, gate)
    return einsum_dpe_typed(gated, o_proj, [X], tcl.bf16)


@dataclass(frozen=True)
class LayerWeights:
    query: tuple[torch.Tensor, ...]
    key_value: tuple[torch.Tensor, ...]
    sharded_query: torch.Tensor | None = None


@dataclass
class AttentionState:
    """All mutable storage belongs to one request and its 48 virtual layers."""

    caches: tuple[tuple[torch.Tensor, ...] | None, ...]
    owner: object
    position_id: int | tuple[int, ...] = -1
    position_tensor: torch.Tensor | None = None
    position_limit: int | None = None


def _load_weights(checkpoint, device, layer):
    prefix = f'model.llm.layers.{layer}.attn.'
    dynamic = layer in FULL_LAYERS

    def read(name):
        return checkpoint.get_tensor(prefix + name)

    def upload(elements):
        return tuple(x.contiguous().to(device) for x in elements)

    def proj_in(name):
        return read(name).reshape(KV_HEADS, GROUPS, -1, HIDDEN)

    def taps(side):
        if dynamic:
            weights = read(f'{side}_sconv.static_w').reshape(TAPS, KV_HEADS, HEAD_DIM)
            dynamic_weight = read(f'{side}_sconv.weight_proj').reshape(KV_HEADS, TAPS, HIDDEN).transpose(0, 1)
            return weights, dynamic_weight
        weights = read(f'{side}_sconv.weight').reshape(KV_HEADS, HEAD_DIM, TAPS).flip(-1).permute(2, 0, 1)
        return weights, torch.zeros(TAPS, KV_HEADS, HIDDEN, dtype=DTYPE)

    relative_bank = read('rel_logits_proj.proj').transpose(0, 1)
    sentinel = torch.zeros(1, REL_DIM, dtype=DTYPE)
    k_taps, k_dynamic = taps('k')
    v_taps, v_dynamic = taps('v')
    sink = read('attn_sink_proj.weight').reshape(-1, HIDDEN)
    sink_pad = torch.zeros(32 - sink.shape[0], HIDDEN, dtype=sink.dtype)
    query_weight = proj_in('wq_du.weight').reshape(-1, HIDDEN)
    rel_weight = proj_in('wr_du.weight').reshape(-1, HIDDEN)
    gate_weight = proj_in('gate_attn.weight').reshape(-1, HIDDEN)
    packed = torch.cat((query_weight, rel_weight, sink, sink_pad, gate_weight))
    sharded_query = None
    if os.environ.get('INKLING_SHARDED_QUERY') == '1':
        padded_sink = torch.nn.functional.pad(sink.reshape(2, -1, HIDDEN), (0, 0, 0, 4))
        sharded_query = torch.cat((query_weight.reshape(2, -1, HIDDEN), rel_weight.reshape(2, -1, HIDDEN),
                                   padded_sink, gate_weight.reshape(2, -1, HIDDEN)), dim=1).to(device)
    query = upload((packed, read('q_l2_clip.scale').reshape(KV_HEADS, GROUPS, HEAD_DIM),
                    read('rel_l2_clip.scale').reshape(KV_HEADS, GROUPS, REL_DIM),
                    torch.cat((relative_bank, sentinel)),
                    read('wo_ud.weight').reshape(HIDDEN, KV_HEADS, GROUPS, HEAD_DIM)))
    kv_proj = torch.stack([read(key).reshape(KV_HEADS, HEAD_DIM, HIDDEN)
                           for key in ('wk_dv.weight', 'wv_dv.weight')])
    key_value = upload((kv_proj, k_taps, v_taps, k_dynamic, v_dynamic))
    return LayerWeights(query=query, key_value=key_value, sharded_query=sharded_query)


def _cache_length(capacity, sliding):
    return min(capacity, REL_EXTENT) if sliding else capacity


def _allocate_visit_caches(capacity, device, *, batch=None, sliding_only=False):
    """Allocate independent visit views using a single zero upload per cache length."""
    conv_shape = (TAPS, KV_HEADS, HEAD_DIM)
    kv_tail = (KV_HEADS, HEAD_DIM)
    if batch is not None:
        conv_shape = (batch, *conv_shape)
        kv_tail = (batch, *kv_tail)
    caches = [None] * len(VIRTUAL_LAYERS)
    slots_by_length = {}
    for slot, layer in enumerate(VIRTUAL_LAYERS):
        sliding = layer not in FULL_LAYERS
        if sliding or not sliding_only:
            slots_by_length.setdefault(_cache_length(capacity, sliding), []).append(slot)
    count = sum(map(len, slots_by_length.values()))
    histories = torch.zeros((count, 2, *conv_shape), dtype=DTYPE).to(device)
    first = 0
    for length, slots in slots_by_length.items():
        kv = torch.zeros((len(slots), 2, length, *kv_tail), dtype=DTYPE).to(device)
        for i, slot in enumerate(slots):
            caches[slot] = histories[first + i, 0], histories[first + i, 1], kv[i, 0], kv[i, 1]
        first += len(slots)
    return tuple(caches)


def _compile(kernel, inputs, device, *, axes, **constexpr):
    mask = constexpr.get("capacity_mask")
    compiled = compile_tcl_module(kernel, axes, inputs, constexpr=constexpr,
                                  bucket=None if mask is None else mask + 1)
    return profile.call("program_load", compiled.to, device)


class DeviceAttention:
    """Tokenwise sliding and full attention with resident weights and request state."""

    def __init__(self, checkpoint_path, device='furiosa:0', capacity=32):
        if capacity < 2 or capacity & (capacity - 1) or capacity > 1_048_576:
            raise ValueError('capacity must be a power of two between 2 and 1048576')
        self.capacity = capacity
        self.device = torch.device(device)
        if self.device.type != 'furiosa':
            raise ValueError('a Furiosa device is required')
        self._owner = object()
        self._compiled = {}
        self._row_programs = {}
        file = Path(checkpoint_path)
        if file.is_dir():
            file = file / 'model-00001-of-00001.safetensors'
        with safe_open(file, framework='pt', device='cpu') as checkpoint:
            self.weights = {layer: _load_weights(checkpoint, self.device, layer) for layer in range(24)}

    def _programs(self, layer, shared):
        sliding = layer not in FULL_LAYERS
        kv_programs = self._row_programs
        kv_key = ('kv', None, sliding, shared)
        attention_key = ('gqa', sliding)
        if kv_key not in kv_programs or attention_key not in self._compiled:
            vector = torch.empty(HIDDEN, dtype=DTYPE)
            pos = torch.empty(1, dtype=torch.int32)
            length = _cache_length(self.capacity, sliding)
            history = tuple(torch.empty(TAPS, KV_HEADS, HEAD_DIM, dtype=DTYPE) for _ in range(2))
            cache = tuple(torch.empty(length, KV_HEADS, HEAD_DIM, dtype=DTYPE) for _ in range(2))
            weights = self.weights[layer]
            if kv_key not in kv_programs:
                kv_weights = tuple(torch.empty(x.shape, dtype=x.dtype) for x in weights.key_value)
                axes = dict(X=HIDDEN, T=1, A=2, P=TAPS, H=KV_HEADS, D=HEAD_DIM)
                variants = dict(dynamic=not sliding, shared=shared)
                rows = tuple(x[:1] for x in cache)
                kv_programs[kv_key] = _compile(
                    _project_kv_row, (vector, vector.clone(), pos, *kv_weights, *history, *rows),
                    self.device, axes=axes, **variants,
                )
            if attention_key not in self._compiled:
                query = tuple(torch.empty(x.shape, dtype=x.dtype) for x in weights.query)
                self._compiled[attention_key] = _compile(
                    _attend, (vector, pos, *query, *cache), self.device,
                    axes=dict(X=HIDDEN, T=1, P=query[0].shape[0], H=KV_HEADS, G=GROUPS, D=HEAD_DIM,
                              R=REL_DIM, E=REL_EXTENT + 1, S=length),
                    capacity_mask=length - 1, sliding=sliding,
                )
        return kv_programs[kv_key], self._compiled[attention_key]

    def new_state(self, *, sliding_only=False, position_limit=None):
        with profile.span("dense_cache_allocate"):
            caches = _allocate_visit_caches(self.capacity, self.device, sliding_only=sliding_only)
        for layer, cache in zip(VIRTUAL_LAYERS, caches, strict=True):
            if cache is not None:
                profile.allocate("kv_conv", cache[:2])
                profile.allocate("dense_full_kv" if layer in FULL_LAYERS else "sliding_kv", cache[2:])
        return AttentionState(caches=caches, owner=self._owner, position_limit=position_limit)

    def _position(self, state, position):
        limit = state.position_limit or self.capacity
        if not isinstance(position, int) or not 0 <= position < limit:
            raise ValueError(f'position must be an integer in [0, {limit})')
        if state.position_id != position:
            state.position_tensor = torch.tensor([position], dtype=torch.int32).to(self.device)
            state.position_id = position
        return state.position_tensor

    def __call__(self, layer_idx, cache_slot, q_input, k_input, v_input, position, state, *, shared=False):
        if state.owner is not self._owner:
            raise ValueError('attention state belongs to another DeviceAttention instance')
        if not 0 <= cache_slot < len(VIRTUAL_LAYERS) or VIRTUAL_LAYERS[cache_slot] != layer_idx:
            raise ValueError('cache slot does not correspond to this physical layer')
        for value in (q_input, k_input, v_input):
            if value.device != self.device or value.dtype != DTYPE or value.shape != (HIDDEN,):
                raise ValueError('query, key, and value inputs must be BF16 [2304] on the attention device')
        pos = self._position(state, position)
        cache = state.caches[cache_slot]
        if cache is None:
            raise ValueError('this request only owns sliding caches')
        sliding = layer_idx not in FULL_LAYERS
        kv, attention = self._programs(layer_idx, shared)
        weights = self.weights[layer_idx]
        kh, vh, keys, values = cache
        slot = position & (keys.shape[0] - 1)
        rows = keys.narrow(0, slot, 1), values.narrow(0, slot, 1)
        family = "sliding" if sliding else "dense_full"
        profile.call(f"{family}_kv_project_append", kv, k_input, v_input, pos,
                     *weights.key_value, kh, vh, *rows, device=self.device)
        return profile.call(f"{family}_gqa", attention, q_input, pos, *weights.query,
                            keys, values, device=self.device)[0]


@tcl.kernel
def sliding_one(q:bf16[X],k:bf16[X],v:bf16[X],pos:i32[T],kp:bf16[A,H,D,X],
                kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
                kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
                packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,R],out:bf16[X,H,G,D],
                keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
                capacity_mask:tcl.constexpr[int],shared:tcl.constexpr[bool])->bf16[X]:
    kr,vr=_kv_values(k,v,pos,kp,kt,vt,kd,vd,kh,vh,False,shared)
    row:i32[T]=_ring_slot(pos,capacity_mask)
    fresh_k:bf16[T,H,D]=tcl.reshape(kr)
    fresh_v:bf16[T,H,D]=tcl.reshape(vr)
    new_k:bf16[S,H,D]=tcl.scatter(fresh_k,row,S,init=keys)
    new_v:bf16[S,H,D]=tcl.scatter(fresh_v,row,S,init=values)
    keys.copy_(new_k)
    values.copy_(new_v)
    return _attend(q,pos,packed,qg,rg,bank,out,new_k,new_v,capacity_mask,True)
