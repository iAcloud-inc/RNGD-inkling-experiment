from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import groupby
import logging
import os

import furiosa.tcl as tcl
import furiosa.torch as ft
import torch
import inkling_profile as profile
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.math import binary_mul
from furiosa.kernels.common.rms_norm import rms_norm_no_scale_bf16_naive

from device_attention import (
    DTYPE, FULL_LAYERS, GROUPS, HEAD_DIM, HIDDEN, KV_HEADS, QK_THRESHOLD, REL_DIM, REL_EXTENT, REL_THRESHOLD, TAPS,
    VIRTUAL_LAYERS, AttentionState, _compile, _gate_output, _l2_clip, _position_log_scale,
    _packed_query, _ring_slot, _scaled_l2_clip, _tap_slots, _update_conv,
)
from paged_attention import (
    _quantize, contiguous_gqa_prefix, contiguous_single_prefix, paged_gqa, paged_gqa_continue, paged_gqa_tail,
    paged_gqa_tail_offset_vector,
    paged_shared_prefix,
)
from kv_pages import KVCapacityError, PageArena, PrefixEntries
from resident_prefix import copy_prefix_span, fork_resident_ring

FP8 = torch.float8_e4m3fn
KV_TYPES = {FP8: tcl.f8_e4, torch.bfloat16: tcl.bf16}


@tcl.kernel
def _make_query_parts(
    hidden: bf16[X],
    position: i32[T],
    packed: bf16[P,X],
    q_gain: bf16[H,G,D],
    r_gain: bf16[H,G,R],
) -> tuple[bf16[H,G,D], bf16[H,G,R], bf16[H,G], bf16[H,G,D]]:
    tcl.static_assert(T.size == 1)
    scalar: tcl.Tensor[tcl.i32, []] = tcl.reshape(position)
    scale: tcl.Tensor[tcl.f32, []] = _position_log_scale(scalar)
    q_raw, r_raw, sink, gate = _packed_query(hidden, packed, H, G, D, R)
    q_clipped: bf16[H, G, D] = _scaled_l2_clip(q_raw, q_gain, D, QK_THRESHOLD)
    r_clipped: bf16[H, G, R] = _scaled_l2_clip(r_raw, r_gain, R, REL_THRESHOLD)
    query: bf16[H, G, D] = binary_mul(q_clipped, scale, output_type=tcl.bf16)
    relative: bf16[H, G, R] = binary_mul(r_clipped, scale, output_type=tcl.bf16)
    return query, relative, sink, gate


@tcl.kernel
def _project_append_kv(
    k_input: bf16[X],
    v_input: bf16[X],
    position: i32[T],
    kv_proj: bf16[A,H,D,X],
    k_taps: bf16[P, H, D],
    v_taps: bf16[P, H, D],
    k_dynamic: bf16[P, H, X],
    v_dynamic: bf16[P, H, X],
    k_history: tcl.MutTensor[tcl.bf16, [P, H, D]],
    v_history: tcl.MutTensor[tcl.bf16, [P, H, D]],
    key_row: tcl.MutTensor[KVType, [T,H,D]],
    value_row: tcl.MutTensor[KVType, [T,H,D]],
    KVType: tcl.ElementType,
) -> bf16[T,H,D]:
    tcl.static_assert(T.size == 1)
    tcl.static_assert(P.size == 4)
    scalar: tcl.Tensor[tcl.i32, []] = tcl.reshape(position)
    lags: i32[P] = tcl.arange(P)
    tap_index: i32[P] = _tap_slots(scalar, lags)
    conv_slot: i32[T] = _ring_slot(position, 3)
    k_proj: bf16[H,D,X] = tcl.slice(kv_proj, A, 0)
    v_proj: bf16[H,D,X] = tcl.slice(kv_proj, A, 1)
    k_raw = einsum_dpe_typed(k_input, k_proj, [H, D], tcl.bf16)
    v_raw = einsum_dpe_typed(v_input, v_proj, [H, D], tcl.bf16)
    k_mixed = _update_conv(k_input, k_raw, k_taps, k_dynamic, tap_index, conv_slot, k_history, True)
    v_mixed = _update_conv(v_input, v_raw, v_taps, v_dynamic, tap_index, conv_slot, v_history, True)
    k: bf16[H, D] = _l2_clip(k_mixed, D)
    v: bf16[H, D] = rms_norm_no_scale_bf16_naive(v_mixed, [D], 1.e-6, 128.0)
    keys: bf16[T, H, D] = tcl.reshape(k)
    values: bf16[T, H, D] = tcl.reshape(v)
    if KVType == tcl.f8_e4:
        encoded_key: KVType[T,H,D] = _quantize(keys)
        encoded_value: KVType[T,H,D] = _quantize(values)
        key_row.copy_(encoded_key)
        value_row.copy_(encoded_value)
    else:
        key_row.copy_(keys)
        value_row.copy_(values)
    return keys


@tcl.kernel
def _finish_attention(
    attended: bf16[H,G,D], gate: bf16[H,G,D], out_proj: bf16[X,H,G,D],
) -> bf16[X]:
    gated: bf16[H,G,D] = _gate_output(attended, gate)
    return einsum_dpe_typed(gated, out_proj, [X], tcl.bf16)


@dataclass
class PagePool:
    """Resident physical buffers for one full-attention visit."""
    keys: torch.Tensor
    values: torch.Tensor

    def __post_init__(self):
        self.key_rows = self.keys.flatten(0, 1)
        self.value_rows = self.values.flatten(0, 1)



@dataclass
class PagedAttentionState:
    ordinary: AttentionState
    owner: object
    full_slots: dict = field(default_factory=dict)
    pages: list[int] = field(default_factory=list)
    page_table: torch.Tensor | None = None
    position_id: int = -1
    position_tensor: torch.Tensor | None = None
    lane: int | None = None
    scheduler_blocks: list[int] | None = None
    private_table: tuple[int, torch.Tensor] | None = None
    fork_source: PagedAttentionState | None = None
    prefix_readout: torch.Tensor | None = None
    prefill_header_key: tuple[int, int] | None = None
    prefill_header_bank: torch.Tensor | None = None
    host_windows: bool = False


class ResidentAttentionLanes:
    """Give live requests independent lanes in a per-visit recurrent arena."""

    def __init__(self, count, window, device):
        if os.environ.get("INKLING_DEVICE_KV_INIT") == "1":

            def allocate(*shape):
                return torch.empty(shape, device=device, dtype=DTYPE)
        else:
            def allocate(*shape):
                return torch.zeros(shape, dtype=DTYPE).to(device)

        self.kv = {slot: allocate(2, count, window, KV_HEADS, HEAD_DIM)
                   for slot, layer in enumerate(VIRTUAL_LAYERS) if layer not in FULL_LAYERS}
        self.history = allocate(len(VIRTUAL_LAYERS), 2, count, TAPS, KV_HEADS, HEAD_DIM)
        self.zero_history = torch.zeros(TAPS, KV_HEADS, HEAD_DIM, dtype=DTYPE).to(device)
        self.zero_window = None
        profile.allocate("resident_sliding_kv", self.kv.values())
        profile.allocate("resident_kv_conv", (self.history, self.zero_history))
        self.device = device
        self.fork_programs = {}
        self.fork_zero = None
        self.async_prefix_spans = os.environ.get("INKLING_ASYNC_PREFIX_SPANS") == "1"
        self.free = deque(range(count))

    def _views(self, state, lane, *, copy, non_blocking=False):
        rings = []
        full_slots = {}
        for slot, cache in enumerate(state.ordinary.caches):
            kh, vh = self.history[slot, 0, lane], self.history[slot, 1, lane]
            if cache is None:
                source, position = state.full_slots.get(slot, ((self.zero_history,) * 2, 0))
                if copy:
                    kh.copy_(source[0], non_blocking=non_blocking)
                    vh.copy_(source[1], non_blocking=non_blocking)
                rings.append(None)
                full_slots[slot] = (kh, vh), position
            else:
                cache_at_visit = self.kv[slot]
                ring = kh, vh, cache_at_visit[0, lane], cache_at_visit[1, lane]
                if copy:
                    for destination, source in zip(ring, cache, strict=True):
                        destination.copy_(source, non_blocking=non_blocking)
                rings.append(ring)
        return tuple(rings), full_slots

    @staticmethod
    def _bind(state, lane, views):
        state.ordinary.caches, state.full_slots = views
        state.lane = lane
        state.fork_source = None

    def attach(self, state, *, non_blocking=False):
        if not self.free:
            raise KVCapacityError("all resident attention lanes are in use")
        lane = self.free.popleft()
        try:
            views = self._views(state, lane, copy=True, non_blocking=non_blocking)
        except Exception:
            self.free.appendleft(lane)
            raise
        self._bind(state, lane, views)

    def _copy_span(self, source, left, right):
        width, window = left.shape[:2]
        if self.fork_zero is None:
            self.fork_zero = torch.zeros((), dtype=torch.int16).to(self.device)
        args = (*source, self.fork_zero)
        key = width, window
        if key not in self.fork_programs:
            self.fork_programs[key] = _compile(fork_resident_ring, args, self.device,
                                               axes=dict(L=width, S=window, H=KV_HEADS, D=HEAD_DIM))
        keys, values = profile.call("resident_prefix_fork", self.fork_programs[key], *args, device=self.device)
        left.copy_(keys)
        right.copy_(values)

    def _copy_prefix_spans(self, source, lanes, copy_span):
        for _, aligned in groupby(enumerate(lanes), key=lambda item: item[1] - item[0]):
            run = list(aligned)
            span = slice(run[0][1], run[-1][1] + 1)
            for slot, cache in enumerate(source.ordinary.caches):
                if cache is None:
                    history, _ = source.full_slots.get(slot, ((self.zero_history,) * 2, 0))
                else:
                    history = cache[:2]
                    kv = self.kv[slot]
                    copy_span(cache[2:], kv[0, span], kv[1, span])
                copy_span(history, self.history[slot, 0, span], self.history[slot, 1, span])

    def attach_prefix_group(self, states, *, asynchronous=False):
        if len(states) == 1 or states[0].fork_source is None:
            for state in states:
                self.attach(state)
            return
        if len(states) > len(self.free):
            raise KVCapacityError("not enough resident attention lanes for the shared prefix")
        source = states[0].fork_source
        reserved = [self.free.popleft() for _ in states]
        lanes = sorted(reserved)
        try:
            if asynchronous:
                with profile.span("resident_prefix_fork_async", device=self.device):
                    if self.async_prefix_spans:
                        self._copy_prefix_spans(source, lanes, copy_prefix_span)
                    views = [self._views(state, lane, copy=not self.async_prefix_spans, non_blocking=True)
                             for state, lane in zip(states, lanes, strict=True)]
                    ft.current_stream(self.device).synchronize()
            else:
                self._copy_prefix_spans(source, lanes, self._copy_span)
                views = [self._views(state, lane, copy=False) for state, lane in zip(states, lanes, strict=True)]
        except Exception:
            self.free.extendleft(reversed(reserved))
            raise
        for state, lane, refs in zip(states, lanes, views, strict=True):
            self._bind(state, lane, refs)
        profile.count("resident_prefix_fork_lanes", len(states))

    def release(self, state):
        if state.lane is not None:
            self.free.append(state.lane)
            state.lane = None

    def visit_buffers(self, slot):
        histories = self.history[slot, 0], self.history[slot, 1]
        if slot not in self.kv:
            return histories
        keys_values = self.kv[slot]
        return (*histories, keys_values[0], keys_values[1])


class PagedDeviceAttention:
    """Use BF16 sliding rings and FP8 full attention with device-side page traversal."""

    def __init__(self, base, max_context, *, page_size=256, chunk_size=1024, dtype=FP8, pool_bytes=None):
        if not 1 <= max_context <= 1_048_576:
            raise ValueError('max_context must be in [1, 1048576]')
        if page_size < 1 or page_size & (page_size - 1) or chunk_size < page_size or chunk_size & (chunk_size - 1):
            raise ValueError('page size and chunk size must be powers of two with page size <= chunk size')
        if base.capacity < min(max_context, REL_EXTENT):
            raise ValueError('base attention must retain the complete sliding window')
        self.base = base
        self.dtype = dtype
        self.kv_type = KV_TYPES[dtype]
        self.max_context = max_context
        self.device = base.device
        self.page_size = page_size
        import pagegroups57
        self.mc_layout=pagegroups57.layout()
        self.chunk_size = chunk_size
        self.chunks = (max_context + chunk_size - 1) // chunk_size
        self.pages_per_chunk = chunk_size // page_size
        visits = sum(layer in FULL_LAYERS for layer in VIRTUAL_LAYERS)
        page_bytes = visits * 2 * page_size * KV_HEADS * HEAD_DIM * torch.empty((), dtype=dtype).element_size()
        required = (max_context + page_size - 1) // page_size + 1
        count = required if pool_bytes is None else pool_bytes // page_bytes
        if count < required:
            raise ValueError(f"KV pool needs {required * page_bytes} bytes for one full context including page zero")
        self.page_bytes = page_bytes
        self.arena = PageArena(count)
        self.prefixes = PrefixEntries(self.arena, page_size, limit=int(os.environ.get("INKLING_LOCAL_PREFIX_SNAPSHOTS", "16")))
        self.device_snapshots = int(os.getenv("INK_PREFIX_DEVICE_LIMIT", str(self.prefixes.limit)))
        if not 1 <= self.device_snapshots <= self.prefixes.limit:
            raise ValueError("expected a positive device snapshot limit no greater than the total")
        self._shape = (count, page_size, KV_HEADS, HEAD_DIM)
        self._slabs = {}
        self._zero_page = None
        self._origins = (torch.arange(self.chunks, dtype=torch.int32) * chunk_size).to(self.device)
        self._private_origins = {}
        self._owner = object()
        self._programs = {}
        self._shared_programs = {}
        self._tail_programs = {}
        self.enable_shared_gqa = chunk_size == 4096 and os.environ.get("INKLING_SHARED_GQA", "1") != "0"
        self.enable_contiguous_gqa = os.environ.get("INKLING_CONTIGUOUS_GQA") == "1"
        self.enable_contiguous_single_gqa = os.environ.get("INKLING_CONTIGUOUS_B1_GQA") == "1"
        self.enable_single_reference_prefix = (chunk_size == 4096
                                               and os.environ.get("INKLING_GQA_SINGLE_REFERENCE_PREFIX") == "1")
        self.enable_aged_gqa = os.environ.get("INKLING_AGED_GQA") == "1"
        self.enable_prefix_continuation = os.environ.get("INKLING_GQA_PREFIX_CONTINUATION") == "1"
        self.enable_private_tail_offsets = os.environ.get("INKLING_GQA_PRIVATE_TAIL_OFFSETS") == "1"
        self.enable_causal_prefill_gqa = os.environ.get("INKLING_CAUSAL_PREFILL_GQA") == "1"
        self.enable_full_grouped_prefill = os.environ.get("INKLING_FULL_GROUPED_PREFILL") == "1"
        self.causal_sliding_prefill = os.environ.get("INKLING_CAUSAL_SLIDING_PREFILL", "off")
        self.enable_wide_attention_join = os.environ.get("INKLING_WIDE_ATTENTION_JOIN") == "1"
        self.serial_partial_tail = os.environ.get("INKLING_GQA_SERIAL_PARTIAL_TAIL") == "1"
        self.enable_partial_tail_gqa = self.serial_partial_tail or os.environ.get("INKLING_GQA_SHARED_PARTIAL_TAIL") == "1"
        self.enable_explicit_append = os.environ.get("INKLING_GQA_EXPLICIT_APPEND") == "1"
        self.enable_grouped_tail = os.environ.get("INKLING_GQA_GROUPED_PAGED_TAIL") == "1"
        self.enable_small_tail = os.environ.get("INKLING_SMALL_GQA_TAIL") == "1"
        self.sharded_query_widths = frozenset(int(width) for width in
                                              os.environ.get("INKLING_SHARDED_QUERY_WIDTHS", "1,2,4,8,16").split(","))
        self.enable_batch_projection = os.environ.get("INKLING_BATCH_ATTN_PROJECTION") == "1"
        self.enable_split_query_gate = os.environ.get("INKLING_SPLIT_QUERY_GATE") == "1"
        self.enable_dynamic_append = os.environ.get("INKLING_DYNAMIC_KV_APPEND") == "1"
        self.enable_fused_sliding = os.environ.get("INKLING_FUSED_SLIDING_KV") == "1"
        self.batch_projection_programs = {}
        self.resident_lane_limit = 0
        self.resident_single = os.environ.get("INKLING_RESIDENT_B1") == "1"
        self.resident_lanes = None
        self._resident_buffers = None
        self._contiguous_buffers = {}
        self._partial_tail_buffers = {}
        self.remote_prefix = None

    @staticmethod
    def _history(device):
        return tuple(torch.zeros(TAPS, KV_HEADS, HEAD_DIM, dtype=DTYPE).to(device) for _ in range(2))

    def _compile_pool(self, weights, pool):
        signature = tuple(pool.keys.shape)
        if signature in self._programs:
            return self._programs[signature]

        def examples(tensors):
            return tuple(torch.empty(x.shape, dtype=x.dtype) for x in tensors)

        vector = torch.empty(HIDDEN, dtype=DTYPE)
        pos = torch.empty(1, dtype=torch.int32)
        packed, q_gain, r_gain, bank, out = examples(weights.query)
        history = self._history(torch.device('cpu'))
        kv_row = tuple(torch.empty(1, KV_HEADS, HEAD_DIM, dtype=self.dtype) for _ in range(2))
        pages = torch.empty(self.chunks, self.pages_per_chunk, dtype=torch.int32)
        origins = torch.empty(self.chunks, dtype=torch.int32)
        keys = torch.empty(signature, dtype=self.dtype)
        values = torch.empty_like(keys)
        head_axes = dict(H=KV_HEADS, G=GROUPS, D=HEAD_DIM)
        kv = _compile(_project_append_kv, (vector, vector.clone(), pos, *examples(weights.key_value),
                                           *history, *kv_row), self.device,
                      axes=dict(X=HIDDEN, T=1, A=2, P=TAPS, H=KV_HEADS, D=HEAD_DIM, KVType=self.kv_type))
        query = _compile(_make_query_parts, (vector, pos, packed, q_gain, r_gain), self.device,
                         axes=dict(head_axes, X=HIDDEN, T=1, P=packed.shape[0], R=REL_DIM))
        attention = _compile(paged_gqa, (q_gain, r_gain, torch.empty(q_gain.shape[:-1], dtype=DTYPE), bank,
                                             pos, pages, origins, keys, values), self.device,
                             axes=dict(head_axes, R=REL_DIM, E=REL_EXTENT + 1, T=1, C=self.chunks,
                                       P=self.pages_per_chunk, N=signature[0], A=self.page_size, KVType=self.kv_type),
                             chunk_size=self.chunk_size, chunk_count=self.chunks,
                             split_heads=self.chunk_size >= 4096)
        finish = _compile(_finish_attention, (q_gain, q_gain.clone(), out), self.device,
                          axes=dict(head_axes, X=HIDDEN))
        programs = kv, query, attention, finish
        self._programs[signature] = programs
        return programs

    def compile_shared(self, pool, width, *, contiguous=False, old_prefix=False, tail_pages=None, scan_tail=False,
                       single_reference_prefix=False, private_tail_offsets=False):
        shape = tuple(pool.keys.shape)
        signature = shape, width, contiguous, old_prefix, single_reference_prefix
        tail_pages = self.pages_per_chunk if tail_pages is None else tail_pages
        tail_signature = shape, tail_pages, scan_tail, private_tail_offsets
        shared = self._shared_programs.get(signature)
        tail = self._tail_programs.get(tail_signature)
        if shared is not None and tail is not None:
            return shared, tail
        q = torch.empty(KV_HEADS, GROUPS, HEAD_DIM, dtype=DTYPE)
        relative = torch.empty(KV_HEADS, GROUPS, REL_DIM, dtype=DTYPE)
        sink = torch.empty(KV_HEADS, GROUPS, dtype=DTYPE)
        bank = torch.empty(REL_EXTENT + 1, REL_DIM, dtype=DTYPE)
        pos = torch.empty(1, dtype=torch.int32)
        origins = torch.empty(self.chunks, dtype=torch.int32)
        keys = torch.empty(shape, dtype=self.dtype)
        values = torch.empty_like(keys)
        axes = dict(H=KV_HEADS, G=GROUPS, D=HEAD_DIM, R=REL_DIM, E=REL_EXTENT + 1, T=1,
                    P=self.pages_per_chunk, N=keys.shape[0], A=self.page_size, KVType=self.kv_type)
        if shared is None:
            pages = torch.empty(self.chunks, self.pages_per_chunk, dtype=torch.int32)
            shared_inputs = (torch.empty((width, *q.shape), dtype=DTYPE),
                             torch.empty((width, *relative.shape), dtype=DTYPE),
                             torch.empty((width, *sink.shape), dtype=DTYPE), bank, pos, pos)
            if contiguous:
                direct_shape = self.chunks, self.chunk_size, KV_HEADS, HEAD_DIM
                direct = tuple(torch.empty(direct_shape, dtype=self.dtype) for _ in range(2))
                dimensions = {name: value for name, value in axes.items() if name not in ("P", "N", "A")}
                dimensions.update(C=self.chunks, S=self.chunk_size)
                if single_reference_prefix:
                    shared = _compile(contiguous_single_prefix, (q, relative, sink, bank, pos, pos, origins, *direct),
                                      self.device, axes=dimensions)
                else:
                    shared = _compile(contiguous_gqa_prefix, (*shared_inputs, origins, *direct), self.device,
                                      axes=dict(dimensions, B=width), old_prefix=old_prefix)
            else:
                shared = _compile(paged_shared_prefix, (*shared_inputs, pages, origins, keys, values),
                                  self.device, axes=dict(axes, B=width, C=self.chunks))
            self._shared_programs[signature] = shared
        if tail is None and scan_tail:
            pages = torch.empty(self.chunks, self.pages_per_chunk, dtype=torch.int32)
            tail = _compile(paged_gqa_continue,
                            (q, relative, bank, pos, pos, pages, origins, keys, values,
                             sink.float(), sink.float(), q.float()), self.device,
                            axes=dict(axes, C=self.chunks), chunk_size=self.chunk_size,
                            split_heads=self.chunk_size >= 4096)
            self._tail_programs[tail_signature] = tail
        elif tail is None:
            pages = torch.empty(tail_pages, dtype=torch.int32)
            inputs = (q, relative, bank, pos, pages)
            options = {"split_heads": self.chunk_size >= 4096}
            if private_tail_offsets:
                kernel = paged_gqa_tail_offset_vector
            else:
                kernel = paged_gqa_tail
                inputs += (origins[:1],)
                options["chunk_size"] = tail_pages * self.page_size
            tail = _compile(kernel, (*inputs, keys, values, sink.float(), sink.float(), q.float()),
                            self.device, axes=dict(axes, P=tail_pages), **options)
            self._tail_programs[tail_signature] = tail
        return shared, tail

    def contiguous_inputs(self, first_page):
        if first_page not in self._contiguous_buffers:
            end = first_page + self.chunks * self.pages_per_chunk
            shape = self.chunks, self.chunk_size, KV_HEADS, HEAD_DIM
            buffers = []
            for slot, layer in enumerate(VIRTUAL_LAYERS):
                if layer in FULL_LAYERS:
                    slab = self._slab(slot)
                    buffers.extend(tensor[first_page:end].reshape(shape) for tensor in (slab.keys, slab.values))
            if len(self._contiguous_buffers) >= 8:
                self._contiguous_buffers.pop(next(iter(self._contiguous_buffers)))
            self._contiguous_buffers[first_page] = tuple(buffers)
        return self._contiguous_buffers[first_page]

    def partial_tail_inputs(self, first_page):
        if first_page not in self._partial_tail_buffers:
            stop = first_page + self.pages_per_chunk - 1
            shape = (stop - first_page) * self.page_size, KV_HEADS, HEAD_DIM
            buffers = []
            for slot, layer in enumerate(VIRTUAL_LAYERS):
                if layer in FULL_LAYERS:
                    slab = self._slab(slot)
                    buffers.extend(tensor[first_page:stop].reshape(shape) for tensor in (slab.keys, slab.values))
            if len(self._partial_tail_buffers) >= 8:
                self._partial_tail_buffers.pop(next(iter(self._partial_tail_buffers)))
            self._partial_tail_buffers[first_page] = tuple(buffers)
        return self._partial_tail_buffers[first_page]

    def new_state(self):
        ordinary = self.base.new_state(sliding_only=True, position_limit=self.max_context)
        return PagedAttentionState(ordinary=ordinary, owner=self._owner)

    def new_resident_state(self):
        if not self.resident_lane_limit:
            return self.new_state()
        if self.resident_lanes is None:
            self.resident_lanes = ResidentAttentionLanes(self.resident_lane_limit, self.base.capacity, self.device)
        lanes = self.resident_lanes
        if lanes.zero_window is None:
            lanes.zero_window = torch.zeros(self.base.capacity, KV_HEADS, HEAD_DIM, dtype=DTYPE).to(self.device)

        zero = (lanes.zero_history, lanes.zero_history, lanes.zero_window, lanes.zero_window)
        caches = tuple(None if layer in FULL_LAYERS else zero for layer in VIRTUAL_LAYERS)
        ordinary = AttentionState(caches=caches, owner=self.base._owner, position_limit=self.max_context)
        state = PagedAttentionState(ordinary=ordinary, owner=self._owner)
        lanes.attach(state, non_blocking=True)
        return state

    def release(self, state):
        self.arena.release(state.pages)
        state.pages.clear()
        if self.resident_lanes is not None:
            self.resident_lanes.release(state)

    def attach_resident_lane(self, state):
        if not self.resident_lane_limit or state.lane is not None:
            return
        if self.resident_lanes is None:
            self.resident_lanes = ResidentAttentionLanes(self.resident_lane_limit, self.base.capacity, self.device)
        self.resident_lanes.attach(state)

    def attach_resident_prefixes(self, states, *, asynchronous=False):
        if not self.resident_lane_limit:
            return
        groups = {}
        for state in states:
            if state.lane is None:
                key = id(state if state.fork_source is None else state.fork_source)
                groups.setdefault(key, []).append(state)
        if groups and self.resident_lanes is None:
            self.resident_lanes = ResidentAttentionLanes(self.resident_lane_limit, self.base.capacity, self.device)
        for group in groups.values():
            self.resident_lanes.attach_prefix_group(group, asynchronous=asynchronous)

    def _upload_pages(self, state):
        table = torch.zeros((self.chunks, self.pages_per_chunk), dtype=torch.int32)
        table.view(-1)[:len(state.pages)] = torch.tensor(state.pages, dtype=torch.int32)
        state.page_table = table.to(self.device)
        state.private_table = None

    def private_page_table(self, state, shared_chunks):
        cached = state.private_table
        if cached is not None and cached[0] == shared_chunks:
            return cached[1]
        table = torch.zeros((self.chunks, self.pages_per_chunk), dtype=torch.int32)
        pages = state.pages[shared_chunks * self.pages_per_chunk:]
        table.view(-1)[:len(pages)] = torch.tensor(pages, dtype=torch.int32)
        tensor = table.to(self.device)
        state.private_table = (shared_chunks, tensor)
        return tensor

    def private_tile_rows(self, states, shared_chunks, tail_pages):
        start = shared_chunks * self.pages_per_chunk
        rows = [state.pages[start:start + tail_pages] for state in states]
        padded = [row + [0] * (tail_pages - len(row)) for row in rows]
        return torch.tensor(padded, dtype=torch.int32).to(self.device)

    def private_chunk_origins(self, shared_chunks):
        origins = self._private_origins.get(shared_chunks)
        if origins is None:
            origins = (torch.arange(shared_chunks, shared_chunks + self.chunks, dtype=torch.int32)
                       * self.chunk_size).to(self.device)
            self._private_origins[shared_chunks] = origins
        return origins

    def _page(self, state, position):
        index = position // self.page_size
        if index == len(state.pages):
            preferred = None
            if state.scheduler_blocks is not None:
                if index >= len(state.scheduler_blocks):
                    raise ValueError("vLLM scheduled KV outside the request block table")
                preferred = state.scheduler_blocks[index]
            physical=preferred
            if self.mc_layout>=3:
                from pagegroups57 import prefill_preference
                physical=prefill_preference(self.arena,state.pages,preferred,self.mc_layout)
            page = self.prefixes.claim(physical)
            state.pages.append(page)
            state.page_table = None
            if preferred is not None:
                profile.count("scheduler_direct_pages" if page == preferred else "scheduler_remapped_pages")
        if state.page_table is None:
            self._upload_pages(state)
        page = state.pages[index]
        self.arena.check_private(page)
        return page

    def _slab(self, slot):
        if slot not in self._slabs:
            with profile.span("paged_slab_allocate"):
                if os.environ.get("INKLING_DEVICE_KV_INIT") == "1":
                    keys, values = (torch.empty(self._shape, dtype=self.dtype, device=self.device) for _ in range(2))

                    keys[0].copy_(self._page_zero())
                    values[0].copy_(self._page_zero())
                else:
                    keys, values = (torch.zeros(self._shape, dtype=self.dtype).to(self.device) for _ in range(2))
                self._slabs[slot] = PagePool(keys, values)
                profile.allocate("paged_full_kv", (keys, values))
        return self._slabs[slot]

    def _copy_state(self, state, pages, *, checkpoint=False):


        spill = (checkpoint and self.device_snapshots < self.prefixes.limit
                 and self.prefixes.device_window_count() >= self.device_snapshots)
        if spill:
            from kvwriter57 import host
            def clone(visit):
                kh, vh, k, v = visit
                cpu_windows=getattr(state,'_restored_windows63',None)
                if cpu_windows and id(k) in cpu_windows and id(v) in cpu_windows:
                    return kh.clone(),vh.clone(),cpu_windows[id(k)],cpu_windows[id(v)]
                return kh.clone(), vh.clone(), host(k), host(v)
        elif state.host_windows:
            def clone(visit):
                kh, vh, k, v = visit
                return kh.clone(), vh.clone(), k.to(self.device), v.to(self.device)
        else:
            def clone(visit):
                return tuple(t.clone() for t in visit)
        rings = [None if visit is None else clone(visit) for visit in state.ordinary.caches]
        ordinary = AttentionState(caches=tuple(rings), owner=state.ordinary.owner,
                                  position_limit=state.ordinary.position_limit)
        histories = {slot: (tuple(t.clone() for t in history), position)
                     for slot, (history, position) in state.full_slots.items()}
        return PagedAttentionState(ordinary, self._owner, histories, list(pages), host_windows=spill)

    def _snapshot(self, state, conv, completed, readout, adjacent):
        checkpoint = (self._copy_state(state, (), checkpoint=True), conv.clone(), [value.clone() for value in completed])
        if readout is not None:
            checkpoint[0].prefix_readout = readout.clone()
        checkpoint[0].adjacent = adjacent
        return checkpoint

    def save_prefix(self, tokens, state, conv, completed, *, namespace=None, readout=None, adjacent=False):
        if len(tokens) % self.page_size or len(tokens) != self.page_size * len(state.pages):
            raise ValueError("prefix checkpoint requires a sealed page boundary")
        bounded = os.getenv("INK_BOUND_PREFIX") == "1"
        if not bounded or self.prefixes.reserve(tokens, namespace, readout is not None, adjacent):
            try:
                checkpoint = self._snapshot(state, conv, completed, readout, adjacent)
            except torch.OutOfMemoryError:
                if not bounded:
                    raise

                logging.getLogger(__name__).warning("Skipping local prefix copy at %s tokens", len(tokens))
                self.prefixes.evict()
            else:
                self.prefixes.put(tokens, state.pages, checkpoint, namespace=namespace, replace=readout is not None)
        policy=getattr(self,'cache_policy',0)
        if self.remote_prefix is not None and (not adjacent or not policy) and (policy<4 or len(tokens)>=1536):
            try:
                self.remote_prefix.publish(tokens, self, state, conv, completed, namespace=namespace, readout=readout)
            except (RuntimeError, ValueError) as error:
                logging.getLogger(__name__).warning("Mooncake publish failed: %s", error)

    def load_prefix(self, tokens, *, resident=False, defer_resident=False, namespace=None, allow_exact=False):
        with profile.span("local_prefix_lookup"):
            exact = self.prefixes.exact(tokens, namespace=namespace) if allow_exact and len(tokens) % self.page_size == 0 else None
            if exact is not None and exact[1][0].prefix_readout is None:
                exact = None
            result = exact or self.prefixes.match(tokens, namespace=namespace)
        if self.remote_prefix is not None and exact is None:
            local_length = 0 if result is None else len(result[0]) * self.page_size
            with profile.span("remote_prefix_lookup"):
                try:
                    restored = self.remote_prefix.restore(tokens, self, local_length, namespace=namespace, allow_exact=allow_exact)
                except (OSError, RuntimeError) as error:
                    if isinstance(error,torch.OutOfMemoryError):raise
                    logging.getLogger(__name__).warning("Remote prefix unavailable (%s)", type(error).__name__)
                    restored = None
            if restored is not None:
                length, state, conv, completed = restored
                try:
                    cached = self._copy_state(state, (), checkpoint=True)
                    cached.prefix_readout = state.prefix_readout
                    self.prefixes.put(tokens[:length], state.pages,
                                      (cached, conv.clone(), [value.clone() for value in completed]),
                                      namespace=namespace, replace=cached.prefix_readout is not None)
                except torch.OutOfMemoryError:
                    if os.getenv("INK_BOUND_PREFIX") != "1":raise
                    self.prefixes.evict()
                    logging.getLogger(__name__).warning("Optional restored snapshot evicted")
                finally:
                    state.__dict__.pop('_restored_windows63',None)
                print(f"INKLING mooncake_restored_tokens={length} pages={len(state.pages)}", flush=True)
                return restored
        if result is None:
            return None
        pages, (stored, conv, completed) = result
        if stored.host_windows:


            print(f"INKLING host_window_tokens={len(pages) * self.page_size}", flush=True)
        use_lane = resident and self.resident_lane_limit
        if use_lane:
            ordinary = AttentionState(caches=stored.ordinary.caches, owner=stored.ordinary.owner,
                                      position_limit=stored.ordinary.position_limit)
            state = PagedAttentionState(ordinary, self._owner, dict(stored.full_slots), list(pages),
                                        fork_source=stored if defer_resident and not stored.host_windows else None)
        else:
            state = self._copy_state(stored, pages)
        if exact is not None:
            state.prefix_readout = stored.prefix_readout
        self.arena.retain(pages)
        try:
            if use_lane and not defer_resident:
                self.attach_resident_lane(state)
            if not defer_resident:
                self._upload_pages(state)
            with profile.span("prefix_state_fork"):
                conv = conv.clone()
                completed = [value.clone() for value in completed]
        except Exception:
            self.release(state)
            raise
        return len(pages) * self.page_size, state, conv, completed

    def _position(self, state, position):
        if not isinstance(position, int) or not 0 <= position < self.max_context:
            raise ValueError('position exceeds the request page table')
        if state.position_id != position:
            if getattr(self, "reuse_position_page", False):

                base = position - position % self.page_size
                cache = getattr(self, "_position_page", None)
                if cache is None or cache[0] != base:
                    rows = torch.arange(base, base + self.page_size, dtype=torch.int32)
                    aligned = rows[:, None].expand(-1, 64).contiguous().to(self.device)
                    cache = self._position_page = (base, aligned)
                state.position_tensor = cache[1][position - base, :1]
            else:
                state.position_tensor = torch.tensor([position], dtype=torch.int32).to(self.device)
            state.position_id = position
        return state.position_tensor

    def prepare_next_row_views(self, state, position):


        offset = position % self.page_size
        if offset == 0 or position >= self.max_context or (self.resident_single and state.lane is not None):
            return
        page = state.pages[position // self.page_size]
        views = []
        for slot, layer in enumerate(VIRTUAL_LAYERS):
            if layer in FULL_LAYERS:
                pool = self._slabs[slot]
                keys, values = pool.key_rows, pool.value_rows
                cursor = page * self.page_size + offset
            else:
                if getattr(self, 'compact_ring_rows', False):
                    views.append(None)
                    continue
                _, _, keys, values = state.ordinary.caches[slot]
                cursor = position & (keys.shape[0] - 1)
            views.append((keys, values, keys.narrow(0, cursor, 1), values.narrow(0, cursor, 1)))
        state.prepared_rows = (position, page, views)

    def _prefill_headers(self, state, absolute, physical):
        """Aligned rows for the captured scalar, dynamic KV indices, and consecutive positions."""
        base = absolute - absolute % self.page_size
        key = (base, physical)
        if state.prefill_header_key != key:

            offsets = torch.arange(self.page_size, dtype=torch.int32)
            positions = base + offsets
            bank = torch.zeros((2, self.page_size, 64), dtype=torch.int32)
            bank[0] = positions[:, None] + torch.arange(64, dtype=torch.int32)
            window = state.ordinary.caches[0][2].shape[0]
            bank[1, :, 0] = positions & (window - 1)
            bank[1, :, 1] = physical * self.page_size + offsets
            state.prefill_header_bank = bank.to(self.device)
            state.prefill_header_key = key
        return state.prefill_header_bank

    def prefill_sequence_inputs(self, state, start, end, *, overwrite=False, short=False):
        if not 0 <= start < end <= self.max_context:
            raise ValueError("prefill positions exceed the request page table")
        visits = []
        full_pools = []
        for slot, layer in enumerate(VIRTUAL_LAYERS):
            if layer in FULL_LAYERS:
                history, before = state.full_slots.get(slot, (None, 0))
                if before != start:
                    raise ValueError("full-attention KV writes must follow absolute token order")
                if history is None:
                    history = self._history(self.device)
                    state.full_slots[slot] = history, start
                pool = self._slab(slot)
                full_pools.append(pool)
                visits.extend((*history, pool.keys, pool.values))
            else:
                visits.extend(state.ordinary.caches[slot])
        headers = []
        if short:
            if not overwrite or start%256 or end%256 or self.page_size!=256:
                raise ValueError('packed headers require whole pages')
            state.prepared_rows=None
            pages=(end-start)//self.page_size
            offsets=(0,255) if short==256 else (0,127,255)
            endpoints=torch.zeros((pages,len(offsets),2,64),dtype=torch.int32)
            tables=[]
            window=state.ordinary.caches[0][2].shape[0]
            for i in range(pages):
                pos=start+256*i
                physical=self._page(state,pos)
                tables.append(state.page_table)
                for j,offset in enumerate(offsets):
                    endpoints[i,j,0,0]=pos+offset
                    endpoints[i,j,1,0]=(pos+offset)&(window-1)
                    endpoints[i,j,1,1]=physical*256+offset
            hdr=endpoints.to(self.device)
            for i,table in enumerate(tables):
                for j in range(len(offsets)):
                    headers.extend((hdr[i,j,0,:1],table,self._origins,hdr[i,j,1,:2]))
            positions=torch.arange(start,end,dtype=torch.int32).to(self.device)
            return (*headers,*visits,positions)
        positions = None
        position = start
        state.prepared_rows = None
        while position < end:
            physical = self._page(state, position)
            offset = position % self.page_size
            stop = min(end, position - offset + self.page_size)
            if overwrite and (offset or stop-position!=self.page_size):
                raise ValueError('a partial KV page requires initialization')
            if offset == 0 and not overwrite:
                for pool in full_pools:
                    self._clear_page(pool, physical, offset)
            bank = self._prefill_headers(state, position, physical)
            if position == start and end - start <= bank.shape[2]:
                positions = bank[0, offset, :end - start]
            for row in range(offset, offset + stop - position):
                headers.extend((bank[0, row, :1], state.page_table, self._origins, bank[1, row, :2]))
            position = stop
        if positions is None:
            positions = torch.arange(start, end, dtype=torch.int32).to(self.device)
        return (*headers, *visits, positions)

    def sequence_inputs(self, state, position, *, dynamic_append=False, compact=False):
        pos = self._position(state, position)
        physical = self._page(state, position)
        offset = position % self.page_size
        prepared = getattr(state, "prepared_rows", None)
        state.prepared_rows = None
        rows = prepared[2] if prepared and prepared[:2] == (position, physical) else None
        visits = []
        for slot, layer in enumerate(VIRTUAL_LAYERS):
            if layer not in FULL_LAYERS:
                kh, vh, keys, values = state.ordinary.caches[slot]
                key_rows, value_rows = keys, values
                cursor = position & (keys.shape[0] - 1)
            else:
                pool = self._slab(slot)
                keys, values = pool.keys, pool.values
                history, before = state.full_slots.get(slot, (None, 0))
                if position != before:
                    raise ValueError("full-attention KV writes must follow absolute token order")
                if history is None:
                    history = self._history(self.device)
                    state.full_slots[slot] = (history, position)
                kh, vh = history
                self._clear_page(pool, physical, offset)
                key_rows, value_rows = pool.key_rows, pool.value_rows
                cursor = physical * self.page_size + offset
            visits.extend((kh, vh, keys, values))
            if not dynamic_append and (not compact or layer in FULL_LAYERS):
                item = rows[slot] if rows else None
                if item and item[0] is key_rows and item[1] is value_rows:
                    key, value = item[2:]
                else:
                    key = key_rows.narrow(0, cursor, 1)
                    value = value_rows.narrow(0, cursor, 1)
                visits.extend((key, value))
        header = pos, state.page_table, self._origins
        if dynamic_append:
            sliding = position & (state.ordinary.caches[0][2].shape[0] - 1)
            indices = torch.tensor([sliding, physical * self.page_size + offset], dtype=torch.int32).to(self.device)
            return (*header, indices, *visits)
        return (*header, *visits)

    def resident_sequence_inputs(self, states, positions, batch=None):
        tables, physical_rows, sliding_rows, lanes = [], [], [], []
        clear_pages = {} if os.environ.get("INKLING_ASYNC_PAGE_ZERO") == "1" else None
        for state, position in zip(states, positions, strict=True):
            if state.lane is None or any(cursor != position for _, cursor in state.full_slots.values()):
                raise ValueError("resident attention lanes must advance in token order")
            physical = self._page(state, position)
            offset = position % self.page_size
            if offset == 0:
                for slot in state.full_slots:
                    if clear_pages is None:
                        self._clear_page(self._slab(slot), physical, offset)
                    else:
                        clear_pages.setdefault(slot, []).append(physical)
            tables.append(state.page_table)
            physical_rows.append(physical * self.page_size + offset)
            sliding_rows.append(state.lane * self.base.capacity + (position & (self.base.capacity - 1)))
            lanes.append(state.lane)
        if clear_pages:
            with profile.span("resident_page_zero", device=self.device):
                zero = self._page_zero()
                for slot, physical_pages in clear_pages.items():
                    pool = self._slab(slot)
                    for _, consecutive in groupby(enumerate(sorted(physical_pages)), key=lambda row: row[1] - row[0]):
                        span = [page for _, page in consecutive]
                        rows = slice(span[0], span[-1] + 1)
                        copy_prefix_span((zero, zero), pool.keys[rows], pool.values[rows])
                ft.current_stream(self.device).synchronize()
        if self._resident_buffers is None:
            buffers = []
            for slot, layer in enumerate(VIRTUAL_LAYERS):
                buffers.extend(self.resident_lanes.visit_buffers(slot))
                if layer in FULL_LAYERS:
                    pool = self._slab(slot)
                    buffers.extend((pool.keys, pool.values))
            self._resident_buffers = tuple(buffers)
        width = len(positions)
        if batch is not None and batch.index_rows is not None:
            start,prior_lanes,prior_tables,bank=batch.index_rows
            step=positions[0]-start[0]
            if (0<=step<bank.shape[0] and prior_lanes==lanes and
                all(t is prev and pos-base==step for t,prev,pos,base in zip(tables,prior_tables,positions,start,strict=True))):
                return bank[step],self._origins,*tables,*self._resident_buffers

        columns = (width + 63) // 64 * 64
        extra = (4*width + columns - 1)//columns
        header = torch.zeros((4 + width + extra, columns), dtype=torch.int32)
        if max(positions)<4*self.page_size:
            pages=header[4+width:].reshape(-1)[:4*width].reshape(width,4)
            for lane,state in enumerate(states):
                pages[lane,:len(state.pages)]=torch.tensor(state.pages,dtype=torch.int32)
        header[:4, :width] = torch.tensor([positions, lanes, sliding_rows, physical_rows], dtype=torch.int32)
        header[4:4+width, 0] = header[0, :width]
        if batch is not None:

            count=min(min(self.page_size-pos%self.page_size,self.base.capacity-pos%self.base.capacity,
                          self.max_context-pos) for pos in positions)
            rows=header.expand(count,-1,-1).clone()
            delta=torch.arange(count,dtype=torch.int32)[:,None]
            rows[:,0,:width].add_(delta)
            rows[:,2,:width].add_(delta)
            rows[:,3,:width].add_(delta)
            rows[:,4:4+width,0].copy_(rows[:,0,:width])
            bank=rows.to(self.device)
            batch.index_rows=positions,lanes,tables,bank
            indices=bank[0]
        else:
            indices=header.to(self.device)
        return indices, self._origins, *tables, *self._resident_buffers

    def finish_sequence(self, state, position):
        for slot, (history, _) in state.full_slots.items():
            state.full_slots[slot] = history, position + 1

    def _clear_page(self, pool, physical, offset):
        if not offset:
            zero = self._page_zero()
            pool.keys[physical].copy_(zero)
            pool.values[physical].copy_(zero)

    def _page_zero(self):
        if self._zero_page is None:
            self._zero_page = torch.zeros(self._shape[1:], dtype=self.dtype).to(self.device)
        return self._zero_page

    def __call__(self, layer_idx, cache_slot, q_input, k_input, v_input, position, state, *, shared=False):
        if state.owner is not self._owner:
            raise ValueError('attention state belongs to another PagedDeviceAttention instance')
        if not 0 <= cache_slot < len(VIRTUAL_LAYERS) or VIRTUAL_LAYERS[cache_slot] != layer_idx:
            raise ValueError('cache slot does not correspond to this physical layer')
        pos = self._position(state, position)
        if layer_idx not in FULL_LAYERS:
            return self.base(layer_idx, cache_slot, q_input, k_input, v_input, position, state.ordinary, shared=shared)
        physical = self._page(state, position)
        pool = self._slab(cache_slot)
        if cache_slot not in state.full_slots:
            with profile.span("paged_history_allocate"):
                history = self._history(self.device)
                profile.allocate("kv_conv", history)
                state.full_slots[cache_slot] = (history, 0)
        history, next_position = state.full_slots[cache_slot]
        if position != next_position:
            raise ValueError('full-attention KV writes must follow absolute token order')
        weights = self.base.weights[layer_idx]
        kv, project, attention, finish = self._compile_pool(weights, pool)
        chunks = position // self.chunk_size + 1
        profile.count("paged_chunks_read_logical", chunks)
        profile.count("paged_kv_bytes_read_logical",
                      chunks * self.chunk_size * 2 * KV_HEADS * HEAD_DIM * pool.keys.element_size())
        with profile.location(paged_chunks=chunks, paged_bucket=self.max_context):
            offset = position % self.page_size
            self._clear_page(pool, physical, offset)
            row = physical * self.page_size + offset
            key = pool.keys.reshape(-1, KV_HEADS, HEAD_DIM).narrow(0, row, 1)
            value = pool.values.reshape(-1, KV_HEADS, HEAD_DIM).narrow(0, row, 1)
            profile.call("paged_kv_project_append", kv, k_input, v_input, pos, *weights.key_value,
                         *history, key, value, device=self.device)
            packed, q_gain, r_gain, bank, out = weights.query
            q, relative, sink, gate = profile.call("paged_query_project", project, q_input, pos,
                                                   packed, q_gain, r_gain, device=self.device)
            attended = profile.call("paged_gqa", attention, q, relative, sink, bank, pos, state.page_table,
                                    self._origins, pool.keys, pool.values, device=self.device)[0]
            result = profile.call("paged_output", finish, attended, gate, out, device=self.device)[0]
        state.full_slots[cache_slot] = history, position + 1
        return result
