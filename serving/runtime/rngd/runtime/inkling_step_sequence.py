from __future__ import annotations

import copy
import os
from dataclasses import replace

import furiosa.tcl as tcl
import torch

import inkling_experts as experts
import inkling_profile as profile
from attention_rows import join_attention_rows
from causal_prefill import causal_prefill_gqa
from hf_tile import hf_tile
from load_pages_aot import NATIVE_B5, emit_page_program
from causal_sliding import append_tile, causal_attention, prefill_sliding_mode
from exact_causal import row_banks
from batched_attention import BatchedDeviceAttention
from device_attention import (
    DeviceAttention, FULL_LAYERS, GROUPS, HEAD_DIM, HIDDEN, KV_HEADS, REL_DIM, REL_EXTENT,
    TAPS, VIRTUAL_LAYERS, _compile,
)
from fused_attention import dense_kv_gqa, specialization
from inkling_sequence import Capture
from paged_attention import paged_gqa, paged_gqa_tail_fresh, paged_gqa_tail_grouped
from paged_partial_tail import shared_partial_tail, shared_partial_tail_serial_fp8
from paged_projections import (
    append_projected_cache, append_projected_kv, output_projection_batch, project_gate_and_output,
    project_kv_batch, project_query_batch, project_query_without_gate, project_sharded_query_batch,
    sliding_append_attention, sliding_projected_attention,
)
from resident_projections import append_resident_kv, append_resident_kv_rows, attend_resident_sliding


def _arrange_inputs(state, prepared, width, fuse_attention):
    operator = state.operator
    position = state.position
    if width == 1:
        position_tensor = operator._position(state.attention, position)
    else:
        position_tensor = operator._position(state.attention, (position,) * width)
    operands = [*prepared, state.conv, *state.completed, position_tensor]
    for key_history, value_history, keys, values in state.attention.caches:
        slot = position & (keys.shape[0] - 1)
        operands.extend((key_history, value_history, keys, values))
        if not fuse_attention:
            operands.extend((keys.narrow(0, slot, 1), values.narrow(0, slot, 1)))
    return operands


def decode_step(engine, state, prepared, emit, sampler, lanes):
    width = prepared[0].shape[0]
    key = width, state.operator.capacity, emit
    fused_attention = width == 2
    operands = _arrange_inputs(state, prepared, width, fused_attention)
    plans = engine.dense_step_sequences
    if key not in plans:
        with profile.span("dense_step_sequence_build"):
            plans[key] = _build(engine, state, operands, width, emit, fused_attention)
    sequence, labels = plans[key]
    profile.count("layer_visits_submitted", 48)
    profile.count("layer_visits_enqueued", 48)
    profile.count("physical_positions", width)
    profile.count("dense_step_device_programs", len(labels))
    profile.count("dense_step_host_submissions")
    results = profile.call("dense_step_sequence", sequence.run, operands, device=engine.device)
    state.completed[:] = results[:4]
    state.position += 1
    engine.positions += 1
    engine.calls += 48
    if not emit:
        return None
    hidden = results[4]
    engine.selects += 1
    profile.count("head_rows", width)
    return engine.head(hidden) if sampler is None else sampler.select(engine.head, hidden, lanes)



def _build(engine, state, operands, width, emit, fused_attention):
    cap = Capture(engine.expert_modules, engine.device)
    refs = cap.inputs(operands)
    prepared, conv, completed, position = refs[:2], refs[2], refs[3:7], refs[7]
    cache_operands = 4 if fused_attention else 6
    caches_and_rows = tuple(refs[start:start + cache_operands] for start in range(8, len(refs), cache_operands))
    def attend(layer, slot, q, k, v, virtual):
        op = virtual.operator
        assert isinstance(op, (DeviceAttention, BatchedDeviceAttention))
        node_weights = op.weights[layer]
        shared = k is v
        if fused_attention:
            kh, vh, keys, values = caches_and_rows[slot]
            length = keys.shape[0]
            sliding = layer not in FULL_LAYERS
            shapes = specialization(node_weights, width, length)
            args = q, k, v, position, *node_weights.key_value, kh, vh, *node_weights.query, keys, values
            key = width, length, sliding, shared
            modules = engine.fused_attention_modules
            if key not in modules:
                modules[key] = _compile(dense_kv_gqa, args, engine.device, axes=shapes, capacity_mask=length - 1,
                                        sliding=sliding, shared=shared)
            return cap.emit(modules[key], args, label="kv_gqa_fused")[0]
        kv, attention = op._programs(layer, shared)
        if width == 1:
            q, k, v = (x.reshape(2304) for x in (q, k, v))
        kh, vh, keys, values, key_row, value_row = caches_and_rows[slot]
        cap.emit(kv, (k, v, position, *node_weights.key_value, kh, vh, key_row, value_row), label="kv_append")
        return cap.emit(attention, (q, position, *node_weights.query, keys, values), label="gqa")[0].reshape(width, 2304)

    return _capture_traversal(engine, state, cap, prepared, conv, completed, width, emit, attend)


def _hf_tile_pages(end,op):
    if (os.environ.get("INKLING_HF_FULL_TILE")!="1" or end>4096 or op.chunk_size!=4096
            or op.page_size!=256 or op.kv_type!=tcl.f8_e4):
        return 0
    return 1<<((end-1)//op.page_size).bit_length()

def _prefix_attention(states, operator):
    if len(states) == 1:
        single_contiguous = operator.enable_contiguous_single_gqa or operator.enable_single_reference_prefix
        if not (operator.enable_contiguous_gqa and single_contiguous):
            return 0, None, False, False
    elif not operator.enable_shared_gqa:
        return 0, None, False, False
    position = min(state.position for state in states)
    same_position = all(state.position == position for state in states)
    if not (same_position or operator.enable_prefix_continuation):
        profile.count("gqa_unshared_mixed_positions_disabled")
        return 0, None, False, False
    chunks = 0
    for index, pages in enumerate(zip(*(state.attention.pages for state in states))):
        if (index + 1) * operator.page_size > position or any(page != pages[0] for page in pages[1:]):
            break
        if (index + 1) % operator.pages_per_chunk == 0:
            chunks += 1
    scan_tail = any(chunks != state.position // operator.chunk_size for state in states)
    if not chunks:
        profile.count("gqa_unshared_no_complete_tile")
        return 0, None, False, False
    if scan_tail and not operator.enable_prefix_continuation:
        profile.count("gqa_unshared_private_tiles_disabled")
        return 0, None, False, False
    first_page = None
    if operator.enable_contiguous_gqa:
        pages = states[0].attention.pages
        start = pages[0]
        end = start + operator.chunks * operator.pages_per_chunk
        if (end <= operator.arena.capacity + 1
                and all(page == start + index for index, page in enumerate(pages[:chunks * operator.pages_per_chunk]))):
            first_page = start
    aged = (first_page is not None and operator.enable_aged_gqa
            and position - chunks * operator.chunk_size + 1 >= REL_EXTENT)
    if len(states) == 1 and first_page is None:
        profile.count("gqa_unshared_noncontiguous_single_lane")
        return 0, None, False, False
    if not same_position and not aged:
        profile.count("gqa_unshared_relative_bias_required")
        return 0, None, False, False
    return chunks, first_page, aged, scan_tail


def _partial_tail_page(states, pages_per_chunk, complete_chunks):
    first = complete_chunks * pages_per_chunk
    stop = first + pages_per_chunk - 1
    common = states[0].attention.pages[first:stop]
    if len(common) != pages_per_chunk - 1 or common != list(range(common[0], common[0] + len(common))):
        return None
    if any(len(state.attention.pages) <= stop or state.attention.pages[first:stop] != common for state in states):
        return None
    return common[0]


class DecodeBatchAllocationError(RuntimeError):
    """A batched workspace or graph could not be prepared before model execution."""


def _decode_prefix_plan(states, operator, batch):
    if batch is None:
        return _prefix_attention(states, operator)
    positions = tuple(state.position for state in states)
    first, last = min(positions), max(positions)
    chunk, offset = divmod(first, operator.chunk_size)
    geometry = (chunk, last // operator.chunk_size, first == last, offset + 1 >= REL_EXTENT)


    if batch.prefix_geometry != geometry:
        batch.prefix_plan = _prefix_attention(states, operator)
        batch.prefix_geometry = geometry
    else:
        profile.count("decode_prefix_plan_reused")
    return batch.prefix_plan


def paged_decode_step(engine, states, prepared, conv, completed, emit, sampler, lanes, *, batch=None, select_tokens=True, inline_ids=False):
    operator = states[0].operator
    width = len(states)
    resident = (operator.enable_batch_projection and (width > 1 or operator.resident_single)
                and all(state.attention.lane is not None for state in states))
    batch_projection = operator.enable_batch_projection and (width > 1 or resident)
    dynamic_append = batch_projection and not resident and operator.enable_dynamic_append
    operands = [*prepared, conv, *completed]
    if any(state.operator is not operator for state in states):
        raise ValueError("a physical paged batch must use one page pool")
    with profile.span("paged_sequence_inputs"):
        if resident:
            operands.extend(operator.resident_sequence_inputs([state.attention for state in states],
                                                               [state.position for state in states],batch))
        else:
            for state in states:
                operands.extend(operator.sequence_inputs(state.attention, state.position, dynamic_append=dynamic_append,compact=width==1 and not batch_projection and engine.boost.compact))
    with profile.span("decode_prefix_plan"):
        shared_chunks, contiguous_start, old_prefix, scan_tail = _decode_prefix_plan(states, operator, batch)
    contiguous = contiguous_start is not None
    single_reference_prefix = width == 1 and contiguous and operator.enable_single_reference_prefix
    if batch_projection and not resident:
        operands.append(torch.tensor([state.position for state in states], dtype=torch.int32).to(engine.device))
    if contiguous:
        operands.extend(operator.contiguous_inputs(contiguous_start))
    tail_pages = operator.pages_per_chunk
    grouped_tail = (resident and bool(shared_chunks) and not scan_tail and width % 8 == 0
                    and operator.enable_grouped_tail and not operator.enable_explicit_append
                    and not operator.enable_partial_tail_gqa)
    if shared_chunks:
        if scan_tail:
            operands.extend(operator.private_page_table(state.attention, shared_chunks) for state in states)
            operands.append(operator.private_chunk_origins(shared_chunks))
        else:
            if operator.enable_small_tail:
                last_private_page = max(state.position % operator.chunk_size for state in states) // operator.page_size
                tail_pages = 1 << last_private_page.bit_length()
            if grouped_tail:
                operands.append(operator.private_tile_rows([state.attention for state in states], shared_chunks,
                                                          tail_pages))
            else:
                operands.extend(state.attention.page_table[shared_chunks, :tail_pages] for state in states)
            operands.append(operator._origins[shared_chunks:shared_chunks + 1])
        operands.append(torch.tensor([shared_chunks], dtype=torch.int32).to(engine.device))
    partial_tail = False
    if (resident and shared_chunks and not scan_tail and width % 8 == 0 and operator.enable_partial_tail_gqa
            and operator.kv_type == tcl.f8_e4 and operator.page_size == 256 and operator.pages_per_chunk == 16):
        first = _partial_tail_page(states, operator.pages_per_chunk, shared_chunks)
        if first is not None:
            final = (shared_chunks + 1) * operator.pages_per_chunk - 1
            page_ids = [state.attention.pages[final] for state in states]
            operands.append(torch.tensor(page_ids, dtype=torch.int32).to(engine.device))
            operands.extend(operator.partial_tail_inputs(first))
            partial_tail = True
    explicit_append = resident and shared_chunks and not scan_tail and not partial_tail and operator.enable_explicit_append
    private_tail_offsets = (operator.enable_private_tail_offsets and bool(shared_chunks)
                            and not (scan_tail or grouped_tail or partial_tail or explicit_append))
    if private_tail_offsets or (partial_tail and operator.serial_partial_tail):

        offsets = torch.zeros((width, 64), dtype=torch.int32)
        tile_origin = shared_chunks * operator.chunk_size
        offsets[:, 0] = torch.tensor([state.position - tile_origin for state in states], dtype=torch.int32)
        operands.append(offsets.to(engine.device))
    short_pages = (4 if resident and width>1 and not shared_chunks and
                      max(s.position for s in states)<4*operator.page_size else 0)
    if (width == 1 and not resident and not shared_chunks and states[0].position < operator.chunk_size
            and os.environ.get("INKLING_B1_SHORT_PAGES") == "1" and os.getenv("INK_SHORT_PATH","legacy")!="paged"):
        pages = 1 << (states[0].position // operator.page_size).bit_length()
        if pages < operator.pages_per_chunk:
            short_pages = 8 if os.getenv("REGION")=="joint" and operator.pages_per_chunk==16 and pages<=8 else pages
    hf_pages=(_hf_tile_pages(states[0].position+1,operator)
              if width==1 and not resident and not shared_chunks else 0)
    recent_tiles = 0
    if (width == 1 and not resident and not shared_chunks and operator.chunk_size == 4096
            and operator.kv_type == tcl.f8_e4 and os.environ.get("INKLING_B1_PAGED_OLD", "0") == "1"):
        position = states[0].position
        older = (position - (REL_EXTENT - 1)) // operator.chunk_size
        if older > 0:
            recent_tiles = position // operator.chunk_size + 1 - older
            end = older + recent_tiles
            operands.extend((states[0].attention.page_table[older:end],operator.private_chunk_origins(older)[:recent_tiles]))
    partial_window = width==1 and not resident and states[0].position<256
    key = (operator, width, emit, partial_window, recent_tiles, hf_pages, bool(shared_chunks), batch_projection, dynamic_append, resident, contiguous,
           old_prefix, tail_pages, scan_tail, partial_tail, partial_tail and operator.serial_partial_tail,
           single_reference_prefix, bool(explicit_append), grouped_tail, private_tail_offsets,
           operator.enable_wide_attention_join, short_pages, inline_ids)
    end_label=None
    if (engine.boost.end_policy and not shared_chunks
            and ((width==1 and not resident)
                 or (resident and width in (2,4) and os.getenv("INK_RESIDENT_END")=="1"))
            and not short_pages and not recent_tiles and not hf_pages and operator.max_context==131072
            and operator.kv_type==tcl.f8_e4 and operator.page_size==256 and operator.chunk_size==4096):
        from endviews import layout,lane_plans,lane_tail
        geom=[layout(a.position) for a in states]
        long_ok=width==1 or os.getenv("INK_BATCH_LONG")=="1"
        individual=width>1 and os.getenv("INK_INDIVIDUAL_END")=="1"
        end_label=lane_plans(geom,engine.boost.end_shapes,engine.boost.end_policy,
                os.getenv("INK_TERMINAL")=="mask",os.getenv("INK_LONG_KV","") if long_ok else "",
                os.getenv("INK_RANGE_KV","") if long_ok else "",individual)
        if long_ok and engine.boost.old_host and engine.boost.distance:
            from endviews import distance_select
            end_label=distance_select(end_label,geom,engine.boost.distance,individual)
        if isinstance(end_label,tuple):


            if not hasattr(engine.boost,"lane_keys"):engine.boost.lane_keys=set()
            budget=int(os.getenv("INK_LANE_LIMIT","48"))
            plan_key=key+(end_label,)
            if len(engine.boost.lane_keys)>=budget and plan_key not in engine.boost.lane_keys:
                end_label=None
            else:engine.boost.lane_keys.add(plan_key)
        if end_label:
            key=key+(end_label,)
            if engine.boost.old_host:
                for j,a in enumerate(states):
                    label=end_label[j] if isinstance(end_label,tuple) else end_label
                    if label=='directrest_slim' or label.startswith('directv56n'):operands.append(engine.boost.host_tables(a.attention,label))
            for j,a in enumerate(states):
                label=end_label[j] if isinstance(end_label,tuple) else end_label
                operands.extend(lane_tail(a.position,a.attention.page_table,engine.boost.ladder,label))

    ring_full=(width==1 and states[0].position>=1023 and operator.base.capacity==1024 and os.getenv("INK_SKIP_MASK")=="1")
    if ring_full:key=(*key,"full_slide_1024")
    sample=None
    if inline_ids and sampler is not None:
        sample=sampler.inline_spec(width)
        operands.extend(sampler.inline_operands(engine.head,width))
        key=(*key,("inline_sample",*sample))
    plans = engine.paged_step_sequences
    if key not in plans:
        with profile.span("paged_step_sequence_build"):
            try:
                plans[key] = _build_paged(engine, states[0], operands, width, emit, bool(shared_chunks), batch_projection,
                                         dynamic_append, resident, contiguous, old_prefix, tail_pages,
                                         scan_tail=scan_tail, partial_tail=partial_tail,
                                         single_reference_prefix=single_reference_prefix, explicit_append=explicit_append,
                                         grouped_tail=grouped_tail, private_tail_offsets=private_tail_offsets,short_pages=short_pages,inline_ids=inline_ids,recent_tiles=recent_tiles,hf_pages=hf_pages,end_label=end_label,ring_full=ring_full,sample=sample)
                profile.record_program_plan(plans[key][1], phase="decode", width=width,
                                            shared_chunks=shared_chunks, partial_tail=partial_tail)
            except torch.OutOfMemoryError as error:
                if batch is None:
                    raise
                raise DecodeBatchAllocationError(f"cannot build a decode graph for {width} requests") from error
    sequence, labels = plans[key]
    if emit and sampler is None:
        profile.sdk_sequence_labels((*labels, "lm_head_greedy") if select_tokens and not inline_ids else labels)
    engine.boost.labels=labels
    if hasattr(engine,'submitted57'):engine.submitted57.append(('paged_step_sequence',width,list(labels)))
    results = profile.call("paged_step_sequence", sequence.run, operands, device=engine.device)
    for state in states:
        operator.finish_sequence(state.attention, state.position)
        state.position += 1
    engine.positions += 1
    engine.calls += 48
    profile.count("paged_step_device_programs", len(labels))
    profile.count("paged_step_host_submissions")
    if shared_chunks:
        profile.count("shared_attention_chunks", shared_chunks)
        if scan_tail:
            profile.count("private_attention_scans", width)
        else:
            profile.count("private_attention_pages", tail_pages)
    if contiguous:
        profile.count("contiguous_attention_chunks", shared_chunks)
    if old_prefix:
        profile.count("aged_attention_chunks", shared_chunks)
    if partial_tail:
        profile.count("shared_attention_tail_pages", operator.pages_per_chunk - 1)
    if grouped_tail:
        profile.count("grouped_private_attention_lanes", width)
    if batch_projection:
        profile.count("batched_attention_projection_visits", 48)
    if resident:
        profile.count("resident_attention_visits", 48)
    profile.count("layer_visits_submitted", 48)
    profile.count("layer_visits_enqueued", 48)
    profile.count("physical_positions", width)
    if not emit or not select_tokens:
        return results[:4], None
    engine.selects += 1
    profile.count("head_rows", width)
    hidden = results[4]
    if width == 1 and states[0].capture_prefix_readout:
        states[0].attention.prefix_readout = hidden
    if inline_ids:
        return results[:4], (results[5] if sample is None else results[5][:width])
    return results[:4], engine.head(hidden) if sampler is None else sampler.select(engine.head, hidden, lanes)


def _prefill_page_span(operator, start, width):
    if (width != 8 or not NATIVE_B5 or operator.chunk_size != 4096 or operator.page_size != 256
            or operator.kv_type != tcl.f8_e4 or os.environ.get("INKLING_PREFILL_PAGED_OLD", "1") != "1"):
        return 0, 0
    last = start + width - 1
    size = operator.chunk_size
    first_recent = (start - 1023) // size
    if (first_recent < 1 or start // size != last // size
            or (last - 1023) // size != first_recent):
        return 0, 0
    return first_recent, last // size + 1 - first_recent


def paged_prefill_step(engine, state, prepared, emit, sampler, lanes, active=None):
    """Reuse projections across consecutive tokens while appending KV in causal order."""
    operator = state.operator
    width = prepared[0].shape[0]
    start = state.position
    positions = range(start, start + width)
    if width not in (*engine.expert_batch_widths,16,32,64,128,256,512,1024) or positions.stop > engine.capacity:
        raise ValueError("unsupported Inkling prefill width or position")
    causal_sliding = prefill_sliding_mode(
        operator.causal_sliding_prefill, width, positions.stop, operator.base.capacity, REL_EXTENT,
    )
    key = (operator, width, emit, operator.enable_causal_prefill_gqa,
           operator.enable_wide_attention_join, causal_sliding)
    grouped_full = (operator.enable_full_grouped_prefill and width == 8
                    and positions.stop <= operator.page_size)
    hf_pages=_hf_tile_pages(positions.stop,operator)
    first_recent, prefill_recent = _prefill_page_span(operator, start, width)
    key = (*key, grouped_full, hf_pages, prefill_recent)
    edge_plan=engine.boost.recent_plan(start,width)
    if edge_plan:key=(*key,edge_plan)
    physical=width
    if active is not None:
        assert 8<active<physical<=256 and start%256==0 and positions.stop<=operator.max_context
        key=(*key,"valid56")
    else:active=width
    plans = engine.paged_prefill_sequences
    if width not in engine.prefill_blocks:
        empty = torch.zeros(width, HIDDEN, dtype=torch.float32).to(engine.device)
        engine.prefill_blocks[width] = (empty,) * 4
    operands = [*prepared, state.conv, *engine.prefill_blocks[width]]
    overwrite=(os.getenv("INK_FULL_PAGE_OVERWRITE")=="1" and os.getenv("INK_PUSH")=="1"
               and operator.page_size==256 and start%256==0 and width%256==0 and operator._shape[0]==2177
               and operator.chunk_size==4096 and operator.kv_type==tcl.f8_e4 and not hf_pages and not prefill_recent
               and engine.boost.prefill_batch in ("splitbatch_256_16_std","splitbatch_128_16_std"))
    short=(overwrite and os.getenv('INK_PACK_HEADERS')=='1' and os.getenv('INK_WINDOW')=='1'
           and operator.base.capacity==1024 and os.getenv('INK_RESIZE_PREFILL')=='1')
    if short:
        short=int(engine.boost.prefill_batch.split('_')[1])
        key=(*key,'push-boundaries',short)
    with profile.span("paged_prefill_sequence_inputs"):
        operands.extend(operator.prefill_sequence_inputs(state.attention, start, positions.stop, overwrite=overwrite, short=short))
        if prefill_recent:
            recent = slice(first_recent, first_recent + prefill_recent)
            operands.extend((state.attention.page_table[recent], operator.private_chunk_origins(first_recent)[:prefill_recent]))
    if active<width:
        operands.append(torch.arange(active,active+3,dtype=torch.int32).to(engine.device))

        real=[active-4+((j-active)&3)for j in range(4)]
        operands.append(torch.tensor(real,dtype=torch.int32).to(engine.device))
    if key not in plans:
        with profile.span("paged_prefill_sequence_build"):
            plans[key] = _build_paged(engine, state, operands, width, emit, False, True, True, False, False, False,
                                      operator.pages_per_chunk, prefill=True, causal_sliding=causal_sliding,hf_pages=hf_pages,
                                      prefill_recent=prefill_recent,edge_plan=edge_plan,short_headers=short,pad56=active<width)
            profile.record_program_plan(plans[key][1], phase="prefill", width=width)
    sequence, labels = plans[key]
    if overwrite:

        if labels.count("push_256_00_std")!=8*(width//256):
            raise RuntimeError("missing full-page KV producer")
    if hasattr(engine,'submitted57'):engine.submitted57.append(('paged_prefill_step_sequence',width,list(labels)))
    saved57=[]
    if active<width and start>=1024:


        first=start%1024+active
        limit=start%1024+width
        assert limit<=1024
        for record in state.attention.ordinary.caches:
            if record is None:continue
            for slab in record[2:]:
                assert slab.shape[0]==1024
                view=slab[first:limit]
                saved57.append((view,view.clone()))
    results = profile.call("paged_prefill_step_sequence", sequence.run, operands, device=engine.device)
    for original,saved in saved57:original.copy_(saved)
    operator.finish_sequence(state.attention, start+active-1)
    state.completed[:] = [block[active-1:active] for block in results[:4]]
    state.position = start+active
    engine.positions += width
    engine.calls += 48
    profile.count("prefill_step_device_programs", len(labels))
    profile.count("layer_visits_submitted", 48)
    profile.count("layer_visits_enqueued", 48)
    profile.count("physical_positions", width)
    if not emit:
        return None
    engine.selects += 1
    profile.count("head_rows", 1)
    hidden = results[4][active-1:active]
    if state.capture_prefix_readout:
        state.attention.prefix_readout = hidden
    return engine.head(hidden) if sampler is None else sampler.select(engine.head, hidden, lanes)


def _build_paged(engine, state, operands, width, emit, share_prefix, batch_projection, dynamic_append, resident,
                 contiguous, old_prefix, tail_pages, *, prefill=False, short_headers=False, scan_tail=False, partial_tail=False,
                 single_reference_prefix=False, explicit_append=False, grouped_tail=False, private_tail_offsets=False,short_pages=0, causal_sliding=False, inline_ids=False,recent_tiles=0,hf_pages=0,prefill_recent=0,end_label=None,edge_plan=(),ring_full=False,pad56=False,sample=None):
    cap = Capture(engine.expert_modules, engine.device)
    refs = cap.inputs(operands)
    if sample:
        cap.sample=(sample,refs[-5:])
        refs=refs[:-5]
    cap.ring_full=ring_full
    if pad56:
        cap.selected56=refs[-2]
        cap.real_taps57=refs[-1]
        refs=refs[:-2]
    if end_label:
        block=3*width
        suffix_views=refs[-block:]
        if width==1:cap.end_attention=(end_label,suffix_views)
        refs=refs[:-block]
        if engine.boost.old_host:
            labels56=end_label if isinstance(end_label,tuple) else [end_label]*width
            active56=[j for j,label in enumerate(labels56) if label=='directrest_slim' or label.startswith('directv56n')]
            if active56:
                extra56=refs[-len(active56):]
                refs=refs[:-len(active56)]
                if width==1:cap.host_pages=extra56[0]
                else:cap.multi56=dict(zip(active56,extra56,strict=True))
    if inline_ids:
        from inkling_kernels.inkling_input import inkling_input_lookup
        ids = refs[0]
        residual, inverse = engine.input_residual, engine.input_inverse
        args = (ids, residual, inverse, engine.layers[0]["norms"][0])
        axes = dict(T=width,V=residual.shape[0],D=residual.shape[1],Page=inverse.shape[0],Lane=inverse.shape[1])
        lookup = engine.ops._prepare(inkling_input_lookup,axes,args)
        refs = (*cap.emit(lookup,args,label="inkling_input_lookup"), *refs[1:])
    if private_tail_offsets or (partial_tail and state.operator.serial_partial_tail):
        offsets = refs[-1]
        refs = refs[:-1]
    if prefill_recent:
        recent_table, recent_origins = refs[-2:]
        refs = refs[:-2]
    prepared, conv, completed = refs[:2], refs[2], refs[3:7]
    header_size, visit_size = (4, 4) if dynamic_append else (3, 6)
    if width==1 and not resident and not batch_projection and not prefill and engine.boost.compact:


        expanded=list(refs[:10])
        cursor=10
        for layer in VIRTUAL_LAYERS:
            size=6 if layer in FULL_LAYERS else 4
            expanded.extend(refs[cursor:cursor+size])
            if size==4:expanded.extend((None,None))
            cursor+=size
        refs=(*expanded,*refs[cursor:])
    stride = header_size + visit_size * len(VIRTUAL_LAYERS)
    operator = state.operator
    direct_count = 2 * sum(layer in FULL_LAYERS for layer in VIRTUAL_LAYERS)
    if partial_tail:
        private_ids = refs[-direct_count - 1]
        partial_views = iter(refs[-direct_count:])
        shared_tail = {slot: (next(partial_views), next(partial_views)) for slot, layer in enumerate(VIRTUAL_LAYERS)
                       if layer in FULL_LAYERS}
        refs = refs[:-direct_count - 1]
    cutoff = refs[-1] if share_prefix else None
    split_query_gate = width >= 16 and operator.enable_split_query_gate
    tail_table_count = 1 if grouped_tail else width
    tail_tables = refs[-tail_table_count - 2:-2] if share_prefix else ()
    tail_origin = refs[-2] if share_prefix else None
    suffix = tail_table_count + 2
    direct_views = iter(refs[-suffix - direct_count:-suffix]) if contiguous else iter(())
    direct = {slot: (next(direct_views), next(direct_views)) for slot, layer in enumerate(VIRTUAL_LAYERS)
              if contiguous and layer in FULL_LAYERS}
    if resident:
        rows, lane_ids, sliding_slots, full_slots = (refs[7][i][:width] for i in range(4))
        scalar_positions = tuple(refs[7][4 + i][:1] for i in range(width))
        if short_pages:
            compact_ids=refs[7][4+width:].reshape(-1)[:width*4].reshape(width,4)
        origin = refs[8]
        tables = refs[9:9 + width]
        if hasattr(cap,"multi56"):
            cap.row56={id(t):cap.multi56[j] for j,t in enumerate(tables) if j in cap.multi56}
            cap.phases56={k:0 for k in cap.row56}
        if end_label:
            cap.end_by_table={id(t):(end_label[j] if isinstance(end_label,tuple) else end_label,suffix_views[j*3:(j+1)*3]) for j,t in enumerate(tables)}
        visit_buffers = refs[9 + width:9 + width + 4 * len(VIRTUAL_LAYERS)]
    elif prefill and short_headers:
        assert width%256==0 and header_size==4
        offsets=(0,255) if short_headers==256 else (0,127,255)
        start=7+(width//256)*len(offsets)*header_size
        buffers=refs[start:-1]
        assert len(buffers)==4*len(VIRTUAL_LAYERS)
        cache_refs=[None]*width
        for i in range(width//256):
            for j,off in enumerate(offsets):
                begin=7+(len(offsets)*i+j)*header_size
                cache_refs[256*i+off]=(*refs[begin:begin+header_size],*buffers)
        positions=refs[-1]
    elif prefill:
        buffer_start = 7 + width * header_size
        buffers = refs[buffer_start:-1]
        cache_refs = [(*refs[7 + i * header_size:7 + (i + 1) * header_size], *buffers) for i in range(width)]
        positions = refs[-1]
    else:
        cache_refs = [refs[7 + i * stride:7 + (i + 1) * stride] for i in range(width)]
        positions = refs[7 + width * stride] if batch_projection else None

    def join(rows):
        def remainder(blocks):
            return experts.join_rows(blocks, lambda _, name, kernel, axes, args, device:
                                     cap.run(name, kernel, axes, args), engine.expert_modules, engine.device)
        if operator.enable_wide_attention_join:
            return join_attention_rows(cap, rows, remainder)
        return remainder(rows)

    def shared_attended(slot, bank, full_queries, packed_queries=None, fresh_rows=None):
        prefix, tail = operator.compile_shared(operator._slabs[slot], width, contiguous=contiguous,
                                               old_prefix=old_prefix, tail_pages=tail_pages, scan_tail=scan_tail,
                                               single_reference_prefix=single_reference_prefix,
                                               private_tail_offsets=private_tail_offsets)
        *_, pos, table, origins, keys, values = full_queries[0]
        if single_reference_prefix:
            query, relative, sink = full_queries[0][:3]
            state = cap.emit(prefix, (query, relative, sink, bank, pos, cutoff, origins, *direct[slot]),
                             label="contiguous_single_prefix")
            if private_tail_offsets:
                inputs = (query, relative, bank, offsets[0][:1], tail_tables[0], keys, values, *state)
                label = "paged_gqa_single_suffix_offset"
            else:
                private = (cutoff, tail_tables[0], tail_origin) if scan_tail else (tail_tables[0], tail_origin)
                inputs = (query, relative, bank, pos, *private, keys, values, *state)
                label = "paged_gqa_single_suffix"
            result, = cap.emit(tail, inputs, label=label)
            return [result]
        if packed_queries is None:
            packed_queries = [join([tensor.reshape(1, -1) for tensor in part]).reshape(width, *part[0].shape)
                              for part in zip(*(row[:3] for row in full_queries), strict=True)]
        if contiguous:
            prefix_inputs = (*packed_queries, bank, pos, cutoff, origins, *direct[slot])
            label = "contiguous_gqa_prefix"
        else:
            prefix_inputs = (*packed_queries, bank, pos, cutoff, table, origins, keys, values)
            label = "paged_gqa_shared_prefix"
        maximum, normalizer, value = cap.emit(prefix, prefix_inputs, label=label)
        if grouped_tail:
            q, r, _ = packed_queries
            dims = dict(B=8, H=KV_HEADS, G=GROUPS, D=HEAD_DIM, R=REL_DIM, E=REL_EXTENT + 1,
                        T=1, P=tail_pages, N=keys.shape[0], A=operator.page_size, KVType=operator.kv_type)
            groups = []
            for start in range(0, width, 8):
                take = slice(start, start + 8)
                args = (q[take], r[take], bank, rows[take], tail_tables[0][take], tail_origin, keys, values,
                        maximum[take], normalizer[take], value[take])
                result, = emit_projection(paged_gqa_tail_grouped, args, dims,
                                          split_heads=tail_pages * operator.page_size >= 4096)
                groups.append(result.reshape(8, KV_HEADS * GROUPS * HEAD_DIM))
            return join(groups).reshape(width, KV_HEADS, GROUPS, HEAD_DIM)
        if partial_tail:
            q, r, _ = packed_queries
            tail_keys, tail_values = shared_tail[slot]
            kernel = shared_partial_tail_serial_fp8 if operator.serial_partial_tail else shared_partial_tail
            axes = dict(B=8, H=KV_HEADS, G=GROUPS, D=HEAD_DIM, R=REL_DIM, E=REL_EXTENT + 1,
                        T=1, S=tail_keys.shape[0], A=operator.page_size, N=keys.shape[0], KVType=operator.kv_type)
            groups = []
            for start in range(0, width, 8):
                take = slice(start, start + 8)
                if operator.serial_partial_tail:
                    axes["Pad"] = offsets.shape[1]
                    locations = (offsets[take],)
                else:
                    locations = (rows[take], tail_origin)
                args = (q[take], r[take], bank, *locations, private_ids[take], tail_keys, tail_values,
                        keys, values, maximum[take], normalizer[take], value[take])
                result, = emit_projection(kernel, args, axes)
                groups.append(result.reshape(8, KV_HEADS * GROUPS * HEAD_DIM))
            return join(groups).reshape(width, KV_HEADS, GROUPS, HEAD_DIM)
        attended = []
        for row, (query, relative, _, _, pos, _, _, keys, values) in enumerate(full_queries):
            if private_tail_offsets:
                args = (query, relative, bank, offsets[row][:1], tail_tables[row], keys, values,
                        maximum[row], normalizer[row], value[row])
                label = "paged_gqa_private_tail_offset"
            else:
                private = (cutoff, tail_tables[row], tail_origin) if scan_tail else (tail_tables[row], tail_origin)
                args = (query, relative, bank, pos, *private, keys, values, maximum[row], normalizer[row], value[row])
                label = "paged_gqa_private_scan" if scan_tail else "paged_gqa_private_tail"
            if fresh_rows is None:
                passed, = cap.emit(tail, args, label=label)
            else:
                dims = dict(H=KV_HEADS, G=GROUPS, D=HEAD_DIM, R=REL_DIM, E=REL_EXTENT + 1, T=1,
                            P=tail_pages, N=keys.shape[0], A=operator.page_size, KVType=operator.kv_type)
                fresh = tuple(tensor[row:row + 1] for tensor in fresh_rows)
                passed, = emit_projection(paged_gqa_tail_fresh, (*args, *fresh), dims,
                                          split_heads=tail_pages * operator.page_size >= 4096)
            attended.append(passed)
        return attended

    def emit_projection(kernel, args, axes, **constexpr):
        key = kernel, tuple(axes.items()), tuple(constexpr.items())
        programs = operator.batch_projection_programs
        if key not in programs:
            programs[key] = _compile(kernel, args, engine.device, axes=axes, **constexpr)
        return cap.emit(programs[key], args, label=kernel.__name__)

    def join_projections(parts):
        outputs=[]
        for segments in zip(*parts,strict=True):
            tail=segments[0].shape[1:]
            result=join([z.reshape(z.shape[0],-1) for z in segments])
            outputs.append(result.reshape(width,*tail))
        return tuple(outputs)

    def query_projection(weights, hidden, positions, heads, full):
        packed, q_gain, r_gain, _, _ = weights.query
        axes = dict(heads, B=width, X=HIDDEN, P=packed.shape[0], R=REL_DIM)
        if split_query_gate:
            gate_rows = KV_HEADS * GROUPS * HEAD_DIM
            query_weight, gate_weight = packed.split((packed.shape[0] - gate_rows, gate_rows))
            axes["P"] = query_weight.shape[0]
            q, r, sink = emit_projection(project_query_without_gate,
                                         (hidden, positions, query_weight, q_gain, r_gain), axes, full=full)
            return q, r, sink, gate_weight
        if weights.sharded_query is not None and width in operator.sharded_query_widths:
            packed = weights.sharded_query
            axes.update(C=packed.shape[0], P=packed.shape[1])
            return emit_projection(project_sharded_query_batch, (hidden, positions, packed, q_gain, r_gain),
                                   axes, full=full)
        qtile=int(os.getenv("INK_PROJECT_Q","0"))
        if prefill and qtile and width>=qtile:
            if width%qtile or qtile>128:raise ValueError(qtile)
            from paged_projections import narrow_query
            parts=[emit_projection(narrow_query if qtile==128 else project_query_batch,
                     (hidden[i:i+qtile],positions[i:i+qtile],packed,q_gain,r_gain),
                     dict(axes,B=qtile),full=full) for i in range(0,width,qtile)]
            return join_projections(parts)
        if (not prefill and width==2) or (prefill and width>=128):
            from paged_projections import narrow_query
            return emit_projection(narrow_query,(hidden,positions,packed,q_gain,r_gain),axes,full=full)
        return emit_projection(project_query_batch, (hidden, positions, packed, q_gain, r_gain), axes, full=full)

    def finish_projection(attended, query_input, gate, out, heads):
        projection_width = width if prefill and width>=64 and os.getenv("INK_FULL_OUT")=="1" else min(width,32)
        axes = dict(heads, B=projection_width, X=HIDDEN)
        outputs = []
        for first in range(0, width, projection_width):
            rows = slice(first, first + projection_width)
            if split_query_gate:
                axes["Q"] = gate.shape[0]
                projected, = emit_projection(project_gate_and_output, (query_input[rows], attended[rows], gate, out), axes)
            else:
                from paged_projections import narrow_output
                projected, = emit_projection(narrow_output if (not prefill and width==2) or projection_width>32 else output_projection_batch, (attended[rows], gate[rows], out), axes)
            outputs.append(projected)
        return join(outputs)

    accel=engine.boost
    fast=((prefill and accel.prefill) or (not prefill and accel.gstyle!="base")) and operator.max_context==131072 and operator.dtype==torch.float8_e4m3fn
    def attend_pages(gqa,args):
        if fast:
            return accel.attention(cap,operator,args,prefill)
        return cap.emit(gqa,args,label="paged_gqa")[0]
    def attend_resident(layer, slot, q, k, v, virtual):
        weights = operator.base.weights[layer]
        full = layer in FULL_LAYERS
        kh, vh, keys, values = visit_buffers[slot * 4:slot * 4 + 4]
        flat_keys, flat_values = (tensor.reshape(-1, KV_HEADS, HEAD_DIM) for tensor in (keys, values))
        heads = dict(H=KV_HEADS, G=GROUPS, D=HEAD_DIM)
        if not full and hasattr(cap,'team'):
            result=cap.team[3](layer,slot,weights,q,k,v)
            if result is not None:return result
        slot_ids = full_slots if full else sliding_slots
        kv_type = operator.kv_type if full else tcl.bf16
        append_axes = dict(B=width, X=HIDDEN, T=1, A=2, H=KV_HEADS, D=HEAD_DIM,
                           P=TAPS, L=kh.shape[0], S=flat_keys.shape[0], KVType=kv_type)
        append = append_resident_kv_rows if explicit_append and full else append_resident_kv
        fused_query = None
        if (full and width == 2 and not prefill and not explicit_append and not split_query_gate
                and weights.sharded_query is None and os.getenv("INK_FULL_FUSE") == "1"):
            from fullfuse import append_narrow_query
            packed_q, q_gain, r_gain, _, _ = weights.query
            appended, *fused_query = emit_projection(
                append_narrow_query, (k, v, rows.reshape(width, 1), *weights.key_value, kh, vh, flat_keys, flat_values,
                                      lane_ids, slot_ids, q, rows, packed_q, q_gain, r_gain),
                dict(append_axes, Q=packed_q.shape[0], G=GROUPS, R=REL_DIM), full=full, shared=k is v)
        else:
            appended = emit_projection(append, (k, v, rows.reshape(width, 1), *weights.key_value,
                                                kh, vh, flat_keys, flat_values, lane_ids, slot_ids),
                                       append_axes, full=full, shared=k is v)
        _, _, _, bank, out_proj = weights.query
        if not full and width==2:
            from resident_projections import slide_finish
            return emit_projection(slide_finish,(q,rows,*weights.query,lane_ids,keys,values),
                   dict(heads,B=width,X=HIDDEN,P=weights.query[0].shape[0],R=REL_DIM,E=REL_EXTENT+1,L=kh.shape[0],S=keys.shape[1]),
                   capacity_mask=keys.shape[1]-1)[0]
        qs, rs, sinks, gates = fused_query if fused_query is not None else query_projection(weights, q, rows, heads, full)
        if not full:
            attended, = emit_projection(attend_resident_sliding, (qs, rs, sinks, rows, bank, lane_ids, keys, values),
                                        dict(heads, B=width, E=REL_EXTENT + 1, R=REL_DIM, L=kh.shape[0], S=keys.shape[1]),
                                        capacity_mask=keys.shape[1] - 1)
        elif short_pages:
            from compact_batch import compact_gqa
            attended,=emit_projection(compact_gqa,(qs,rs,sinks,bank,rows,compact_ids,keys,values),
                      dict(heads,B=width,E=REL_EXTENT+1,R=REL_DIM,P=4,N=keys.shape[0],A=operator.page_size,KVType=operator.kv_type))
        else:
            if share_prefix:
                queries = [(qs[i], rs[i], sinks[i], None, scalar_positions[i], table, origin, keys, values)
                           for i, table in enumerate(tables)]
                fresh_rows = appended if explicit_append else None
                attended_rows = shared_attended(slot, bank, queries, (qs, rs, sinks), fresh_rows)
            else:
                _, _, gqa, _ = operator._compile_pool(weights, operator._slabs[slot])
                attended_rows = [attend_pages(gqa,(qs[i],rs[i],sinks[i],bank,scalar_positions[i],table,origin,keys,values)) for i, table in enumerate(tables)]
            if (not grouped_tail and not partial_tail and width == 2 and not prefill and not split_query_gate
                    and len(attended_rows) == 2 and os.getenv("INK_JOIN_FUSE") == "1"):
                from fullfuse import join_narrow_output
                shape = (1, KV_HEADS, GROUPS, HEAD_DIM)
                projected, = emit_projection(join_narrow_output,
                                             (attended_rows[0].reshape(shape), attended_rows[1].reshape(shape), gates, out_proj),
                                             dict(heads, B=width, O=1, X=HIDDEN))
                return projected
            if grouped_tail or partial_tail:
                attended = attended_rows
            else:
                attended = join([part.reshape(1, -1) for part in attended_rows]).reshape(width, KV_HEADS, GROUPS, HEAD_DIM)
        return finish_projection(attended, q, gates, out_proj, heads)

    def attend_projected(layer, slot, q, k, v, virtual):
        weights = operator.base.weights[layer]
        full = layer in FULL_LAYERS
        _, _, _, bank, out_proj = weights.query
        kv_proj, *taps = weights.key_value
        heads = dict(H=KV_HEADS, G=GROUPS, D=HEAD_DIM)
        qs, rs, sinks, gates = query_projection(weights, q, positions, heads, full)
        ktile=int(os.getenv("INK_PROJECT_K","0"))
        if prefill and ktile and width>ktile:
            if width%ktile:raise ValueError(ktile)
            parts=[emit_projection(project_kv_batch,(k[i:i+ktile],v[i:i+ktile],kv_proj),
                    dict(B=ktile,X=HIDDEN,A=2,H=KV_HEADS,D=HEAD_DIM),shared=k is v)
                    for i in range(0,width,ktile)]
            raw_keys,raw_values=join_projections(parts)
        else:
            raw_keys, raw_values = emit_projection(project_kv_batch, (k, v, kv_proj),
                                                dict(B=width, X=HIDDEN, A=2, H=KV_HEADS, D=HEAD_DIM), shared=k is v)
        if prefill and not full and os.getenv("INK_WINDOW")=="1" and width in (4,8,16,32,64,128,256,512,1024) and operator.base.capacity==1024:
            start=header_size+slot*visit_size
            cache=cache_refs[0][start:start+4]
            tile=min(int(os.getenv("INK_WINDOW_ROWS","256")),width)
            if tile==width:
                attended=accel.window(cap,width,bank,qs,rs,sinks,raw_keys,raw_values,positions,taps,cache)
            else:
                blocks=[]
                for first in range(0,width,tile):
                    inputs=[z[first:first+tile] for z in (qs,rs,sinks,raw_keys,raw_values,positions)]
                    block=accel.window(cap,tile,bank,*inputs,taps,cache)
                    blocks.append(block.reshape(tile,-1))
                attended=join(blocks).reshape(width,KV_HEADS,GROUPS,HEAD_DIM)
            if pad56:
                name='heal57_'+str(width)
                cap.emit_runnable(accel.image(name),[raw_keys,raw_values,cap.real_taps57,cache[0],cache[1]],name)
            return finish_projection(attended, q, gates, out_proj, heads)
        if causal_sliding and not full:
            cache_start = header_size + slot * visit_size
            kh, vh, keys, values = cache_refs[0][cache_start:cache_start + 4]
            capacity = keys.shape[0]
            old_keys, old_values = emit_projection(
                append_tile, (raw_keys, raw_values, positions, taps[0], taps[1], kh, vh, keys, values),
                dict(B=width, H=KV_HEADS, D=HEAD_DIM, P=TAPS, S=capacity), mask=capacity - 1,
            )
            if causal_sliding == "tile":
                attended, = emit_projection(
                    causal_attention, (qs, rs, sinks, positions, bank, keys, values, old_keys, old_values),
                    dict(heads, B=width, R=REL_DIM, E=REL_EXTENT + 1, S=capacity), mask=capacity - 1,
                    wrapped=False,
                )
            else:
                wrapped = causal_sliding == "scalar_wrap"
                if wrapped:
                    prior_keys, prior_values = emit_projection(
                        row_banks, (positions, keys, values, old_keys, old_values),
                        dict(B=width, S=capacity, H=KV_HEADS, D=HEAD_DIM), mask=capacity - 1,
                    )
                rows = []
                for index in range(width):
                    row_keys, row_values = (prior_keys[index], prior_values[index]) if wrapped else (keys, values)
                    out, = emit_projection(
                        sliding_projected_attention,
                        (qs[index], rs[index], sinks[index], cache_refs[index][0], bank, row_keys, row_values),
                        dict(heads, T=1, R=REL_DIM, E=REL_EXTENT + 1, S=capacity), capacity_mask=capacity - 1,
                    )
                    rows.append(out.reshape(1, KV_HEADS * GROUPS * HEAD_DIM))
                attended = join(rows).reshape(width, KV_HEADS, GROUPS, HEAD_DIM)
            return finish_projection(attended, q, gates, out_proj, heads)
        attended, full_queries = [], []
        grouped_full = (prefill and full and operator.enable_full_grouped_prefill and width == 8
                        and state.position + width <= operator.page_size)
        pref_stride=int(accel.prefill_batch.split('_')[1]) if prefill and accel.prefill_batch else 0
        if pref_stride and os.getenv("INK_RESIZE_PREFILL")=="1":pref_stride=min(pref_stride,width)
        if prefill and full and edge_plan==('wide512',):
            if pref_stride!=256 or width not in (512,1024):raise ValueError('512 query grouping')
            pref_stride=512
        wide = (prefill and full and fast and pref_stride>=4 and not hf_pages and not prefill_recent
                and width % pref_stride==0
                and cache_refs[0][header_size + slot * visit_size + 2].shape[0]==2177)
        causal_prefill = (prefill and full and (operator.enable_causal_prefill_gqa or grouped_full or wide) and width % 4 == 0
                         and operator.chunk_size == 4096 and operator.kv_type == tcl.f8_e4)
        pushed=(prefill and full and dynamic_append and causal_prefill and not share_prefix
                and operator.page_size==256 and width in (4,8,16,32,64,128,256,512,1024) and os.getenv("INK_PUSH")=="1"
                and cache_refs[0][header_size+slot*visit_size+2].shape[0]==2177)
        if pushed:
            start=header_size+slot*visit_size
            kh,vh,keys,values=cache_refs[0][start:start+4]
            flat_keys,flat_values=(z.reshape(-1,KV_HEADS,HEAD_DIM) for z in (keys,values))
            tile=min(256,width)
            tag=f'push_{tile}_00_std'
            for first in range(0,width,tile):
                rows=slice(first,first+tile)
                vectors=[z[rows] for z in (k,v,raw_keys,raw_values,positions)] if tile<width else [k,v,raw_keys,raw_values,positions]
                cap.emit_runnable(accel.image(tag),(*vectors,*taps,kh,vh,flat_keys,flat_values,
                                       cache_refs[first][3][1:],cache_refs[first+tile-1][3][1:]),tag)
        if pad56:
            if not (pushed and full):raise RuntimeError("unexpected padded attention path")
            name='heal57_'+str(width)
            cap.emit_runnable(accel.image(name),[raw_keys,raw_values,cap.real_taps57,kh,vh],name)
        for row, cache in enumerate(cache_refs if not pushed else ()):
            pos, table, origins = cache[:3]
            start = header_size + slot * visit_size
            kh, vh, keys, values = cache[start:start + 4]
            append_axes = dict(X=HIDDEN, P=TAPS, H=KV_HEADS, D=HEAD_DIM, T=1,
                               KVType=operator.kv_type if full else tcl.bf16)
            append_inputs = (k[row], v[row], raw_keys[row], raw_values[row], pos, *taps, kh, vh)
            if not full and dynamic_append and operator.enable_fused_sliding:
                passed, = emit_projection(sliding_append_attention,
                                           (*append_inputs, keys, values, cache[3][:1], qs[row], rs[row], sinks[row], bank),
                                           dict(heads, X=HIDDEN, P=TAPS, T=1, E=REL_EXTENT + 1, R=REL_DIM, S=keys.shape[0]),
                                           capacity_mask=keys.shape[0] - 1)
                attended.append(passed)
                continue
            if dynamic_append:
                index = cache[3][1:] if full else cache[3][:1]
                flat_keys, flat_values = (tensor.reshape(-1, KV_HEADS, HEAD_DIM) for tensor in (keys, values))
                emit_projection(append_projected_cache, (*append_inputs, flat_keys, flat_values, index),
                                dict(append_axes, S=flat_keys.shape[0]), full=full)
            else:
                emit_projection(append_projected_kv, (*append_inputs, *cache[start + 4:start + 6]),
                                append_axes, full=full)
            if full and share_prefix:
                full_queries.append((qs[row], rs[row], sinks[row], None, pos, table, origins, keys, values))
            elif causal_prefill or (prefill and full and (hf_pages or prefill_recent)):
                continue
            elif full:
                _, _, gqa, _ = operator._compile_pool(weights, operator._slabs[slot])
                passed=attend_pages(gqa,(qs[row],rs[row],sinks[row],bank,pos,table,origins,keys,values))
                attended.append(passed)
            else:
                passed, = emit_projection(sliding_projected_attention,
                                           (qs[row], rs[row], sinks[row], pos, bank, keys, values),
                                           dict(heads, T=1, E=REL_EXTENT + 1, R=REL_DIM, S=keys.shape[0]),
                                           capacity_mask=keys.shape[0] - 1)
                attended.append(passed)
        if prefill and full and prefill_recent:
            from aged_page_decode import old_pages, recent_pages
            table = cache_refs[-1][1]
            axes = dict(heads, T=1, C=table.shape[0], P=table.shape[1], N=keys.shape[0],
                        A=operator.page_size, KVType=operator.kv_type)
            tail_axes = dict(axes, C=prefill_recent, R=REL_DIM, E=REL_EXTENT+1)
            programs = operator.batch_projection_programs
            rows = []
            for row in range(width):
                position = cache_refs[row][0]
                maximum, total, numerator = emit_page_program(
                    cap, emit_projection, programs, old_pages, (qs[row], sinks[row], position, table, keys, values),
                    axes, 0, chunk_size=operator.chunk_size, split_heads=True,
                )
                output, = emit_page_program(
                    cap, emit_projection, programs, recent_pages,
                    (qs[row], rs[row], bank, position, recent_table, recent_origins, keys, values,
                     maximum, total, numerator), tail_axes, prefill_recent, recent=prefill_recent, split_heads=True,
                )
                rows.append(output.reshape(1, -1))
            result = join(rows).reshape(width, KV_HEADS, GROUPS, HEAD_DIM)
            return finish_projection(result, q, gates, out_proj, heads)
        if prefill and full and hf_pages:
            table=cache_refs[-1][1]
            selected=table[0][:hf_pages]
            out,=emit_projection(hf_tile,(qs,rs,sinks,bank,positions,selected,keys,values),
                                 dict(heads,B=width,R=REL_DIM,E=REL_EXTENT+1,P=hf_pages,
                                      N=keys.shape[0],A=operator.page_size,KVType=operator.kv_type),single=width==1)
            return finish_projection(out,q,gates,out_proj,heads)
        if causal_prefill:
            if grouped_full:
                pos, table, origins = cache_refs[-1][:3]
                axes = dict(heads, B=width, R=REL_DIM, E=REL_EXTENT + 1, T=1, C=1, P=1,
                            A=operator.page_size, N=keys.shape[0], KVType=operator.kv_type)
                group, = emit_projection(
                    causal_prefill_gqa, (qs, rs, sinks, bank, positions, pos, table[0][:1].reshape(1, 1),
                                         origins[:1], keys, values), axes, chunk_size=operator.page_size,
                )
                return finish_projection(group, q, gates, out_proj, heads)

            axes = dict(heads, B=4, R=REL_DIM, E=REL_EXTENT + 1, T=1, C=operator.chunks,
                        P=operator.pages_per_chunk, A=operator.page_size, N=keys.shape[0], KVType=operator.kv_type)
            groups = []
            stride4=pref_stride if wide else 4
            for first in range(0, width, stride4):
                take = slice(first, first + stride4)
                pos, table, origins = cache_refs[first+stride4-1][:3]
                inputs4=(qs[take], rs[take], sinks[take], bank, positions[take], pos, table, origins, keys, values)
                if wide:
                    group, = accel.prefill_rows(cap,*inputs4,edge=edge_plan[first//stride4] if edge_plan and stride4==256 else 4096)
                else:
                    group, = emit_projection(causal_prefill_gqa,inputs4,axes,chunk_size=operator.chunk_size)
                groups.append(group.reshape(stride4, KV_HEADS * GROUPS * HEAD_DIM))
            joined = join(groups).reshape(width, KV_HEADS, GROUPS, HEAD_DIM)
            return finish_projection(joined, q, gates, out_proj, heads)
        if full_queries:
            attended = shared_attended(slot, bank, full_queries, (qs, rs, sinks))
        joined = join([part.reshape(1, -1) for part in attended]).reshape(width, KV_HEADS, GROUPS, HEAD_DIM)
        return finish_projection(joined, q, gates, out_proj, heads)

    def attend(layer, slot, q, k, v, virtual):
        weights = operator.base.weights[layer]
        outputs = []
        full_queries = []
        shared = k is v
        for row, cache in enumerate(cache_refs):
            pos, table, origins = cache[:3]
            start = 3 + slot * 6
            kh, vh, keys, values, key, value = cache[start:start + 6]
            qr, kr, vr = q[row], k[row], v[row]
            if layer in FULL_LAYERS:
                kv, query, gqa, finish = operator._compile_pool(weights, operator._slabs[slot])
                packed, q_gain, r_gain, bank, out = weights.query
                front=os.getenv('INK_PROJ','')
                if front and width==1 and not prefill and operator.dtype==torch.float8_e4m3fn:
                    query_parts=cap.emit_runnable(accel.image(front),(qr,kr,vr,pos,*weights.key_value,kh,vh,packed,q_gain,r_gain,key,value),front)
                else:
                    cap.emit(kv, (kr, vr, pos, *weights.key_value, kh, vh, key, value), label="paged_kv_append")
                    query_parts = cap.emit(query, (qr, pos, packed, q_gain, r_gain), label="paged_query")
                q_part, relative, sink, gate = query_parts
                if share_prefix:
                    full_queries.append((q_part, relative, sink, gate, pos, table, origins, keys, values))
                    continue
                if os.getenv("REGION")=="joint" and width==1 and not prefill and 0<short_pages<=8 and operator.pages_per_chunk==16 and not recent_tiles and not hf_pages:
                    from paged_attention import full_finish
                    pages=8
                    active=table[0][:pages].reshape(1,pages)
                    value_out,=emit_projection(full_finish,(q_part,relative,sink,bank,pos,active,origins[:1],keys,values,gate,out),
                        dict(H=KV_HEADS,G=GROUPS,D=HEAD_DIM,R=REL_DIM,E=REL_EXTENT+1,T=1,C=1,
                             P=pages,N=keys.shape[0],A=operator.page_size,X=HIDDEN,KVType=operator.kv_type),
                        chunk=pages*operator.page_size,chunks=1)
                    outputs.append(value_out.reshape(1,2304))
                    continue
                if not fast and os.getenv("REGION")=="joint" and width==1 and not prefill and not recent_tiles and not hf_pages and not short_pages and operator.chunk_size==4096:
                    from paged_attention import full_finish
                    value_out,=emit_projection(full_finish,(q_part,relative,sink,bank,pos,table,origins,keys,values,gate,out),
                        dict(H=KV_HEADS,G=GROUPS,D=HEAD_DIM,R=REL_DIM,E=REL_EXTENT+1,T=1,C=operator.chunks,
                             P=operator.pages_per_chunk,N=keys.shape[0],A=operator.page_size,X=HIDDEN,KVType=operator.kv_type),
                        chunk=operator.chunk_size,chunks=operator.chunks)
                    outputs.append(value_out.reshape(1,2304))
                    continue
                if recent_tiles:
                    from aged_page_decode import old_pages, recent_pages
                    axes = dict(H=KV_HEADS, G=GROUPS, D=HEAD_DIM, C=table.shape[0], P=table.shape[1],
                                N=keys.shape[0], A=operator.page_size, T=1, KVType=operator.kv_type)
                    m,z,num = emit_page_program(cap,emit_projection,operator.batch_projection_programs,old_pages,
                                              (q_part,sink,pos,table,keys,values),axes,0,
                                              chunk_size=operator.chunk_size,split_heads=True)
                    axes.update(C=recent_tiles,R=REL_DIM,E=REL_EXTENT+1)
                    passed, = emit_page_program(cap,emit_projection,operator.batch_projection_programs,recent_pages,
                                              (q_part,relative,bank,pos,refs[-2],refs[-1],keys,values,m,z,num),
                                              axes,recent_tiles,recent=recent_tiles,split_heads=True)
                elif hf_pages:
                    selected=table[0][:hf_pages]
                    passed_rows,=emit_projection(hf_tile,(
                        q_part.reshape(1,KV_HEADS,GROUPS,HEAD_DIM),relative.reshape(1,KV_HEADS,GROUPS,REL_DIM),
                        sink.reshape(1,KV_HEADS,GROUPS),bank,pos,selected,keys,values),
                        dict(B=1,H=KV_HEADS,G=GROUPS,D=HEAD_DIM,R=REL_DIM,E=REL_EXTENT+1,
                             P=hf_pages,N=keys.shape[0],A=operator.page_size,KVType=operator.kv_type),single=True)
                    passed=passed_rows[0]
                elif short_pages:
                    active_table = table[0][:short_pages].reshape(1,short_pages)
                    args = (q_part,relative,sink,bank,pos,active_table,origins[:1],keys,values)
                    passed, = emit_projection(paged_gqa,args,
                        dict(H=KV_HEADS,G=GROUPS,D=HEAD_DIM,R=REL_DIM,E=REL_EXTENT+1,T=1,C=1,
                             P=short_pages,N=keys.shape[0],A=operator.page_size,KVType=operator.kv_type),
                        chunk_size=short_pages*operator.page_size,chunk_count=1,split_heads=False)
                else:
                    passed=attend_pages(gqa,(q_part,relative,sink,bank,pos,table,origins,keys,values))
                value_out, = cap.emit(finish, (passed, gate, out), label="paged_attention_output")
            else:
                if accel.swa and width==1 and not prefill and (not shared or q is k):
                    one=accel.slide(cap,shared,weights,qr,kr,vr,pos,kh,vh,keys,values)
                    outputs.append(one.reshape(1,2304))
                    continue
                if os.getenv("REGION")=="sliding" and width==1 and not prefill:
                    length=keys.shape[0]
                    from device_attention import sliding_one
                    axes=specialization(weights,1,length)
                    del axes["B"]
                    args=(qr,kr,vr,pos,*weights.key_value,kh,vh,*weights.query,keys,values)
                    fused,=emit_projection(sliding_one,args,axes,capacity_mask=length-1,shared=shared)
                    outputs.append(fused.reshape(1,2304))
                    continue
                kv, gqa = operator.base._programs(layer, shared)
                cap.emit(kv, (kr, vr, pos, *weights.key_value, kh, vh, key, value), label="kv_append")
                if width==1 and not prefill and state.position<256:
                    from device_attention import _attend
                    axes=dict(X=HIDDEN,T=1,P=weights.query[0].shape[0],H=KV_HEADS,G=GROUPS,D=HEAD_DIM,R=REL_DIM,E=REL_EXTENT+1,S=256)
                    value_out,=emit_projection(_attend,(qr,pos,*weights.query,keys[:256],values[:256]),axes,
                                             capacity_mask=keys.shape[0]-1,sliding=True)
                else:
                    value_out, = cap.emit(gqa, (qr, pos, *weights.query, keys, values), label="gqa")
            outputs.append(value_out.reshape(1, 2304))
        if full_queries:
            for passed, query in zip(shared_attended(slot, bank, full_queries), full_queries, strict=True):
                gate = query[3]
                value_out, = cap.emit(finish, (passed, gate, out), label="paged_attention_output")
                outputs.append(value_out.reshape(1, 2304))
        return join(outputs)

    if width==1 and not resident and not prefill:
        cap.single_refs=cache_refs[0]
        cap.enable_spans=bool(engine.boost.gstyle!="base" and not short_pages and not recent_tiles and not share_prefix and not hf_pages)
    if resident and not prefill and os.getenv('INK_TEAM'):
        from team import prepare
        prepare(engine.boost,cap,width,rows,lane_ids,sliding_slots,visit_buffers)
    run_attention = attend_resident if resident else attend_projected if batch_projection else attend
    return _capture_traversal(engine, state, cap, prepared, conv, completed, width, emit, run_attention, prefill=prefill, inline_ids=inline_ids)


def _decode_weights(owner, width):
    """Bind calibrated expert scales at graph capture. Preserve the prefill weights."""
    import json
    from pathlib import Path

    if not hasattr(owner, "_decode_banks"):
        owner._decode_banks = {}
        owner._decode_coefficients = json.loads(Path(__file__).with_name("decode_gains.json").read_bytes())
    if str(width) not in owner._decode_coefficients:
        return owner
    if width not in owner._decode_banks:
        factors = torch.tensor(owner._decode_coefficients[str(width)], dtype=torch.float32)
        if factors.shape != (18, 2, 128) or not torch.isfinite(factors).all():
            raise ValueError("Invalid expert calibration")
        bank = owner.prepared.copy()
        for layer in range(18):
            if owner.variants[layer] != "store" or owner.imode:
                raise ValueError("Expert calibration requires FP8 storage")
            args = list(bank[layer])
            for side, slot in enumerate((3, 5)):
                scale = args[slot]
                correction = factors[layer, side].to(scale.dtype).reshape(scale.shape)
                args[slot] = (scale.cpu() * correction).to(scale.device)
            bank[layer] = args
        owner._decode_banks[width] = bank
    result = copy.copy(owner)
    result.prepared = owner._decode_banks[width]
    return result


def _capture_traversal(engine, state, cap, prepared, conv, completed, width, emit, attend, *, prefill=False, inline_ids=False):
    shadow = copy.copy(engine)
    boost = engine.boost if prefill else _decode_weights(engine.boost, width)
    shadow.boost = boost
    shadow.ops = copy.copy(engine.ops)
    shadow.ops.prefill = prefill
    single_decode = width == 1 and not prefill
    shadow._join_ordinary = single_decode and os.environ.get("INKLING_POST_NEXT") == "joinord"
    shadow._region=os.getenv("REGION","") if single_decode else ""
    shadow._next_attention = None
    return_expert_slots = single_decode and os.environ.get("INKLING_FOLD_POST") == "1"
    if width != engine.valid.shape[0]:
        shadow.valid = torch.ones(width, dtype=torch.float32).to(engine.device)
        shadow.drop_residual = torch.zeros(width, dtype=torch.float32).to(engine.device)
    virtual_state = replace(state, conv=conv, completed=list(completed))

    def decoder(kernel, axes, *args):
        if hasattr(cap,"selected56") and kernel.__name__=="prepare_prefill_conv_history":
            name="valid56_"+str(width)
            return tuple(cap.emit_runnable(boost.image(name),[*args,cap.selected56],name))
        if shadow._region=="sum" and kernel.__name__=="folded_post":
            from decoder_state import reduce_post
            kernel=reduce_post
        compiled = engine.ops._prepare(kernel, axes, args)
        return tuple(cap.emit(compiled, args, label=kernel.__name__))

    def expert(layer, activation):
        if ((not prefill or (width==4 and os.getenv("INK_PREFILL_EXPERT")=="1")) and layer<20 and layer not in boost.exact and boost.modes!="base" and width in (1,2,4)
                and not (width==4 and layer in boost.native_four)
                and (width==1 or boost.variants[layer]!="dense")):
            result=boost.expert(cap,layer,activation,width)
            if prefill and result.ndim==3:
                from decoder_state import ordered_expert_sum
                return decoder(ordered_expert_sum,dict(T=width,K=8,D=2304),result)[0]
            return result
        weights = engine.experts[layer]
        if prefill and (layer<20 or os.getenv("INK_MX_GROUP")) and width in (32,64,128,256,512,1024) and os.getenv("INK_GATHER"):
            shape={32:"32_8_4",64:"64_8_8",128:"128_8_16",256:"256_16_32"}.get(width)
            if width>256 and layer>=20 and os.getenv("INK_MX_SPLIT")=="1":
                parts=[]
                for at in range(0,width,256):
                    sub=activation[at:at+256]
                    route="exact_256_16_32_0_slim"
                    order=cap.emit_runnable(boost.image(route),(sub,*weights[:2]),route)
                    name="mxgroup_256_8_32_slim"
                    parts.append(cap.emit_runnable(boost.image(name),(sub,*order,*weights[2:]),name)[0])
                return experts.join_rows(parts, bind_expert, engine.expert_modules, engine.device)
            if width>256:
                cells=int(os.getenv("INK_ROW_CELLS","32"))
                if cells not in (32,64):raise ValueError(cells)
                shape=f"{width}_{16 if cells==32 else 8}_{cells}"
            if width==256 and layer<20 and os.getenv("INK_GROUP16")=="1":shape="256_8_16"
            tile48=(width==1024 and layer<20 and os.getenv("INK_PREFILL_TILE")=="48"
                    and os.getenv("INK_GATHER")=="fixboth" and boost.variants.get(layer)=="store"
                    and width>=int(os.getenv("INK_GATHER_MIN","0")) and layer<int(os.getenv("INK_EXACT_FROM","20")))
            if tile48:shape="1024_16_48"
            suffix="_"+shape+"_0_slim"
            route=("tileexact" if tile48 else "exact")+suffix
            schedule=cap.emit_runnable(boost.image(route),(activation,*weights[:2]),route)
            if layer>=20:
                lanes=int(os.environ["INK_MX_GROUP"])
                if width==1024 and os.getenv("INK_MX_1024"):
                    lanes=int(os.environ["INK_MX_1024"])
                    if lanes not in (4,8,16,24,32,48,64):raise ValueError(lanes)
                if width==32:lanes=8
                if width in (64,128):lanes=max(lanes,4)
                name=f"mxgroup_{width}_{lanes}_{width//8 if width<=256 else cells}_slim"
                if width==1024 and os.getenv("INK_MX_SCHEDULE"):
                    policy=os.environ["INK_MX_SCHEDULE"]
                    if policy.startswith("carry"):
                        name=name.replace("mxgroup_","mxcarry_")
                        policy=policy[5:]
                    if policy not in ("slim","std","overlap"):raise ValueError(policy)
                    name=name.rsplit("_",1)[0]+"_"+policy
                return cap.emit_runnable(boost.image(name),(activation,*schedule,*weights[2:]),name)[0]
            kind=os.getenv("INK_GATHER")
            if kind not in ("packed","process","earlyup","staged","fixup","fixdn","fixboth","keepact"):raise ValueError(kind)
            if os.getenv("INK_GATHER_MIN") and width<int(os.environ["INK_GATHER_MIN"]):kind="packed"
            if os.getenv("INK_EXACT_FROM") and layer>=int(os.environ["INK_EXACT_FROM"]):kind="packed"
            if boost.variants.get(layer)!="store":kind="packed"
            if kind in ("earlyup","staged") and shape not in ("64_8_8","256_8_16"):kind="process"
            name=kind+suffix
            if kind=="fixboth" and shape=="1024_16_32":
                tune=os.getenv("INK_PREFILL_SCHEDULE","slim")
                if tune in ("coefftopbase","hoistzip","hoistlast","hoistbase","hoistfirst"):
                    name=tune+"_1024_16_32_0_overlap"
                else:
                    if tune not in ("slim","overlap","std","early","tunequeue","fast"):raise ValueError(tune)
                    name=name.rsplit("_",1)[0]+"_"+tune
            params=weights[2:] if kind=="packed" else boost.prepared[layer][2:]
            return cap.emit_runnable(boost.image(name),(activation,*schedule,*params),name)[0]
        if prefill and width>=8 and layer>=20 and os.getenv("INK_MX_PREFILL")=="1":
            name="mxfast_4_std"
            rows=[cap.emit_runnable(boost.image(name),(activation[t:t+4],*weights),name)[0] for t in range(0,width,4)]
            return experts.join_rows(rows,bind_expert,engine.expert_modules,engine.device)
        if prefill and layer<20 and width>int(os.getenv("INK_NV_TILE","16")):
            tile=int(os.getenv("INK_NV_TILE","16"))
            if tile not in (4,8,16) or width%tile:raise ValueError(tile)
            program=engine._batch_expert_program(tile,decode=False)
            rows=[program.capture(cap,activation[t:t+tile],weights) for t in range(0,width,tile)]
            return experts.join_rows(rows,bind_expert,engine.expert_modules,engine.device)
        if (layer>=20 and width in (1,2,4) and os.getenv("INK_MX")=="fast"
                and (not prefill or os.getenv("INK_MX_PREFILL")=="1")):
            name=f"mxfast_{width}_std"
            return cap.emit_runnable(boost.image(name),(activation,*weights),name)[0]
        if layer < 20:
            if width > 1:
                if width==2 and not prefill and os.getenv("INKLING_MOE_ACT")=="bf16":
                    return engine.single_token_experts._emit_projection(cap,"flat.runnable",(activation,*weights),"two_token_moe")
                program = engine._batch_expert_program(width,decode=not prefill)
                return program.capture(cap,activation,weights)
            if engine.single_token_experts is not None:
                if layer in engine.raw_down:
                    weights = (*weights[:6],*engine.raw_down[layer],*weights[8:])
                return engine.single_token_experts.capture(cap, activation, weights, return_slots=return_expert_slots)
        return experts.forward_experts(engine.expert_modules, activation, weights,
                                       nvfp4=layer < 20, device=engine.device, submit=bind_expert)

    def bind_expert(cache, label, kernel, axes, args, device):
        if kernel is experts.mx_decode:
            from pathlib import Path
            import hashlib
            from furiosa.torch._C import ir
            from furiosa.torch._module.runnable import Runnable
            if axes != dict(T=1,D=2304,E=128,K=8,F=1152,F2=2304,Do=72,Fo=36,B=32,C=3,U=1024):
                raise ValueError(axes)
            if not hasattr(engine, "release_mx_1"):
                payload=(Path(__file__).resolve().parents[2]/"native-build"/"sdk6-contracts"/"79b579cd781b460fc85e3a64a9a9cbcf0a028729001ae7717bacfdbaade9f21d.runnable").read_bytes()
                if hashlib.sha256(payload).hexdigest()!="02bf65a50f772f91b18382bee80e2a2803fff9274a75bb44b1d443b7abd93a0d":
                    raise ValueError("MXFP8 image hash mismatch")
                img=ir.Runnable.deserialize(payload)
                assert img.expected_num_fusion==8
                assert len(img.output_dram_shapes)==1 and tuple(img.output_dram_shapes[0].host_sizes)==(1,2304)
                assert img.output_dram_shapes[0].dtype==torch.bfloat16
                engine.release_mx_1=Runnable(img).to(device)
            return cap.emit_runnable(engine.release_mx_1,args,'mxfp8_release')
        return cap.run(label, kernel, axes, args)

    shadow.ops._execute = decoder
    shadow._attend = attend
    shadow._expert_forward = expert
    shadow.head = lambda hidden: hidden
    if hasattr(cap,'team'):
        from team import install
        install(boost,shadow,cap)
    if single_decode and hasattr(cap,'single_refs') and boost.group:
        from grouped import group_decode
        group_decode(boost,shadow,cap,virtual_state)
    if single_decode and hasattr(cap,'single_refs') and boost.rapid:
        from grouped import join_layer
        join_layer(boost,shadow,cap)
    if (width in (1,2,4) and not prefill and str(width) in os.getenv('INK_CROSS_LANES','').split(',')) or (prefill and width in (4,8) and os.getenv("INK_CROSS_PREFILL")=="1"):
        from team import cross_group
        cross_group(boost,shadow,cap,width)



    context = profile._CURRENT.set(None)
    try:
        hidden = shadow._traverse(virtual_state, prepared, emit, None, None)
    finally:
        profile._CURRENT.reset(context)

    outputs = [*virtual_state.completed]
    if emit:
        outputs.append(hidden)
        if inline_ids and getattr(cap,"sample",None):
            from device_sampling import inline_sampling_programs
            (rows,use_top_k,use_top_p),(seeds,counters,temperature,top_k,top_p)=cap.sample
            projection,choose=inline_sampling_programs(engine.head,width,rows,use_top_k,use_top_p)
            logits,=cap.emit(projection,(hidden,engine.head.weight),label="lm_head_project")
            picked=cap.emit(choose,(logits,seeds,counters,temperature,top_k,top_p),label="sample_select")[0]
            outputs.append(picked)
        elif inline_ids:
            if boost.rank and width in boost.headwidths and not prefill:
                picked=boost.pick(cap,hidden,engine.head.weight)
            elif engine.head.screened is not None and width == 1:
                picked = engine.head.screened.emit(cap,hidden)
            else:
                if shadow._region=="head":
                    from device_head import shard_select
                    h=engine.head
                    picked,=cap.run("shard_select",shard_select,dict(T=1,D=2304,C=2,V=h.padded//2,Total=h.padded,Real=h.rows),(hidden,h.weight))
                else:
                    engine.head.prepare(width)
                    picked, = cap.emit(engine.head.modules[width], (hidden,engine.head.weight),label="lm_head_greedy")
            outputs.append(picked)
    return cap.finish(outputs), tuple(cap.labels)
