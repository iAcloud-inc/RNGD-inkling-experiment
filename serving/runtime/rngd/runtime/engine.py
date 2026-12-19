from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import copy
import os
import time
import torch
import inkling_profile as profile
import furiosa.torch as ft
from safetensors import safe_open
from batched_experts import BandedExperts, BatchedExperts, SingleTokenExperts
from decoder_state import DecoderStateKernels
from inkling_kernels.inkling_input_tables import load_input_tables
from device_attention import DeviceAttention
from paged_serving import FP8, PagedDeviceAttention
from device_head import GreedyHead
from inkling_kernels.inkling_input import VOCAB_SIZE
from inkling_experts import forward_experts
from inkling_sequence import build_nvfp4
from inkling_step_sequence import DecodeBatchAllocationError, decode_step, paged_decode_step, paged_prefill_step
from inkling_schedule import DENSE_LIMIT
from packed_adapter import weights
from quantizers import DEFAULT_AOT, verify_artifacts


@dataclass
class RequestState:
    attention: object
    conv: torch.Tensor
    operator: object
    completed: list[torch.Tensor]
    position: int = 0
    usable: bool = True
    decode_batch: PagedDecodeBatch | None = None
    decode_lane: int = -1
    capture_prefix_readout: bool = False


@dataclass
class PagedDecodeBatch:
    conv: torch.Tensor
    completed: list[torch.Tensor]
    last_ids: list[int] | None = None
    last_device_ids: torch.Tensor | None = None
    prefix_geometry: tuple | None = None
    prefix_plan: tuple | None = None
    index_rows: tuple | None = None


class Engine:
    def __init__(self, folder, capacity=64, aot=DEFAULT_AOT, *, kv_dtype=FP8, kv_pool_bytes=None):
        self.folder = Path(folder)
        self.device = torch.device("furiosa:" + os.environ.get("INK_CARD", "0"))
        self.raw_down = {}
        if os.getenv("INK_ONE_BANK")=="1" and not (
            os.getenv("INK_DOWN")=="1" and os.getenv("INKLING_FAST_B1")=="1" and
            os.getenv("INKLING_MIDDLE_PREPARE")=="1" and os.getenv("INKLING_B1_W2_EXACT","1")=="1"
            and int(os.getenv("INKLING_MAX_PHYSICAL_BATCH","8")) in (4,6,8)
        ):
            raise RuntimeError("raw W2 requires fast B1 and a supported batch width")
        if not 1 <= capacity <= 1_048_576:
            raise ValueError('capacity must be between 1 and 1048576')
        self.aot = Path(aot)
        self.native_expert_widths = verify_artifacts(self.aot)
        self.enable_wide_quantizers = os.environ.get("INKLING_WIDE_QUANTIZERS") == "1"
        default_width = 8 if os.environ.get("INKLING_ENABLE_B8") == "1" else self._quantizer_width(32)
        maximum_width = int(os.environ.get("INKLING_MAX_PHYSICAL_BATCH", "8"))
        supported_widths=(2,4,6,8) if os.getenv("INKLING_MOE_ACT")=="bf16" else (2,4,8)
        if maximum_width not in supported_widths:
            raise ValueError(f"physical batch width must be one of {supported_widths}")
        self.expert_batch_widths = tuple(width for width in supported_widths if width <= maximum_width)
        self.enable_banded_experts = os.environ.get("INKLING_B32_BANDED_EXPERTS") == "1"
        self.enable_banded_b64 = self.enable_banded_experts and os.environ.get("INKLING_B64_BANDED_EXPERTS") == "1"
        self.enable_unified_wide_experts = self.enable_banded_experts and os.environ.get("INKLING_UNIFIED_WIDE_EXPERTS") == "1"
        self.enable_banded_reference_epilogue = os.environ.get("INKLING_B32_REFERENCE_EPILOGUE") == "1"
        self.enable_compact_expert_epilogue = os.environ.get("INKLING_B32_COMPACT_EPILOGUE") == "1"
        self.retain_decode_batch = os.environ.get("INKLING_RESIDENT_DECODE_BATCH") == "1"
        self.capacity = capacity
        self.buckets = {}
        self.layers = []
        self.experts = []
        self.ops = DecoderStateKernels(str(self.device))
        self.calls = 0
        self.positions = 0
        self.selects = 0
        self.valid = torch.ones(1,dtype=torch.float32).to(self.device)
        self.drop_residual = torch.zeros(1,dtype=torch.float32).to(self.device)
        start = time.monotonic()

        def log(*parts):
            print('INIT',round(time.monotonic()-start,3),*parts,flush=True)

        self.expert_modules = {}
        self.expert_sequences = {}
        self.dense_step_sequences = {}
        self.paged_step_sequences = {}
        self.paged_prefill_sequences = {}
        self.prefill_blocks = {}
        self.fused_attention_modules = {}
        self.batch_experts = {}
        self.single_token_experts = (SingleTokenExperts(self.device, self.aot, min(self.native_expert_widths))
                                     if os.environ.get("INKLING_FAST_B1") == "1" else None)
        with safe_open(self.folder/'model-00001-of-00001.safetensors',framework='pt',device='cpu') as file:
            def host(name):
                return file.get_tensor('model.llm.'+name)
            def device_tensor(t):
                return t.contiguous().to(self.device)
            def get(name):
                return device_tensor(host(name))
            def query(name):
                return device_tensor(host(name).reshape(-1,2304).float() * (2304**-0.5))
            from photowide57 import FIRST_IMAGE_PAGE, BANK_PAGES, PAGE_ROWS
            residual, inverse = load_input_tables(self.folder, file)
            pages = FIRST_IMAGE_PAGE + BANK_PAGES
            self.input_residual = device_tensor(torch.nn.functional.pad(
                residual, (0, 0, 0, pages * PAGE_ROWS - residual.shape[0])))
            self.input_inverse = device_tensor(torch.nn.functional.pad(
                inverse, (0, 0, 0, pages - inverse.shape[0])))
            del residual, inverse
            self.final_query = query('attn_res.output_query')
            self.final_norm = get('norm.weight')
            ordinary = host('middle_cycle_cross_pass_queries').reshape(12,2,2304)
            separate = host('middle_cycle_cross_pass_kv_queries').reshape(12,2,2304)
            streams = [
                torch.stack((attn[0], kv[0], kv[1], attn[1])).float() * (2304**-0.5)
                for attn, kv in zip(ordinary, separate, strict=True)
            ]
            self.messages = device_tensor(torch.stack(streams))
            self.b1_gate_pair = os.environ.get("INKLING_GATE_PAIR") == "m"
            for i in range(24):
                prefix = f'layers.{i}.'
                def local(name):
                    return get(prefix+name)
                item = dict(
                    aq=query(f'attn_res.attn_queries.{i-1}') if i else None,
                    mq=query(f'attn_res.mlp_queries.{i}'),
                    mlp_norm=local('mlp_norm.weight'),
                    conv=tuple(device_tensor(host(prefix+n+'_sconv.weight').reshape(2304,4).float()) for n in ('attn','mlp')),
                )
                if i%6==5:
                    item['norms'] = tuple(local(p+'_input_norm.weight') for p in ('q','k','v'))
                else:
                    item['norms'] = (local('attn_norm.weight'),)
                item['stack_norms'] = (device_tensor(torch.stack([host(prefix+p+'_input_norm.weight') for p in ('q','k','v')])) if i%6==5 else item['norms'][0])
                if 6 <= i < 18:
                    parts = ('down', 'forget', 'gain')
                    down = local('controllers.mlp.down_weight')
                    up = device_tensor(torch.stack([
                        host(prefix + 'controllers.mlp.forget_weight'),
                        host(prefix + 'controllers.mlp.gain_weight'),
                    ]))
                    item['mlp_controller'] = (down, up[0], up[1])
                    item['mlp_gate_pair'] = (down, up)
                    item['qkv_controllers'] = tuple(
                        device_tensor(torch.stack([host(prefix+f'controllers.{stream}.{part}_weight')
                                                   for stream in ('attn','k','v')]))
                        for part in parts
                    )
                    if os.getenv("REGION")=="joint":
                        item["paired_qkv"]=(item["qkv_controllers"][0],device_tensor(torch.stack([
                            torch.stack([host(prefix+f'controllers.{stream}.{part}_weight') for part in ("forget","gain")])
                            for stream in ("attn","k","v")])))
                    item['qkv_norms'] = (item['stack_norms'] if i%6==5 else
                                         device_tensor(host(prefix+'attn_norm.weight').expand(3, -1)))
                self.layers.append(item)
                self.experts.append(tuple(device_tensor(t) for t in weights(file, i)))
                if i < 20 and os.getenv('INK_DOWN')=='1' and os.getenv('INK_ONE_BANK')!='1':
                    suffix = prefix+"mlp.experts.w2_weight"
                    self.raw_down[i]=(device_tensor(host(suffix).view(128,2304,72,8)),device_tensor(host(suffix+"_scale").view(128,2304,72)))
                if i%6==5: log('resident physical layers',i+1)
            self.head = GreedyHead(host('unembed.weight'),self.device)
            log('head')
        starting = min(32, max(2, 1 << (capacity - 1).bit_length()))
        self.attention = DeviceAttention(self.folder, str(self.device), capacity=starting)
        self.buckets[starting] = self.attention
        self.paged_attention = None
        self.kv_dtype = kv_dtype
        self.kv_pool_bytes = kv_pool_bytes
        ft.current_stream(self.device).synchronize()
        log('ready', capacity)

    def _quantizer_width(self, width):
        limit = width if self.enable_wide_quantizers else min(width, 8)
        return max(item for item in self.native_expert_widths if item <= limit)

    def _batch_expert_program(self, width, *, decode=False):
        if width in (2,4,6) and os.getenv("INKLING_MOE_ACT")=="bf16" and (decode or os.getenv("BF_PREFILL")=="1"):
            key=("bf16",width)
            if key not in self.batch_experts:
                self.batch_experts[key]=BatchedExperts(self.device,width,self.aot,quantizer_width=2 if width==6 else self._quantizer_width(width),small_bf=True)
            return self.batch_experts[key]
        if width not in self.batch_experts:
            artifact_width = self._quantizer_width(width)
            if width in (64, 96, 128):
                reference = self._batch_expert_program(16) if self.enable_banded_reference_epilogue else None
                if reference is not None and not self.enable_wide_quantizers:
                    artifact_width = reference.quantizers.quant_width
                self.batch_experts[width] = BandedExperts(self.device, self.aot, quantizer_width=artifact_width,
                                                          reference=reference,
                                                          compact_reference=self.enable_compact_expert_epilogue,
                                                          batch=width, unified=self.enable_unified_wide_experts)
            else:
                self.batch_experts[width] = BatchedExperts(self.device, width, self.aot,
                                                          quantizer_width=artifact_width)
        return self.batch_experts[width]

    def _dense_attention(self, bucket):
        if bucket not in self.buckets:
            op = copy.copy(self.attention)
            op.capacity = bucket
            op._owner = object()
            op._compiled = {}
            self.buckets[bucket] = op
        return self.buckets[bucket]

    def capacity_bucket(self, required):
        if not 1 <= required <= self.capacity:
            raise ValueError('context exceeds configured capacity')
        return max(self.attention.capacity, 1 << (required - 1).bit_length())

    def operator(self, required):
        bucket = self.capacity_bucket(required)
        if bucket <= DENSE_LIMIT:
            return self._dense_attention(bucket)
        return self.paged_operator()

    def paged_operator(self):
        if self.paged_attention is None:
            chunk = 4096 if self.capacity >= 16_384 else 1024
            self.paged_attention = PagedDeviceAttention(
                self._dense_attention(DENSE_LIMIT), self.capacity, dtype=self.kv_dtype,
                chunk_size=chunk, pool_bytes=self.kv_pool_bytes,
            )
        return self.paged_attention

    def _new_state(self, operator, width, *, prefix=None, defer_resident=False, prefix_namespace=None,
                   allow_exact_prefix=False):
        if prefix is not None:
            hit = operator.load_prefix(prefix, resident=True, defer_resident=defer_resident, namespace=prefix_namespace,
                                       allow_exact=allow_exact_prefix)
            if hit is not None:
                position, attention, conv, completed = hit
                profile.count("prefix_reused_tokens", position)
                profile.count("prefix_reused_pages", len(attention.pages))
                return RequestState(attention, conv, operator, completed, position=position)
        with profile.span("request_state_allocate"):
            empty = torch.zeros(width, 2304, dtype=torch.float32).to(self.device)
            profile.allocate("attnres_initial", (empty,))
            conv = torch.zeros(48, 2, width, 3, 2304, dtype=torch.bfloat16).to(self.device)
            profile.allocate("attention_mlp_conv", (conv,))
            attention = operator.new_resident_state() if isinstance(operator, PagedDeviceAttention) else operator.new_state()
            return RequestState(attention, conv, operator, [empty] * 4)

    def new_state(self, required=None):
        required = min(32, self.capacity) if required is None else required
        return self._new_state(self.operator(required), 1)

    def kv_page_budget(self):
        operator = self.operator(self.capacity)
        return operator.arena.capacity, operator.page_size

    def cached_page_ids(self, prompt):
        result = self.operator(self.capacity).prefixes.match(prompt, touch=False)
        return () if result is None else result[0]

    def _attend(self, i, slot, q, k, v, state):
        return state.operator(i, slot, q.view(2304), k.view(2304), v.view(2304),
                              state.position, state.attention, shared=k is v).view(1, 2304)

    def _expert_forward(self, layer, activation):
        nvfp4 = layer < 20
        selected_bytes = 35_831_808 if nvfp4 else 65_691_648
        profile.count("expert_weight_scale_bytes_upper_bound", selected_bytes * activation.shape[0])
        if nvfp4:
            width = activation.shape[0]
            operands = self.experts[layer]
            if width not in self.expert_sequences:
                with profile.span("nvfp4_sequence_build"):
                    self.expert_sequences[width] = build_nvfp4(self.expert_modules, activation, operands, self.device)
            plan, launches = self.expert_sequences[width]
            profile.count("nvfp4_device_programs", launches)
            profile.count("nvfp4_host_submissions")
            return profile.call("nvfp4_sequence", plan.run, [activation, *operands], device=self.device)[0]
        return forward_experts(self.expert_modules, activation, self.experts[layer],
                               nvfp4=nvfp4, device=self.device)

    def _layer(self, i, slot, hidden, completed, state, messages=None, *, first_input=None):
        turn = 0 if slot < 24 else (slot - 24) // 12 + 1
        with profile.location(layer=i, visit=slot, recursive_pass=turn):
            return self._visit(i, slot, hidden, completed, state, messages, first_input)

    def _visit(self, i, slot, hidden, completed, state, messages, first_input):
        p = self.layers[i]
        o = self.ops
        self.calls += 1
        profile.count("layer_visits_submitted")
        next_input = getattr(self, "_next_attention", None)
        if next_input is not None:
            target, (q, k, v) = next_input
            if target != slot:
                raise RuntimeError(f"prefetched attention visit {target} reached visit {slot}")
            self._next_attention = None
        elif first_input is not None:
            q = k = v = first_input
        else:
            q, k, v = o.fixed_attention_input(
                state.completed, completed, hidden, p['aq'],
                p['stack_norms'] if messages is None else p['qkv_norms'],
                messages, p.get('paired_qkv' if getattr(self,'_region','')=='joint' else 'qkv_controllers'),
            )
        attention = self._attend(i, slot, q, k, v, state)
        boundary = i % 6 == 0
        if boundary and messages is None and getattr(self,"_region","")=="boundary":
            from decoder_state import boundary_post
            convolution=state.conv[slot]
            axes=dict(B=1,D=2304,H=3,K=4,Q=1,N=completed+2)
            done,residual,activation=o._execute(boundary_post,axes,hidden,attention,convolution[0],p['conv'][0],
                self.drop_residual,*state.completed,p['mq'],p['mlp_norm'])
            state.completed[completed]=done
            completed+=1
        else:
            if boundary:
                state.completed[completed] = o.completed_block(hidden)
                completed += 1
            convolution = state.conv[slot]
            residual, activation = o.fixed_attention_output(
                state.completed, completed, hidden, attention, convolution[0],
                p['conv'][0], self.drop_residual if boundary else self.valid, p['mq'],
                p['mlp_norm'], messages, p.get('mlp_gate_pair' if self.b1_gate_pair and hidden.shape[0] == 1 else 'mlp_controller'),
            )
        transformed = self._expert_forward(i, activation)


        if getattr(self, "_join_ordinary", False) and messages is None and i not in (5, 17, 23):
            next_layer = self.layers[i + 1]
            out, qkv = o.post_with_next_input(
                residual, transformed, convolution[1], p['conv'][1], state.completed, completed,
                next_layer['aq'], next_layer['stack_norms'],
            )
            self._next_attention = (slot + 1, qkv)
        else:
            out = o.fixed_mlp_output(residual, transformed, convolution[1], p['conv'][1])
        profile.count("layer_visits_enqueued")
        return out, completed

    def prepare_inputs(self, tokens):
        useful = tokens.shape[0]
        if useful < 1 or tokens.ndim != 1 or tokens.dtype != torch.int32:
            raise ValueError('expected a nonempty vector of int32 token IDs')
        width = useful
        if tokens.device.type == 'cpu':
            width = 1 << (useful - 1).bit_length()
            if width != useful:
                padded = torch.zeros(width, dtype=torch.int32)
                padded[:useful].copy_(tokens)
                tokens = padded
            with profile.span("token_ids_upload"):
                tokens = tokens.to(self.device)
            profile.count("uploaded_token_rows", width)
        elif tokens.device != self.device:
            raise ValueError('token IDs must be on the request device or CPU')
        profile.count("input_valid_rows", useful)
        profile.count("input_padding_rows", width - useful)
        with profile.location(lookup_width=width):
            residual, query = self.ops.first_inputs(
                tokens, self.input_residual, self.input_inverse, self.layers[0]['norms'][0],
            )
        return residual[:useful], query[:useful]

    def step(self, token_id, state, *, emit, prepared=None, sampler=None, lanes=None, phase="decode"):
        with profile.location(phase=phase, position=state.position):
            profile.progress(state.position)
            if not state.usable:
                raise RuntimeError("request state is invalid after a failed layer visit")
            state.usable = False
            result = self._step(token_id, state, emit, prepared, sampler, lanes)
            state.usable = True
            return result

    def _step(self, token_id, state, emit, prepared, sampler, lanes):
        if state.position >= self.capacity:
            raise ValueError('context capacity exhausted')
        self._detach_decode_lane(state)
        inline_ids = (prepared is None and isinstance(token_id,torch.Tensor) and token_id.device == self.device
                      and token_id.shape == (1,) and token_id.dtype == torch.int32
                      and (sampler is None or getattr(sampler, "inline", False)) and emit
                      and isinstance(state.operator, PagedDeviceAttention) and getattr(self,"inline_decode_io",True))
        if inline_ids:
            prepared=(token_id,)
        if prepared is None:
            if isinstance(token_id, int):
                token_id = torch.tensor([token_id], dtype=torch.int32)
            prepared = self.prepare_inputs(token_id)
        if isinstance(state.operator, PagedDeviceAttention):
            completed, picked = paged_decode_step(self, (state,), prepared, state.conv, state.completed,
                                                 emit, sampler, lanes, inline_ids=inline_ids)
            state.completed[:] = completed
            return picked
        return decode_step(self, state, prepared, emit, sampler, lanes)

    @staticmethod
    def _detach_decode_lane(state):
        if state.decode_batch is not None:
            state.conv = state.conv.contiguous()
            state.decode_batch = None
            state.decode_lane = -1

    def step_paged_greedy_batch(self, token_ids, states, *, select_tokens=True, defer=False, sampler=None):
        if len(states) not in self.expert_batch_widths or len(token_ids) != len(states):
            raise ValueError("paged greedy batch width requires an installed exact quantizer set")
        if any(not state.usable or state.position >= self.capacity for state in states):
            raise ValueError("paged batch contains an unusable or exhausted state")
        with profile.location(phase="decode", position=max(state.position for state in states)):
            batch = states[0].decode_batch if self.retain_decode_batch else None
            if (batch is None or batch.conv.shape[2] != len(states)
                    or any(state.decode_batch is not batch or state.decode_lane != lane
                           for lane, state in enumerate(states))):
                try:
                    conv = torch.cat([state.conv for state in states], dim=2)
                    blocks = [torch.cat(rows, dim=0) for rows in zip(*(state.completed for state in states), strict=True)]
                except torch.OutOfMemoryError as error:
                    raise DecodeBatchAllocationError(f"cannot allocate a decode workspace for {len(states)} requests") from error
                batch = PagedDecodeBatch(conv, blocks)
            else:
                profile.count("resident_decode_batch_steps")
            ids = batch.last_device_ids if batch.last_ids == token_ids else torch.tensor(token_ids, dtype=torch.int32)
            inline = select_tokens and (sampler is None or getattr(sampler, "inline", False))
            prepared=(ids.to(self.device),) if inline else self.prepare_inputs(ids)
            width = len(states)
            had_head = width in self.head.modules
            try:
                if inline and sampler is None:
                    self.head.prepare(width)
            except torch.OutOfMemoryError as error:
                raise DecodeBatchAllocationError(f"cannot load the output head for {width} requests") from error
            for state in states:
                state.usable = False
            try:
                with profile.sdk_decode_trace(self.device, len(states)):
                    completed, picked = paged_decode_step(self, states, prepared, batch.conv, batch.completed,
                                                          True, sampler, tuple(range(width)) if sampler is not None else None,
                                                          batch=batch, select_tokens=select_tokens, inline_ids=inline)
            except DecodeBatchAllocationError:
                if not had_head:
                    self.head.modules.pop(width, None)
                for state in states:
                    state.usable = True
                raise
            if sampler is not None:
                tokens = sampler.consume(picked, defer=defer)
            else:
                tokens = [None]*width if defer else picked.cpu().tolist() if picked is not None else None
            batch.completed = completed
            batch.last_ids = tokens
            batch.last_device_ids = picked
            for lane, state in enumerate(states):
                if self.retain_decode_batch:
                    if state.decode_batch is not batch:
                        state.conv = batch.conv[:, :, lane:lane + 1]
                        state.decode_batch = batch
                        state.decode_lane = lane
                else:
                    state.conv.copy_(batch.conv[:, :, lane:lane + 1])
                state.completed[:] = [block[lane:lane + 1] for block in completed]
                state.usable = True
        return tokens

    def step_paged_prefill(self, state, prepared, *, emit, sampler=None, lanes=None, active=None):
        with profile.location(phase="prefill", position=state.position):
            if not state.usable:
                raise ValueError("paged prefill requires a usable request state")
            self._detach_decode_lane(state)
            state.usable = False
            value = paged_prefill_step(self, state, prepared, emit, sampler, lanes, active)
            state.usable = True
            return value

    def _traverse(self, state, prepared, emit, sampler, lanes):
        hidden, first_input = prepared
        hidden, completed = self._layer(0, 0, hidden, 0, state, first_input=first_input)
        for i in range(1, 6):
            hidden, completed = self._layer(i, i, hidden, completed, state)
        base_hidden, base_completed = hidden, completed
        group = int(os.getenv("INKLING_CROSS_GROUP","1")) if hidden.shape[0]==1 else 1
        for turn in range(3):
            if turn:
                with profile.location(recursive_pass=turn):
                    previous_block = state.completed[2]
                    previous_hidden = hidden if getattr(self,"_region","")=="cross" else self.ops.completed_block(hidden)
                hidden, completed = base_hidden, base_completed
            for i in range(6, 18):
                slot = i if turn == 0 else 24 + 12 * (turn - 1) + i - 6
                with profile.location(layer=i, visit=slot, recursive_pass=turn):
                    messages = None
                    if turn and group == 1:
                        messages = self.ops.cross_pass(previous_block,previous_hidden,self.messages[i-6])
                    elif turn:
                        offset = (i-6) % group
                        if offset == 0:
                            rows = self.ops.cross_pass(previous_block,previous_hidden,self.messages[i - 6:i - 6 + group].reshape(group * 4, 2304)).reshape(group,4,2304)
                        messages = rows[offset].reshape(1,4,2304)
                hidden, completed = self._layer(i, slot, hidden, completed, state, messages)
        for i in range(18, 24):
            hidden, completed = self._layer(i, i, hidden, completed, state)
        state.position += 1
        self.positions += 1
        profile.count("physical_positions", hidden.shape[0])
        if not emit:
            return None
        final = self.ops.fixed_attention_input(
            state.completed, completed, hidden, self.final_query, self.final_norm, None, None,
        )[0]
        self.selects += 1
        profile.count("head_rows", hidden.shape[0])
        return self.head(final) if sampler is None else sampler.select(self.head, final, lanes)

    def generate_many(self, prompts, max_tokens, eos_ids=(), ignore_eos=False, *, sampler=None, lanes=None):
        """Complete one lane at a time, keeping only its KV and recurrent state live."""
        if max_tokens < 1 or not prompts or any(not p or len(p) + max_tokens - 1 > self.capacity for p in prompts):
            raise ValueError('prompt and generation exceed compiled capacity')
        lanes = tuple(range(len(prompts))) if lanes is None else tuple(lanes)
        if len(lanes) != len(prompts):
            raise ValueError('one output lane per prompt is required')
        return [self._generate_lane(prompt, max_tokens, eos_ids, ignore_eos, sampler, lane)
                for prompt, lane in zip(prompts, lanes, strict=True)]

    def _generate_lane(self, prompt, max_tokens, eos_ids, ignore_eos, sampler, lane):
        state = self.new_state(len(prompt) + max_tokens - 1)
        operator = getattr(state, "operator", None)
        if not isinstance(operator, PagedDeviceAttention):
            return self._resume_lane(state, prompt, max_tokens, eos_ids, ignore_eos, sampler, lane)
        try:
            self._reuse_prefix(state, prompt)
            return self._resume_lane(state, prompt, max_tokens, eos_ids, ignore_eos, sampler, lane,
                                     prefix_operator=operator)
        finally:
            operator.release(state.attention)

    @staticmethod
    def _reuse_prefix(state, prompt):
        hit = state.operator.load_prefix(prompt)
        if hit is not None:
            state.position, state.attention, state.conv, state.completed = hit
            profile.count("prefix_reused_tokens", state.position)
            profile.count("prefix_reused_pages", len(state.attention.pages))

    def _prefill_lane(self, state, prompt, sampler, lanes, prefix_operator):
        prefill_chunk = 32
        boundary = None
        if prefix_operator is not None:
            page = prefix_operator.page_size
            boundary = ((len(prompt) - 1) // page) * page
        for start in range(state.position, len(prompt), prefill_chunk):
            tokens = torch.tensor(prompt[start:start + prefill_chunk], dtype=torch.int32)
            with profile.location(phase="prefill", position=start):
                residual, query = self.prepare_inputs(tokens)
            for offset in range(tokens.shape[0]):
                row = slice(offset, offset + 1)
                result = self.step(None, state, emit=start + offset == len(prompt) - 1,
                                   prepared=(residual[row], query[row]), sampler=sampler,
                                   lanes=lanes, phase="prefill")
                profile.count("prefill_positions")
                if state.position == boundary:
                    prefix_operator.save_prefix(prompt[:boundary], state.attention, state.conv, state.completed)
                    profile.count("prefix_checkpoint_tokens", boundary)
        return result

    def _resume_lane(self, state, prompt, max_tokens, eos_ids, ignore_eos, sampler, lane, *, prefix_operator=None):
        lanes = (lane,)
        result = self._prefill_lane(state, prompt, sampler, lanes, prefix_operator)
        outputs = []
        for iteration in range(max_tokens):
            tokens = result if sampler is None else result[0]
            if sampler is None:
                with profile.span("greedy_result_wait_copy"):
                    picked = int(tokens.cpu().item())
                    if not 0 <= picked < VOCAB_SIZE:
                        raise RuntimeError("greedy head returned an ID outside the text vocabulary")
            else:
                picked = sampler.consume(result, lanes, (True,))[0]
            outputs.append(picked)
            profile.output_token(lane)
            if iteration + 1 == max_tokens or (not ignore_eos and picked in eos_ids):
                break
            profile.count("resident_decode_input_rows")
            result = self.step(tokens, state, emit=True, sampler=sampler, lanes=lanes)
            profile.count("decode_positions")
        return outputs

    def generate_paged_group(self, prompts, max_tokens, eos_ids, ignore_eos, *, sampler=None, lanes=None):
        """Prefill lanes independently and share expert launches during paged decode."""
        if len(prompts) not in (2, 4) or len(prompts) != len(lanes):
            raise ValueError("paged execution requires two or four physical lanes")
        states, outputs = [], [[] for _ in prompts]
        try:

            for prompt in prompts:
                state = self.new_state(len(prompt) + max_tokens - 1)
                states.append(state)
                self._reuse_prefix(state, prompt)
            picked = []
            for state, prompt, lane in zip(states, prompts, lanes, strict=True):

                if state.position == 0:
                    self._reuse_prefix(state, prompt)
                result = self._prefill_lane(state, prompt, sampler, (lane,), state.operator)
                picked.append(int(result.cpu().item()) if sampler is None
                              else sampler.consume(result, (lane,), (True,))[0])
            conv = torch.cat([state.conv for state in states], dim=2)
            completed = [torch.cat(rows, dim=0) for rows in zip(*(s.completed for s in states), strict=True)]
            active = [True] * len(states)
            for iteration in range(max_tokens):
                for i, (lane, token) in enumerate(zip(lanes, picked, strict=True)):
                    if active[i]:
                        if not 0 <= token < VOCAB_SIZE:
                            raise RuntimeError("head returned an ID outside the text vocabulary")
                        outputs[i].append(token)
                        profile.output_token(lane)
                        active[i] = ignore_eos or token not in eos_ids
                if iteration + 1 == max_tokens or not any(active):
                    break
                ids = torch.tensor([token if live else 0 for token, live in zip(picked, active, strict=True)],
                                   dtype=torch.int32)
                prepared = self.prepare_inputs(ids)
                completed, result = paged_decode_step(self, states, prepared, conv, completed, True, sampler, lanes)
                picked = result.cpu().tolist() if sampler is None else sampler.consume(result, lanes, active)
            return outputs
        finally:
            for state in states:
                state.operator.release(state.attention)
