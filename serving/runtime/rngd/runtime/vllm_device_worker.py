from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import socket
import sys
from time import perf_counter_ns
import traceback


sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib.metadata import version as _sdk_version
for _dep,_rev in (("furiosa-torch","2026.6.0b0"),("furiosa-kernels","2026.6.0b0"),("furiosa-tcl","2026.6.0b0"),("furiosa-tcc","2026.6.0b1")):
    if _sdk_version(_dep)!=_rev:
        raise RuntimeError(f"Expected {_dep} {_rev}")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sdk6-vendor-kernels"))

import furiosa.torch as ft
import furiosa.tcl as _tcl
for _module in (ft,_tcl):
    if not Path(_module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Unexpected interpreter path {_module.__file__}")
print("INKLING SDK",sys.prefix,ft.__file__,_tcl.__file__,flush=True)
import torch

from device_sampling import GroupSampler, SamplingRequest
from engine import DecodeBatchAllocationError, Engine, RequestState
import inkling_profile as profile
from inkling_step_sequence import _prefix_attention
from mooncake_prefix import MooncakePrefix
from paged_serving import FP8
from prompt_wire import PromptDecoder
from quantizers import DEFAULT_AOT


@dataclass
class Request:
    tokens: list[int]
    prompt_length: int
    sampler: SamplingRequest | None
    state: RequestState | None = None
    last_device_token: torch.Tensor | None = None
    scheduler_blocks: list[int] | None = None
    prefix_namespace: str | None = None
    defer_greedy: bool = False

    def release(self):
        self.pending59=[]
        if self.state is not None:
            self.state.operator.release(self.state.attention)
            self.state = None
        self.last_device_token = None


class DeviceRunner:
    def __init__(self):
        self.engine = None
        self.requests = {}
        self.reporting_requests = set()
        self.prompt_decoder = PromptDecoder()
        self.schedule_index = 0
        self.sample_batch = os.getenv("INK_SAMPLE_BATCH", "1") == "1"
        self.workspace_retry_at = {}
        self.profile_stride = max(1, int(os.environ.get("INKLING_PROFILE_SCHEDULE_STRIDE", "32")))
        self.slow_schedule_ns = max(0, int(os.environ.get("INKLING_SLOW_SCHEDULE_MS", "0"))) * 1_000_000
        self.prefill_width = int(os.environ.get("INKLING_PREFILL_WIDTH", "1"))
        self.batch_final_prompt = os.environ.get("INKLING_BATCH_FINAL_PROMPT") == "1"
        self.merge_final_prompt = os.environ.get("INKLING_MERGE_FINAL_PROMPT") == "1"
        self.merge_partitioned_final_prompt = os.environ.get("INKLING_MERGE_PARTITIONED_FINAL_PROMPT") == "1"
        self.batch_cached_suffix = os.environ.get("INKLING_BATCH_CACHED_SUFFIX") == "1"
        self.batch_short_prefill = os.environ.get("INKLING_BATCH_SHORT_PREFILL") == "1"
        self.bulk_prefix_forks = os.environ.get("INKLING_BULK_PREFIX_FORKS") == "1"
        self.async_prefix_copies = os.environ.get("INKLING_ASYNC_PREFIX_COPY") == "1"

    def load(self, model, capacity, max_sequences, prefix, dtype, cache_bytes=None):
        torch.set_num_threads(3)
        torch.set_num_interop_threads(1)
        ft.set_fusion(8)
        ft.config.set_cpu_fallback(False)
        kv_dtype = {"fp8": FP8, "bf16": torch.bfloat16}[dtype]
        pages_per_sequence = (capacity + 255) // 256
        bytes_per_page = 8 * 2 * 256 * 8 * 128 * torch.empty((), dtype=kv_dtype).element_size()
        pool_bytes = cache_bytes or int(os.environ.get("INKLING_SHARED_KV_BYTES", "0"))
        if not pool_bytes:
            pool_bytes = (1 + min(4, max_sequences) * pages_per_sequence) * bytes_per_page
        from native_cache import hydrate
        aot = os.getenv("INKLING_AOT_DIR", DEFAULT_AOT)
        hydrate(aot)
        self.engine = Engine(model, capacity, aot=aot,
                             kv_dtype=kv_dtype, kv_pool_bytes=pool_bytes)
        if self.prefill_width not in (1, 16, 32, 64, 128, 256, 512, 1024, *self.engine.expert_batch_widths):
            raise ValueError("prefill width requires an installed expert batch")
        self.operator = self.engine.paged_operator()
        expected=os.getenv("INK_SHARED_POLICY")
        if expected is not None:
            if expected not in ("0","1") or (expected=="1")!=bool(self.operator.enable_shared_gqa):
                raise RuntimeError("shared GQA mode differs from serving configuration")
            print("INK_SHARED_VERIFIED",expected,"suffix",self.batch_cached_suffix,flush=True)
        self.operator.prefetch_decode_rows = True
        self.operator.reuse_position_page = True
        if os.environ.get("INKLING_RESIDENT_KV_LANES") == "1":
            self.operator.resident_lane_limit = max_sequences
        self.prefix = prefix
        self.spread_mixed_pages = (prefix and os.getenv("INK_MIXED_KV") == "spread"
                                  and int(os.getenv("INK_MC_BATCH","0")) > 0)
        if prefix:
            self.operator.remote_prefix = MooncakePrefix.from_env(model, self.operator)
        from accel import Boost
        self.engine.boost=Boost(self)
        self.save_nearby=self.prefix and os.getenv("INK_SAVE_NEARBY")=="1"
        if os.getenv("INK_SDK_CPU"):
            import smt
            smt.align()
            os.sched_setaffinity(0,{int(os.environ["INK_SDK_CPU"])})
        return {"output_logprobs_version": 1, "prompt_wire_version": 1, "scoped_prefix_version": 1, "cache_pages": self.operator.arena.capacity + 1, "page_bytes": self.operator.page_bytes}

    def warm_greedy(self):
        if self.engine.capacity<2:
            return {"elapsed_seconds":0.0}
        maximum=self.operator.resident_lane_limit or 1
        widths=[b for b in (8,6,4,2,1) if b<=maximum and (b==1 or b in self.engine.expert_batch_widths)]
        started=perf_counter_ns()
        n=min(32,self.engine.capacity-1)
        qs=[]
        prefix=self.prefix
        before=self.operator.arena.free_pages
        try:
            self.prefix=False
            for j in range(max(widths)):
                req=Request([128+(i*167+j)%997 for i in range(n)],n,None)
                qs.append(req)
                self.run_request(req,0,n)
            for b in widths:
                if qs[0].state.position>=self.engine.capacity:
                    break
                if b==1:
                    self.decode_single(qs[0])
                else:
                    self.decode_group(list(enumerate(qs[:b])),[None]*b)
                self.synchronize()
                print("warm greedy",b,flush=True)
            if self.engine.capacity>260 and maximum>=1:
                for req in qs:
                    req.release()
                qs.clear()
                q=Request([128+i%997 for i in range(260)],260,None)
                qs.append(q)
                self.run_request(q,0,260)
                self.decode_single(q)
                self.synchronize()
                if os.getenv("INK_WARM_LONG")=="1" and self.engine.capacity>2060:
                    q.release()
                    qs.clear()
                    for j in range(max(widths)):
                        n=2052 if j==0 else 32+j
                        q=Request([128+(i*19+j)%997 for i in range(n)],n,None)
                        qs.append(q)
                        self.run_request(q,0,n)
                    for b in widths:
                        if b==1:
                            self.decode_single(qs[0])
                        else:
                            self.decode_group(list(enumerate(qs[:b])),[None]*b)
                        self.synchronize()
                        print("warm paged",b,flush=True)
                if os.getenv("INK_WARM_SHAPES")=="1" and self.prefill_width>=4 and self.engine.capacity>=4096:
                    for req in qs:req.release()
                    qs.clear()

                    for start in (0,2048):
                        for j in range(self.prefill_width.bit_length()):
                            width=1<<j
                            n=start+2*width
                            req=Request([128+(i*7+j)%997 for i in range(n)],n,None)
                            qs.append(req)
                            if start:self.run_request(req,0,start)
                            self.run_request(req,start,width)
                            self.run_request(req,start+width,width)
                            self.synchronize()
                            if req.state.position!=n or len(req.tokens)!=n+1:
                                raise RuntimeError("incomplete warmup for prefill tail")
                            req.release()
                            qs.clear()
                            print("warm prefill tail",start,width,flush=True)
                        if os.getenv("INK_PAD56")=="1":
                            for width in (16,32,64,128,256):
                                if start and (width==16 or os.getenv("INK_HEAL_WRAPPED")!="1"):continue
                                n=start+width-1
                                req=Request([171+(i*7+width)%997 for i in range(n)],n,None)
                                qs.append(req)
                                self.run_request(req,0,n)
                                self.synchronize()
                                if req.state.position!=n or len(req.tokens)!=n+1:
                                    raise RuntimeError("incomplete warmup for padded tile")
                                req.release()
                                qs.clear()
                                print("warm valid tail",start,width,flush=True)
        finally:
            self.prefix=prefix
            for req in qs:
                req.release()
        if self.operator.arena.free_pages!=before:
            raise RuntimeError("warmup retained live KV pages")
        seconds=(perf_counter_ns()-started)*1e-9
        print(f"INKLING greedy warmup before readiness seconds={seconds:.3f}",flush=True)
        return {"elapsed_seconds":seconds,"widths":widths}

    def synchronize(self):
        ft.current_stream(self.engine.device).synchronize()
        return {}

    def schedule(self, new, finished, preempted, requests, page_updates=(), prefix_namespaces=None, limits59=None):
        self.limits59=limits59 or {}
        return self._schedule(new,finished,preempted,requests,page_updates,prefix_namespaces)

    def _schedule(self, new, finished, preempted, requests, page_updates=(), prefix_namespaces=None):
        index = self.schedule_index
        self.schedule_index += 1
        trace_id = f"vllm-step-{index}"
        start = perf_counter_ns()
        batches = [] if self.slow_schedule_ns else None
        try:
            if profile.mode() != "off" and (index % self.profile_stride == 0 or len(new) >= 8):
                result = profile.run_profiled(start, trace_id, self.run_schedule,
                                            new, finished, preempted, requests, page_updates, batches, prefix_namespaces)
            else:
                result = self.run_schedule(new, finished, preempted, requests, page_updates, batches, prefix_namespaces)
            if not self.reporting_requests:
                return result
            reports = {}
            for index, ((req_id, _, _), tokens) in enumerate(zip(requests, result["outputs"], strict=True)):
                sampler = self.requests[req_id].sampler
                if tokens and sampler is not None and sampler.raw_report:
                    record = sampler.pending_report
                    if len(tokens) != 1 or record is None or record[0][0] != tokens[0]:
                        raise RuntimeError("SDK probability report and selected token disagree")
                    reports[index] = record
                    sampler.pending_report = None
            if reports:
                result["logprobs"] = reports
            return result
        finally:
            if batches is not None:
                stop = perf_counter_ns()
                if stop - start >= self.slow_schedule_ns:
                    profile.slow_schedule(trace_id, start, stop, batches, requests)

    def run_schedule(self, new, finished, preempted, requests, page_updates=(), batches=None, prefix_namespaces=None):
        profile.set_shape(scheduled_requests=len(requests), scheduled_tokens=sum(row[2] for row in requests),
                          capacity=self.engine.capacity)
        for req_id in finished:
            self.reporting_requests.discard(req_id)
            request = self.requests.pop(req_id, None)
            if request is not None:
                request.release()
        for req_id in preempted:
            if req_id in self.requests:
                request = self.requests[req_id]
                request.release()
                request.scheduler_blocks = None
        for req_id, payload, options, *media in new:
            temperature, top_k, top_p, seed, *report = options
            top = report[0] if report else None
            requested = tuple(report[1]) if len(report) > 1 else ()
            if top is None:
                self.reporting_requests.discard(req_id)
            else:
                self.reporting_requests.add(req_id)
            tokens = self.prompt_decoder.decode(payload)
            if media:
                from vision56 import ImageBank
                if not hasattr(self,'imagebank50'):
                    t50=perf_counter_ns()
                    self.imagebank50=ImageBank(self.engine)
                    print('V50_INIT_MS',(perf_counter_ns()-t50)/1e6,flush=True)
                tokens=self.imagebank50.bind(tokens,(prefix_namespaces or {}).get(req_id),{r.prefix_namespace for r in self.requests.values()},media[0])
            previous = self.requests.get(req_id)
            if previous is not None:
                previous.release()
            sampler = (SamplingRequest(1, temperature=temperature, top_k=top_k, top_p=top_p,
                                       seed=seed, report=top is not None, report_top=top or 0, raw_report=top is not None, requested_ids=requested)
                       if temperature or top is not None else None)
            self.requests[req_id] = Request(tokens, len(tokens), sampler,
                                            prefix_namespace=(prefix_namespaces or {}).get(req_id))
            self.requests[req_id].limit59=getattr(self,'limits59',{}).get(req_id,0) or 0
        for req_id, blocks, replace in page_updates:
            request = self.requests[req_id]
            if any(block < 0 or block > self.operator.arena.capacity for block in blocks):
                raise ValueError("vLLM supplied a block outside the Inkling KV arena")
            if replace:
                request.release()
                request.scheduler_blocks = list(blocks)
            elif request.scheduler_blocks is None:
                request.scheduler_blocks = list(blocks)
            else:
                request.scheduler_blocks.extend(blocks)
            if request.state is not None:
                request.state.attention.scheduler_blocks = request.scheduler_blocks
        outputs = [[] for _ in requests]
        decode, final_prompt, suffix = [], [], []
        sampled = []
        short_prefills = {}
        spread = (self.spread_mixed_pages and self.operator.remote_prefix is not None
                  and len(requests) > 1 and any(count == 1 and start >= self.requests[rid].prompt_length
                                              for rid, start, count in requests))
        defer_resident = (self.bulk_prefix_forks or self.async_prefix_copies) and len(requests) > 1
        for index, (req_id, start, count) in enumerate(requests):
            request = self.requests[req_id]
            if (self.batch_short_prefill and start == 0 and request.state is None and request.sampler is None
                    and 1 < count == request.prompt_length < self.operator.page_size):

                short_prefills.setdefault(count, []).append((index, request))
                continue
            last_input = request.sampler is None and count == 1 and start == len(request.tokens) - 1
            at_end_of_prompt = last_input and start == request.prompt_length - 1
            if (self.batch_cached_suffix and len(requests) > 1 and self.prefix and request.sampler is None
                    and 1 < count <= 8 and self.operator.page_size <= start
                    and start + count <= request.prompt_length
                    and start // self.operator.page_size == (request.prompt_length - 1) // self.operator.page_size):
                self.initialize_request(request, defer_resident=True)
                if request.state.position == start:
                    suffix.append((index, request, start + count))
                    continue
            if ((self.batch_final_prompt or defer_resident) and at_end_of_prompt and self.prefix
                    and start >= self.operator.page_size):
                self.initialize_request(request, defer_resident=defer_resident)
                if request.state.position == start:
                    final_prompt.append((index, request))
                    continue
            if (request.sampler is not None and count == 1 and start == len(request.tokens) - 1
                    and request.state is not None and start == request.state.position >= request.prompt_length):
                if self.sample_batch:
                    sampled.append((index, request))
                    continue
                if batches is not None:
                    batches.append(("sample_decode", 1, start, 1))
                outputs[index] = self.decode_single(request)
                continue
            if getattr(request,'pending59',None):
                if not last_input or request.state.position!=start+len(request.pending59):
                    raise RuntimeError("cached decode cursor differs from scheduler")
                outputs[index]=self.take59(request)
                continue
            if last_input and request.state is not None and start == request.state.position >= request.prompt_length:
                if (len(requests)==len(self.requests)==1 and getattr(request,'limit59',0)
                        and request.scheduler_blocks and start//256 < len(request.scheduler_blocks)
                        and self.operator.page_size==256 and request.state.attention.lane is not None
                        and request.state.decode_batch is None):
                    k=min(8,256-start%256,request.limit59-len(request.tokens)+request.prompt_length,self.engine.capacity-start)
                    if k>1:
                        outputs[index]=self.burst59(request,k)
                        continue
                decode.append((index, request))
                continue
            if batches is not None:
                batches.append(("request", 1, start, count))
            outputs[index] = self.run_request(request, start, count)
            if spread and count > 1 and start + count < request.prompt_length:
                self.operator.remote_prefix.spread_pages(request, self.operator, start, count)
        if sampled:
            self.run_sampled(sampled, outputs, batches)
        for count, cohort in short_prefills.items():
            self.run_short_prefills(cohort, count, outputs, batches)
        if suffix:
            if self.run_cached_suffix(suffix, final_prompt, decode, outputs, batches):
                return {"outputs": outputs}
            for index, request, end in suffix:
                position = request.state.position
                if batches is not None:
                    batches.append(("request", 1, position, end - position))
                outputs[index] = self.run_request(request, position, end - position)
        if defer_resident and final_prompt:
            self.operator.attach_resident_prefixes([request.state.attention for _, request in final_prompt],
                                                  asynchronous=self.async_prefix_copies)
        if self.merge_final_prompt and final_prompt and decode:


            candidates = sorted((*final_prompt, *decode), key=lambda entry: entry[0])
            states = tuple(request.state for _, request in candidates)
            if self.can_merge_final_prompt(states, partitioned=self.merge_partitioned_final_prompt):
                profile.count("merged_first_tokens", len(final_prompt))
                self.run_batches(candidates, outputs, batches, merged=True)
                return {"outputs": outputs}
        if self.batch_final_prompt:
            self.run_batches(final_prompt, outputs, batches, final_prompt=True)
        else:
            for index, request in final_prompt:
                if batches is not None:
                    batches.append(("final_prompt", 1, request.state.position, 1))
                outputs[index] = self.run_request(request, request.state.position, 1)
        self.run_batches(decode, outputs, batches)
        return {"outputs": outputs}

    def run_short_prefills(self, cohort, count, outputs, batches):
        """Share one traversal across independent requests at the same causal position."""

        widths = [width for width in self.engine.expert_batch_widths if 4 <= width <= 16]
        index = 0
        for width in reversed(widths):
            while index + width <= len(cohort):
                group = cohort[index:index + width]
                for _, request in group:
                    self.initialize_request(request)
                try:
                    for _ in range(count):
                        self.decode_scheduled_group(group, outputs)
                except DecodeBatchAllocationError:


                    for slot, request in group:
                        offset = request.state.position
                        outputs[slot] = self.run_request(request, offset, count - offset)
                else:
                    profile.count("batched_short_prefill_tokens", width * count)
                    if batches is not None:
                        batches.append(("short_prefill", width, 0, count))
                index += width
        for slot, request in cohort[index:]:
            outputs[slot] = self.run_request(request, 0, count)

    def run_cached_suffix(self, suffix, final_prompt, decode, outputs, batches):
        requests = list(suffix)
        requests.extend((index, request, request.state.position + 1) for index, request in (*final_prompt, *decode))
        requests.sort(key=lambda row: row[0])
        states = tuple(request.state for _, request, _ in requests)
        tile = states[0].position // self.operator.chunk_size
        if any((end - 1) // self.operator.chunk_size != tile or request.state.position // self.operator.chunk_size != tile
               for _, request, end in requests):
            return False
        _, first_page, aged, scan_tail = _prefix_attention(states, self.operator)
        if first_page is None or not aged or scan_tail:
            return False
        self.operator.attach_resident_prefixes([state.attention for state in states],
                                              asynchronous=self.async_prefix_copies)
        if any(state.attention.lane is None for state in states):
            return False
        for _ in range(max(end - request.state.position for _, request, end in requests)):
            wave = [(slot, request) for slot, request, end in requests if request.state.position < end]
            profile.count("batched_cached_suffix_tokens", len(wave))
            self.run_batches(wave, outputs, batches, merged=True, scheduled=True)
        return True

    def can_merge_final_prompt(self, states, *, partitioned=False):
        widths = self.engine.expert_batch_widths
        size = len(states)
        if size not in widths and not (partitioned and 2 in widths and size > widths[-1] and size % 2 == 0):
            return False
        if any(state.attention.lane is None for state in states):
            return False
        if len({state.position // self.operator.chunk_size for state in states}) != 1:
            return False
        _, first_page, aged, scan_tail = _prefix_attention(states, self.operator)
        return first_page is not None and aged and not scan_tail

    def run_batches(self, candidates, outputs, batches=None, *, final_prompt=False, merged=False, scheduled=False):
        first = 0
        phase = "cached_suffix" if scheduled else "merged" if merged else "final_prompt" if final_prompt else "decode"
        step_group = self.decode_scheduled_group if scheduled else self.decode_group
        for width in reversed(self.engine.expert_batch_widths):
            if self.schedule_index < self.workspace_retry_at.get(width, 0):
                continue
            while first + width <= len(candidates):
                group = candidates[first:first + width]
                if width > 64 and not merged and not self.can_merge_final_prompt(
                        tuple(request.state for _, request in group)):
                    break
                position = min(request.state.position for _, request in group)
                try:
                    step_group(group, outputs)
                except DecodeBatchAllocationError:
                    profile.count("decode_workspace_width_retries")
                    self.workspace_retry_at[width] = self.schedule_index + 32
                    break
                if batches is not None:
                    batches.append((phase, width, position, 1))
                if final_prompt:
                    profile.count("batched_first_tokens", width)
                first += width
        for index, request in candidates[first:]:
            if batches is not None:
                batches.append((phase, 1, request.state.position, 1))
            if final_prompt or scheduled:
                outputs[index] = self.run_request(request, request.state.position, 1)
            else:
                outputs[index] = self.decode_single(request)

    def take59(self,q):
        token,q.last_device_token=q.pending59.pop(0)
        q.tokens.append(token)
        assert len(q.tokens)-1+len(q.pending59)==q.state.position
        return [token]

    def burst59(self,q,k):

        start=q.state.position
        assert q.sampler is None and start//256==(start+k-1)//256
        y=q.last_device_token
        if y is None:y=torch.tensor(q.tokens[-1:],dtype=torch.int32)
        out=[]
        for _ in range(k):
            y=self.engine.step(y,q.state,emit=True,sampler=None,lanes=(0,))
            if getattr(self.operator,'prefetch_decode_rows',False):
                self.operator.prepare_next_row_views(q.state.attention,q.state.position)
            out.append(y)
        q.pending59=[(int(t.cpu().item()),t) for t in out]
        self.bursts59=getattr(self,'bursts59',0)+1
        if self.bursts59<=3 or self.bursts59%1024==0:
            print("DECODE59 groups",self.bursts59,"width",k,flush=True)
        return self.take59(q)

    def run_sampled(self, sampled, outputs, batches):
        """Decode sampled requests in physical batches when their sampling kernels agree."""
        kinds = {}
        for entry in sampled:
            kinds.setdefault(GroupSampler.kind(entry[1].sampler), []).append(entry)
        for kind, items in kinds.items():
            first = 0
            if kind is not None:
                for width in reversed(self.engine.expert_batch_widths):
                    if width < 2 or self.schedule_index < self.workspace_retry_at.get(width, 0):
                        continue
                    while first + width <= len(items):
                        group = items[first:first + width]
                        try:
                            self.decode_sampled_group(group, outputs)
                        except DecodeBatchAllocationError:
                            profile.count("decode_workspace_width_retries")
                            self.workspace_retry_at[width] = self.schedule_index + 32
                            break
                        if batches is not None:
                            batches.append(("sample_decode", width, min(r.state.position for _, r in group), 1))
                        profile.count("batched_sample_rows", width)
                        first += width
            for index, request in items[first:]:
                if batches is not None:
                    batches.append(("sample_decode", 1, request.state.position, 1))
                outputs[index] = self.decode_single(request)

    def decode_sampled_group(self, group, outputs):
        requests = [request for _, request in group]
        sampler = GroupSampler([request.sampler for request in requests])
        defer = all(getattr(request, "defer_greedy", False) for request in requests)
        tokens = self.engine.step_paged_greedy_batch([request.tokens[-1] for request in requests],
                                                    tuple(request.state for request in requests),
                                                    sampler=sampler, defer=defer)
        for (index, request), picked in zip(group, tokens, strict=True):
            request.tokens.append(picked)
            request.last_device_token = None
            outputs[index] = [] if defer else [picked]
        # stream28 defers a sampled width only after one synchronous step built its graph.
        self.sampled_ready = getattr(self, "sampled_ready", set()) | {len(group)}

    def decode_group(self, group, outputs):
        defer = all(getattr(request, "defer_greedy", False) for _, request in group)
        tokens = self.engine.step_paged_greedy_batch([request.tokens[-1] for _, request in group],
                                                    tuple(request.state for _, request in group), defer=defer)
        for (index, request), picked in zip(group, tokens, strict=True):
            request.tokens.append(picked)
            request.last_device_token = None
            outputs[index] = [] if defer else [picked]

    def decode_scheduled_group(self, group, outputs):
        requests = [request for _, request in group]
        emit = any(request.state.position + 1 == len(request.tokens) for request in requests)
        picked = self.engine.step_paged_greedy_batch(
            [request.tokens[request.state.position] for request in requests],
            tuple(request.state for request in requests), select_tokens=emit,
        )
        for lane, (index, request) in enumerate(group):
            request.last_device_token = None
            if request.state.position == len(request.tokens):
                request.tokens.append(picked[lane])
                outputs[index] = [picked[lane]]

    def decode_single(self, request):
        token = request.last_device_token
        if token is None:
            token = torch.tensor([request.tokens[-1]], dtype=torch.int32)
        sampler = request.sampler
        inline = GroupSampler.inline and GroupSampler.kind(sampler) is not None
        if inline:
            sampler = GroupSampler([sampler])
            if token.device != self.engine.device:
                token = token.to(self.engine.device)
        with profile.sdk_decode_trace(self.engine.device, 1):
            result = self.engine.step(token, request.state, emit=True, sampler=sampler, lanes=(0,))
        if inline:
            if getattr(self.operator, "prefetch_decode_rows", False):
                self.operator.prepare_next_row_views(request.state.attention, request.state.position)
            if request.defer_greedy:
                sampler.consume(result, defer=True)
                request.last_device_token = result
                request.tokens.append(None)
                return []
            picked = sampler.consume(result)[0]
            request.tokens.append(picked)
            request.last_device_token = result
            return [picked]
        if getattr(self.operator, "prefetch_decode_rows", False):
            self.operator.prepare_next_row_views(request.state.attention, request.state.position)
        return self.record_selection(request, result)

    @staticmethod
    def record_greedy(request, result):
        if request.defer_greedy:
            # The vLLM async frame owns the next host read. Keep the device
            # result available as input to the next scheduled decode.
            request.last_device_token=result
            request.tokens.append(None)
            return []
        token = int(result.cpu().item())
        request.tokens.append(token)
        request.last_device_token = result
        return [token]

    def initialize_request(self, request, *, defer_resident=False):
        if request.state is None:
            with profile.span("initialize_request"):
                request.state = self.engine._new_state(self.operator, 1, prefix=request.tokens if self.prefix else None,
                                                       defer_resident=defer_resident,
                                                       prefix_namespace=request.prefix_namespace,
                                                       allow_exact_prefix=len(request.tokens) == request.prompt_length)
            if request.state.position:
                print(f"INKLING prefix_reused_tokens={request.state.position}", flush=True)
            request.state.attention.scheduler_blocks = request.scheduler_blocks
        if self.engine.boost.match_count:self.engine.boost.match_request(request)
        if not defer_resident and request.state.attention.lane is None:
            self.operator.attach_resident_lane(request.state.attention)

    def run_request(self, request, start, count):
        end = start + count
        if end > len(request.tokens):
            raise RuntimeError("the vLLM schedule refers to unavailable input tokens")
        self.initialize_request(request, defer_resident=self.batch_cached_suffix)
        state = request.state
        if state.position >= end:
            if state.position == end == request.prompt_length and state.attention.prefix_readout is not None:
                self.operator.attach_resident_lane(state.attention)
                hidden = state.attention.prefix_readout
                state.attention.prefix_readout = None
                head = self.engine.head
                result = head(hidden) if request.sampler is None else request.sampler.select(head, hidden, (0,))
                profile.count("exact_prompt_readouts")
                print(f"INKLING exact_prompt_readout_tokens={end}", flush=True)
                return self.record_selection(request, result)
            return []
        if self.batch_cached_suffix:
            self.operator.attach_resident_lane(state.attention)
        boundary = ((request.prompt_length - 1) // self.operator.page_size) * self.operator.page_size
        policy=int(os.environ.get('INK_CACHE_POLICY','7'))
        if policy not in (4,5,6,7):raise ValueError('cache policy')
        self.operator.cache_policy=policy
        if policy>=3 and request.prompt_length%self.operator.page_size==0:boundary=request.prompt_length
        if not hasattr(request,'_seals63'):
            from window63 import checkpoints
            request._seals63=checkpoints(request.tokens[:request.prompt_length],boundary) if self.prefix and self.operator.remote_prefix is not None else ()
        seals=request._seals63
        result = None
        span=max(32,self.prefill_width)
        for offset in range(state.position, end, span):
            limit = min(offset + span, end)
            ids=request.tokens[offset:limit]
            length=limit-offset
            tail=length%self.operator.page_size
            padding=0


            if (os.getenv("INK_PAD56")=="1" and self.operator.page_size==256 and self.prefill_width>=256 and
                offset%256==0 and limit==end==request.prompt_length==len(request.tokens) and
                9<=tail and tail.bit_count()>=int(os.getenv("INK_PAD_MIN","3")) and (end<=1024 or (tail>=17 and os.getenv("INK_HEAL_WRAPPED")=="1"))):
                padding=(1<<(tail-1).bit_length())-tail
                ids=ids+[0]*padding
                if os.getenv("INK_PAD_TRACE")=="1":print("PAD56",offset,length,tail,padding,flush=True)
            residual, query = self.engine.prepare_inputs(torch.tensor(ids, dtype=torch.int32))
            while state.position < limit:
                position = state.position
                stop = min(limit, request.prompt_length)
                if self.prefix and position < boundary:
                    stop = min(stop, boundary)
                    for seal in seals:
                        if position<seal<stop:
                            stop=seal
                            break


                    before = boundary - self.operator.page_size
                    if self.save_nearby and policy<2 and position < before < stop and request.prompt_length % self.operator.page_size:
                        stop = before
                available = min(self.prefill_width, max(1, stop - position))
                width = 1 << (available.bit_length() - 1)
                active=None
                if padding and limit-position==tail:
                    assert position%256==0 and available==tail
                    active=width=tail
                row = slice(position - offset, position - offset + width+(padding if active else 0))
                emit = position + width == len(request.tokens)
                state.capture_prefix_readout = (self.prefix and emit and position + width == request.prompt_length
                                                and request.prompt_length % self.operator.page_size == 0)
                snapshot=(self.prefix and self.save_nearby and not emit and
                          (position + width == boundary or
                           (policy<2 and position + width == boundary - self.operator.page_size and
                            request.prompt_length % self.operator.page_size)))
                intermediate=not emit and position+width in seals
                snapshot=snapshot or intermediate
                state.capture_prefix_readout=state.capture_prefix_readout or bool(snapshot)
                prepared = residual[row], query[row]
                sampler=request.sampler if emit else None
                if width > 1:
                    result = self.engine.step_paged_prefill(state, prepared, emit=emit or bool(snapshot), sampler=sampler, active=active,
                                                           lanes=(0,))
                else:
                    result = self.engine.step(None, state, emit=emit or bool(snapshot), prepared=prepared,
                                              sampler=sampler, lanes=(0,),
                                              phase="prefill" if position < request.prompt_length else "decode")
                if snapshot:
                    if state.attention.prefix_readout is None:
                        raise RuntimeError("missing sealed prefix readout")
                    result=None
                if self.prefix and state.position == boundary and not snapshot and not state.capture_prefix_readout:
                    self.operator.save_prefix(request.tokens[:boundary], state.attention, state.conv, state.completed,
                                              namespace=request.prefix_namespace)
                if state.capture_prefix_readout:
                    if intermediate:

                        try:
                            self.operator.remote_prefix.publish(request.tokens[:state.position],self.operator,
                                state.attention,state.conv,state.completed,namespace=request.prefix_namespace,
                                readout=state.attention.prefix_readout)
                        except (RuntimeError,ValueError,OSError) as exc:
                            if isinstance(exc,torch.OutOfMemoryError):raise
                            logging.getLogger(__name__).warning('Optional intermediate publish failed (%s)',type(exc).__name__)
                    else:
                        self.operator.save_prefix(request.tokens[:state.position], state.attention, state.conv, state.completed,
                                                  namespace=request.prefix_namespace, readout=state.attention.prefix_readout,
                                                  adjacent=bool(snapshot and state.position <= request.prompt_length - self.operator.page_size))
                    state.attention.prefix_readout = None
                    state.capture_prefix_readout = False
        if result is None:
            return []
        return self.record_selection(request, result)

    def record_selection(self, request, result):
        if request.sampler is None:
            return self.record_greedy(request, result)
        if request.defer_greedy and GroupSampler.kind(request.sampler) is not None:
            # Same contract as record_greedy: stream28 reads the device token one step later.
            request.sampler.counters[0] += 1
            request.last_device_token = result[0]
            request.tokens.append(None)
            return []
        picked = request.sampler.consume(result, (0,), (True,))[0]
        request.tokens.append(picked)
        request.last_device_token = result[0]
        return [picked]


def main(fd):
    if profile.mode() != "off":
        logging.basicConfig(level=logging.INFO)
        logging.getLogger("furiosa_torch").setLevel(logging.WARNING)
    runner = DeviceRunner()
    calls = {"load": runner.load, "schedule": runner.schedule, "synchronize": runner.synchronize, "warm_greedy": runner.warm_greedy}
    try:
        if os.getenv("INK_PIPE28")=="1":
            from stream28 import serve
            with socket.socket(fileno=fd) as control:
                return serve(control,runner,calls)
        with socket.socket(fileno=fd) as control, control.makefile("rwb") as channel:
            for line in channel:
                try:
                    message = json.loads(line)
                    result = calls[message.pop("op")](**message)
                except Exception as error:
                    traceback.print_exc()
                    channel.write(json.dumps({"error": str(error)}).encode() + b"\n")
                    channel.flush()
                    return 1
                channel.write(json.dumps(result, separators=(",", ":")).encode() + b"\n")
                channel.flush()
    finally:
        if hasattr(runner, "operator") and runner.operator.remote_prefix is not None:
            runner.operator.remote_prefix.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1])))
