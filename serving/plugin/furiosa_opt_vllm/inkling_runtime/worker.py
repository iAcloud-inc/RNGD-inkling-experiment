from copy import copy
import json
import os
from pathlib import Path
import socket
import subprocess

import numpy as np
import torch

from .prompt_wire import PromptEncoder
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase


class InklingWorker(WorkerBase):
    """Runs each vLLM schedule through one SDK process with its own PyTorch ABI."""

    def init_device(self):
        self.process = self.channel = None

    def get_supported_tasks(self):
        return ("generate",)

    def get_supported_kv_cache_layouts(self):
        return ["LBNHC"]

    def set_kv_cache_layout(self, layout):
        if layout != "LBNHC":
            raise ValueError("Inkling paged KV requires LBNHC layout")

    def _call(self, op, **data):
        try:
            payload = json.dumps({"op": op, **data}, separators=(",", ":")).encode()
            self.channel.write(payload + b"\n")
            self.channel.flush()
            line = self.channel.readline()
        except OSError as error:
            raise RuntimeError(f"Inkling SDK process disconnected during {op}") from error
        if not line:
            raise RuntimeError(f"Inkling SDK process exited during {op}: {self.process.poll()}")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(f"Inkling SDK {op}: {result['error']}")
        return result

    def load_model(self, *, load_dummy_weights=False):
        if load_dummy_weights:
            raise ValueError("Inkling requires checkpoint weights")
        root = Path(os.environ["INKLING_RNGD_RUNTIME"]).resolve()
        python = os.environ.get("FURIOSA_SDK_PYTHON", "/opt/furiosa/sdk-2026.5.0b5/bin/python")
        control, device = socket.socketpair()
        try:
            self.process = subprocess.Popen(
                [python, "-I", str(root / "vllm_device_worker.py"), str(device.fileno())],
                pass_fds=(device.fileno(),),
            )
            self.channel = control.makefile("rwb")
        finally:
            control.close()
            device.close()
        self.cache_dtype = os.environ.get("INKLING_KV_DTYPE", "fp8")
        try:
            result = self._call("load", model=self.model_config.model,
                                capacity=self.model_config.max_model_len,
                                max_sequences=self.scheduler_config.max_num_seqs,
                                prefix=self.cache_config.enable_prefix_caching,
                                dtype=self.cache_dtype,
                                cache_bytes=self.cache_config.kv_cache_memory_bytes)
        except Exception:
            self.shutdown()
            raise
        self.output_logprobs = result.get("output_logprobs_version") == 1
        self.scoped_prefix = result.get("scoped_prefix_version") == 1
        self.prompt_encoder = (PromptEncoder(256) if result.get("prompt_wire_version") == 1
                               and self.cache_config.enable_prefix_caching else None)
        self.cache_pages = result["cache_pages"]
        if result["page_bytes"] != self.get_cache_block_size_bytes():
            self.shutdown()
            raise ValueError("the vLLM scheduler and the Inkling runtime report different KV page sizes")

    def get_kv_cache_spec(self):
        dtype = {"fp8": torch.float8_e4m3fn, "bf16": torch.bfloat16}[self.cache_dtype]
        return {f"inkling.full.{slot}": FullAttentionSpec(block_size=256, num_kv_heads=8,
                                                         head_size=128, dtype=dtype)
                for slot in range(8)}

    def get_cache_block_size_bytes(self):
        return sum(spec.page_size_bytes for spec in self.get_kv_cache_spec().values())

    def determine_available_memory(self):
        return self.cache_pages * self.get_cache_block_size_bytes()

    def initialize_from_config(self, kv_cache_config):
        if not 1 < kv_cache_config.num_blocks <= self.cache_pages:
            raise ValueError("vLLM assigned more blocks than the Inkling KV pool can address")
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks

    def compile_or_warm_up_model(self):
        if os.environ.get("INKLING_WARM_GREEDY")=="1":
            self._call("warm_greedy")
        return CompilationTimes(language_model=0.0, encoder=0.0)

    def check_health(self):
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("Inkling SDK worker is unavailable")

    def synchronize_device(self):
        self._call("synchronize")

    def execute_model(self, schedule):
        new = []
        page_updates = []
        namespaces = {}
        cursor = {}
        for request in schedule.scheduled_new_reqs:
            if request.prompt_token_ids is None or  request.sampling_params is None:
                raise ValueError("Inkling requires a text token prompt and generation sampling parameters")
            params = request.sampling_params
            namespace = (params.extra_args or {}).get("_inkling_prefix_namespace")
            if namespace is not None:
                if not self.scoped_prefix:
                    raise ValueError("the SDK worker must support per-request cache salts")
                namespaces[request.req_id] = namespace
            options = (params.temperature, params.top_k, params.top_p, params.seed)
            if params.num_logprobs is not None:
                if not self.output_logprobs or self.model_config.logprobs_mode != "raw_logprobs":
                    raise ValueError("Inkling SDK requires raw_logprobs mode for output logprobs")
                options += (params.num_logprobs,)
                if params.logprob_token_ids:
                    options += (list(params.logprob_token_ids),)
            if request.mm_features:
                import base64
                features=[]
                for f in request.mm_features:
                    if f.modality!="image" or f.data is None:
                        raise ValueError("expected uncached image features")
                    rgb=f.data["rgb"].data
                    features.append((f.mm_position.offset,f.mm_position.length,
                                     f.mm_hash or f.identifier,
                                     base64.b64encode(rgb.numpy()).decode("ascii")))
                new.append((request.req_id, request.prompt_token_ids, options, features))
            else:
                new.append((request.req_id, request.prompt_token_ids, options))
            cursor[request.req_id] = request.num_computed_tokens
            page_updates.append((request.req_id, self._full_attention_blocks(request.block_ids), True))
        cached = schedule.scheduled_cached_reqs
        cursor.update(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
        for req_id, block_ids in zip(cached.req_ids, cached.new_block_ids, strict=True):
            if block_ids is not None:
                page_updates.append((req_id, self._full_attention_blocks(block_ids), req_id in cached.resumed_req_ids))
        requests = [(req_id, cursor[req_id], count) for req_id, count in schedule.num_scheduled_tokens.items()]
        if not requests and not schedule.finished_req_ids and not schedule.preempted_req_ids and not page_updates:
            return ModelRunnerOutput(req_ids=[], req_id_to_index={}, sampled_token_ids=[])
        encoder = self.prompt_encoder
        if new and encoder is not None:
            # The base list is immutable after publication. Commit only after the peer accepts the frame.
            encoder = copy(encoder)
            new = [(req_id, (tokens if req_id in namespaces else encoder.encode(tokens)), params, *media)
                   for req_id, tokens, params, *media in new]
        result = self._call("schedule", new=new, finished=list(schedule.finished_req_ids),
                            preempted=list(schedule.preempted_req_ids or ()), requests=requests, page_updates=page_updates,
                            **({"prefix_namespaces": namespaces} if namespaces else {}))
        self.prompt_encoder = encoder
        ids = [request[0] for request in requests]
        return ModelRunnerOutput(req_ids=ids, req_id_to_index={req_id: index for index, req_id in enumerate(ids)},
                                 sampled_token_ids=result["outputs"], logprobs=self._logprobs(result, len(ids)))

    @staticmethod
    def _logprobs(result, count):
        records = result.get("logprobs")
        if not records:
            return None
        width = max(len(record[0]) for record in records.values())
        token_ids = np.zeros((count, width), dtype=np.int32)
        values = np.full((count, width), -np.inf, dtype=np.float32)
        ranks = np.zeros(count, dtype=np.int32)
        for index, (ids, logprobs, rank) in records.items():
            row = int(index)
            token_ids[row, :len(ids)] = ids
            values[row, :len(ids)] = logprobs
            ranks[row] = rank
        return LogprobsLists(token_ids, values, ranks)

    @staticmethod
    def _full_attention_blocks(groups):
        if len(groups) != 1:
            raise ValueError("Inkling expects one vLLM block table for its full-attention visits")
        return groups[0]

    def shutdown(self):
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None
