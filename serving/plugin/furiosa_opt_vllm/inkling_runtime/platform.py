from hashlib import sha256
import os

from vllm.platforms.interface import Platform, PlatformEnum


class InklingPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name = "cpu"
    device_type = "furiosa"
    device_control_env_var = "FURIOSA_VISIBLE_CHIPS"

    @classmethod
    def get_device_name(cls, device_id=0):
        return "rngd"

    def uses_host_device_handling(self):
        return True

    @classmethod
    def pre_register_and_update(cls, parser=None):
        from ..inkling import register

        register()

    @classmethod
    def check_and_update_config(cls, config):
        from vllm.v1.engine import detokenizer

        from ..inkling import ARCH

        if ARCH not in config.model_config.architectures:
            raise ValueError("this RNGD worker requires the Inkling-2 Loop checkpoint")
        parallel = config.parallel_config
        if parallel.world_size != 1 or parallel.data_parallel_size != 1:
            raise ValueError("each Inkling engine process owns a single RNGD card")
        if config.speculative_config or config.lora_config or config.kv_transfer_config:
            raise ValueError("Inkling does not expose speculation, LoRA or the generic vLLM KV connector")
        parallel.worker_cls = "furiosa_opt_vllm.inkling_runtime.worker.InklingWorker"
        parallel.distributed_executor_backend = "uni"
        config.scheduler_config.async_scheduling = False
        max_batch = int(os.environ.get("INKLING_MAX_PHYSICAL_BATCH","8"))
        if max_batch not in (2,4,6,8):
            raise ValueError("Set INKLING_MAX_PHYSICAL_BATCH to 2, 4, 6 or 8")
        limit=int(os.environ.get("INKLING_SERVE_BATCH","8"))
        if limit not in (1,2,4,6,8):
            raise ValueError("Expected a request limit of 1, 2, 4, 6 or 8")
        config.scheduler_config.max_num_seqs = min(config.scheduler_config.max_num_seqs,max_batch,limit)
        if config.model_config.max_model_len > 131072:
            raise ValueError("Limit Inkling prompt plus output to 131072 tokens")
        prefill_budget = int(os.environ.get("INKLING_MAX_PREFILL_WITH_DECODE", "0"))
        if prefill_budget < 0:
            raise ValueError("INKLING_MAX_PREFILL_WITH_DECODE must be zero or positive")
        if prefill_budget and config.scheduler_config.scheduler_cls is None:
            config.scheduler_config.scheduler_cls = "furiosa_opt_vllm.inkling_runtime.scheduler.InklingScheduler"
        # Native DecodeStream can replay Inkling's prompt when its byte-fallback
        # decoder starts generation with an incomplete UTF-8 sequence.
        detokenizer.USE_FAST_DETOKENIZER = False
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    @classmethod
    def update_block_size_for_backend(cls, config):
        config.cache_config.block_size = 256

    @classmethod
    def is_pin_memory_available(cls):
        return False

    @classmethod
    def validate_request(cls, processed_inputs, params):
        from vllm.sampling_params import SamplingParams

        if not isinstance(params, SamplingParams):
            raise ValueError("Inkling supports text generation")
        # vLLM 0.31 omits cache_salt from NewRequestData. The input processor
        # clones these parameters immediately after platform validation.
        from vllm.inputs.engine import split_enc_dec_input

        _, decoder = split_enc_dec_input(processed_inputs)
        if decoder.get("type")=="multimodal":
            # The SDK needs all RGB rows when binding a new request, including
            # placeholders that would otherwise be stripped as cached by vLLM.
            params.skip_reading_prefix_cache=True
        salt = decoder.get("cache_salt")
        extra = dict(params.extra_args or {})
        extra.pop("_inkling_prefix_namespace", None)
        if salt is not None:
            extra["_inkling_prefix_namespace"] = sha256(salt.encode("utf-8")).hexdigest()
        params.extra_args = extra or None
        if params.logprobs is not None and params.logprobs < 0:
            raise ValueError("Inkling output logprobs require a nonnegative top count")
        requested = getattr(params, "logprob_token_ids", None)
        if requested and any(not isinstance(i, int) or not 0 <= i < 200058 for i in requested):
            raise ValueError("requested Inkling logprob token IDs must be in [0, 200058)")
        if (params.prompt_logprobs is not None
                or params.structured_outputs or params.logit_bias or params.allowed_token_ids
                or params.bad_words or params.min_p or params.presence_penalty
                or params.frequency_penalty or params.repetition_penalty != 1):
            raise ValueError("Inkling supports temperature, top-k, top-p and output logprobs")
