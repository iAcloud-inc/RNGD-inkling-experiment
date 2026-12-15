"""Limit aggregate prefill work in a step that also services streaming requests."""

import os
from itertools import chain

from vllm.v1.core.sched.scheduler import Scheduler


class InklingScheduler(Scheduler):
    def add_request(self, request):
        idle = not self.requests
        delay = int(os.getenv("INKLING_IDLE_COLLECT_US", "0"))
        if not 0 <= delay <= 10000:
            raise ValueError("INKLING_IDLE_COLLECT_US must be in [0, 10000]")
        super().add_request(request)
        if idle and delay and self.scheduler_config.max_num_seqs > 1:
            # Sleep only before the first scheduling pass of a new idle cohort.
            # EngineCore drains requests received by the input thread before stepping.
            import time
            time.sleep(delay / 1000000)

    def schedule(self, throttle_prefills=False):
        limit = int(os.environ["INKLING_MAX_PREFILL_WITH_DECODE"])
        decoding = sum(request.num_output_tokens > 0 and request.num_computed_tokens >= request.num_prompt_tokens
                       for request in self.running)
        if decoding == 0 or not self.has_long_prefill():
            return super().schedule(throttle_prefills=throttle_prefills)
        budget = self.max_num_scheduled_tokens
        self.max_num_scheduled_tokens = min(budget, decoding + limit)
        original_cap = self.scheduler_config.long_prefill_token_threshold
        try:
            interval = int(os.environ.get("INKLING_MIXED_PREFILL_INTERVAL", "1"))
            if interval < 1:
                raise ValueError("INKLING_MIXED_PREFILL_INTERVAL must be positive")
            if interval > 1:
                # The upstream scheduler advances current_step before choosing its next tokens.
                throttle_prefills |= (self.current_step + 1) % interval != 0
            if original_cap > 0:
                running, waiting = self.get_request_counts()
                prefilling = max(1, running + waiting - decoding)
                remaining = max(0, self.max_num_scheduled_tokens - decoding)
                share = max(1, remaining // prefilling)
                tile = max(1, int(os.environ.get("INKLING_PREFILL_WIDTH", "1")))
                if share >= tile:
                    share -= share % tile
                self.scheduler_config.long_prefill_token_threshold = min(original_cap, share)
            return super().schedule(throttle_prefills=throttle_prefills)
        finally:
            self.scheduler_config.long_prefill_token_threshold = original_cap
            self.max_num_scheduled_tokens = budget

    def has_long_prefill(self):
        if any(request.num_tokens - request.num_computed_tokens > 8 for request in self.running):
            return True
        cache = self.kv_cache_manager
        for request in chain(self.kv_holding_waiting, self.waiting):
            computed = request.num_computed_tokens
            if request.num_tokens - computed <= 8:
                continue
            if not computed and cache.prefix_cache_lookup_enabled(request):
                _, computed, _ = cache.coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
            if request.num_tokens - computed > 8:
                return True
        return False
