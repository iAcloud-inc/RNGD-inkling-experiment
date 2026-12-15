from schedfair57 import ServingScheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
class QueuedScheduler(ServingScheduler,AsyncScheduler):
    """Preserve serving admission and vLLM's output-placeholder accounting."""
