import os
from furiosa_opt_vllm.inkling_runtime.platform import InklingPlatform
class QueuedPlatform(InklingPlatform):
    @classmethod
    def check_and_update_config(cls,config):
        super().check_and_update_config(config)
        config.scheduler_config.async_scheduling=True
        config.scheduler_config.scheduler_cls="pipeline_scheduler.QueuedScheduler"
        config.parallel_config.worker_cls=("stream_worker28.StreamWorker" if os.getenv("INK_PIPE28")=="1" else "pipeline_worker.QueuedWorker")

        if os.getenv('INK_ENABLE_VISION')=='1':
            from vllm.renderers.registry import RENDERER_REGISTRY
            RENDERER_REGISTRY.register('hf','vision_renderer61','RNGDVisionRenderer')
