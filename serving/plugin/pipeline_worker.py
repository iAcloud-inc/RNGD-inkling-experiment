from concurrent.futures import ThreadPoolExecutor
from vllm.v1.outputs import AsyncModelRunnerOutput
from furiosa_opt_vllm.inkling_runtime.worker import InklingWorker

class Frame(AsyncModelRunnerOutput):
    def __init__(self,work):self.work=work
    def get_output(self):return self.work.result()

class QueuedWorker(InklingWorker):
    _executor=None
    _frame=None
    def execute_model(self,scheduler_output):
        if self._executor is None:
            self._executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="sdk-queue")
        if self._frame is not None:raise RuntimeError("unclaimed Inkling frame")
        frame=Frame(self._executor.submit(super().execute_model,scheduler_output))
        if scheduler_output.total_num_scheduled_tokens==0:return frame
        self._frame=frame
        return None
    def sample_tokens(self,grammar_output=None):
        if grammar_output is not None:raise ValueError("structured decoding is not supported")
        if self._frame is None:raise RuntimeError("Inkling frame is missing")
        result,self._frame=self._frame,None
        return result
    def synchronize_device(self):
        if self._executor is None:return super().synchronize_device()
        return self._executor.submit(super().synchronize_device).result()
    def shutdown(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor=None
        return super().shutdown()
