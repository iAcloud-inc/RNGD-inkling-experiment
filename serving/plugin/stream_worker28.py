import os
from collections import deque
from concurrent.futures import Future
import json
from vllm.v1.outputs import ModelRunnerOutput,AsyncModelRunnerOutput
from furiosa_opt_vllm.inkling_runtime.worker import InklingWorker

class StreamFrame(AsyncModelRunnerOutput):
    def __init__(self,owner,ids):
        self.owner=owner
        self.ids=ids
        self.reply=Future()
    def get_output(self):
        while not self.reply.done():
            self.owner._receive()
        return self.reply.result()

class StreamWorker(InklingWorker):
    _frame=None
    def init_device(self):
        super().init_device()
        self._inflight=deque()
    def _receive(self):
        frame=self._inflight.popleft()
        try:
            data=self.channel.readline()
            if not data:raise RuntimeError("SDK closed with a pending schedule")
            res=json.loads(data)
            if "error" in res:raise RuntimeError(res["error"])
            ids=frame.ids
            if len(res["outputs"])!=len(ids):raise RuntimeError("wrong reply size")
            frame.reply.set_result(ModelRunnerOutput(req_ids=ids,req_id_to_index={rid:i for i,rid in enumerate(ids)},
                sampled_token_ids=res["outputs"],logprobs=self._logprobs(res,len(ids))))
        except Exception as exc:
            frame.reply.set_exception(exc)
            while self._inflight:self._inflight.popleft().reply.set_exception(exc)
            raise
    def _flush(self):
        while self._inflight:self._receive()
    def _call(self,op,**data):
        if op=="schedule" and data.get("new"):
            data["limits59"]=self.limits59
        return super()._call(op,**data)
    def execute_model(self,scheduler_output):
        self.limits59={x.req_id:x.sampling_params.max_tokens
                       for x in scheduler_output.scheduled_new_reqs
                       if x.sampling_params and (x.sampling_params.extra_args or {}).get("ink_burst59")==8}
        if self._frame is not None:raise RuntimeError("unclaimed sample")
        s=scheduler_output
        cached=s.scheduled_cached_reqs
        simple=(not s.scheduled_new_reqs and not s.finished_req_ids and not s.preempted_req_ids
            and len(cached.req_ids)==len(s.num_scheduled_tokens)==s.total_num_scheduled_tokens
            and (len(cached.req_ids)==1 or (os.getenv("INK_ASYNC_GROUP")=="1"
                 and str(len(cached.req_ids)) in os.getenv("INK_ASYNC_WIDTHS","2,4").split(",")))
            and not cached.resumed_req_ids and all(v is None for v in cached.new_block_ids)
            and all(s.num_scheduled_tokens.get(x)==1 for x in cached.req_ids))
        if simple:
            if len(self._inflight)>=2:self._receive()
            cursor=dict(zip(cached.req_ids,cached.num_computed_tokens,strict=True))
            ids=list(s.num_scheduled_tokens)
            msg=dict(op="schedule",new=[],finished=[],preempted=[],requests=[(x,cursor[x],1) for x in ids],page_updates=[])
            frame=StreamFrame(self,ids)
            self.channel.write(json.dumps(msg,separators=(",",":")).encode()+b"\n")
            self.channel.flush()
            self._inflight.append(frame)
        else:
            self._flush()
            frame=StreamFrame(self,[])
            frame.reply.set_result(super().execute_model(s))
        if s.total_num_scheduled_tokens==0:return frame
        self._frame=frame
        return None
    def sample_tokens(self,grammar_output=None):
        if grammar_output is not None:raise ValueError("structured decoding is not supported")
        result,self._frame=self._frame,None
        if result is None:raise RuntimeError("missing sample")
        return result
    def synchronize_device(self):
        self._flush()
        return super().synchronize_device()
    def shutdown(self):
        try:
            if hasattr(self,"_inflight"):self._flush()
        finally:
            super().shutdown()
