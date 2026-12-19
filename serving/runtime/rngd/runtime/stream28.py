import os,json,select,time,traceback
from collections import deque
from pathlib import Path

class Reader:
    def __init__(self,sock):
        self.sock=sock
        self.buf=bytearray()
        self.eof=False
    def next(self,timeout=None):
        deadline=None if timeout is None else time.monotonic()+timeout
        while True:
            pos=self.buf.find(b'\n')
            if pos>=0:
                line=self.buf[:pos];del self.buf[:pos+1]
                return json.loads(line)
            if self.eof:
                if self.buf:raise EOFError("partial SDK frame")
                return None
            if deadline is not None and not select.select([self.sock],[],[],max(0.,deadline-time.monotonic()))[0]:return None
            chunk=self.sock.recv(262144)
            if not chunk:self.eof=True
            self.buf.extend(chunk)

def _widths():
    if os.getenv("INK_ASYNC_GROUP")!="1":return ()
    return tuple(int(x) for x in os.getenv("INK_ASYNC_WIDTHS","2,4").split(",") if x)

def eligible(r,m):
    requests=m.get("requests",())
    if (m.get("op")!="schedule" or m.get("new") or m.get("preempted") or m.get("finished")
            or m.get("page_updates") or getattr(r,"reporting_requests",False)):return ()
    if len(requests)!=1 and len(requests) not in _widths():return ()
    batch=None
    group=[]
    kinds=set()
    plain=False
    for lane,(name,pos,width) in enumerate(requests):
        q=r.requests.get(name)
        if q is not None and q.sampler is not None:
            if os.getenv("INK_ASYNC_SAMPLED","1")!="1":return ()
            from device_sampling import GroupSampler
            kinds.add(GroupSampler.kind(q.sampler))
            if (None in kinds or len(kinds)>1 or plain or not getattr(r,"sample_batch",False)
                    or (len(requests)>1 and len(requests) not in getattr(r,"sampled_ready",()))):return ()
        elif kinds:return ()
        else:plain=True
        if (width!=1 or q is None or getattr(q,"limit59",0) or q.state is None
                or pos!=q.state.position or pos<q.prompt_length or pos!=len(q.tokens)-1):return ()
        if len(requests)==1:
            return (q,) if q.last_device_token is not None else ()
        if not r.engine.retain_decode_batch:return ()
        if lane==0:batch=q.state.decode_batch
        if (batch is None or q.state.decode_batch is not batch or q.state.decode_lane!=lane
                or batch.conv.shape[2]!=len(requests) or batch.last_device_ids is None
                or r.workspace_retry_at.get(len(requests),0)>r.schedule_index):return ()
        group.append(q)
    return tuple(group)

_COPY_FAIL=[]
_CHECKS=[0]
_SIDE=[]
def _host_copy(result,device):
    readback=os.getenv("INK_READBACK","")
    if readback not in ("","event"):raise ValueError("INK_READBACK must be empty or event")
    if readback=="event":
        from furiosa.torch import Event
        ev=Event(device)
        ev.record()
        return ("event",ev,device)
    if os.getenv("INK_ASYNC_COPY")!="1" or _COPY_FAIL:return None
    try:
        import torch
        from furiosa.torch import Event
        host=torch.empty(tuple(result.shape),dtype=result.dtype)
        host.copy_(result,non_blocking=True)
        ev=Event(device)
        ev.record()
        return host,ev
    except Exception as exc:
        _COPY_FAIL.append(repr(exc)[:300])
        print("INK_ASYNC_COPY disabled",_COPY_FAIL[0],flush=True)
        return None

def serve(sock,runner,calls):
    reader=Reader(sock)
    pending=deque()
    timeout=float(os.getenv("INK_PIPE_WAIT_US","1250"))/1e6
    log=None
    if os.getenv("INK_CAPTURE_TIMES")=="1":
        path=Path(__file__).resolve().parents[3]/'runs'/f'pipeline-{os.getpid()}'
        log=path.open("x",buffering=1)
    def write(data):
        sock.sendall(json.dumps(data,separators=(",",":")).encode()+b"\n")
    def flush_one():
        depth=len(pending)
        group,places,result,t0,t1,staged=pending.popleft()
        if staged is not None and staged[0]=="event":
            # Step N completed when its event completes; read on a side stream so the copy
            # does not queue behind step N+1 on the submission stream.
            import furiosa.torch as ft
            staged[1].synchronize()
            if not _SIDE:_SIDE.append(ft.Stream(staged[2]))
            previous=ft.set_stream(_SIDE[0])
            try:values=[int(v) for v in result.cpu().reshape(-1).tolist()]
            finally:ft.set_stream(previous)
        elif staged is not None:
            staged[1].synchronize()
            values=[int(v) for v in staged[0].reshape(-1).tolist()]
            if os.getenv("INK_ASYNC_COPY_CHECK")=="1" and _CHECKS[0]<int(os.getenv("INK_ASYNC_COPY_CHECKS","400")):
                _CHECKS[0]+=1
                exact=[int(v) for v in result.cpu().reshape(-1).tolist()]
                if exact!=values:raise RuntimeError(f"async copy mismatch {values} {exact}")
        else:
            values=[int(v) for v in result.cpu().reshape(-1).tolist()]
        if any(q.sampler is not None for q in group) and any(not 0<=v<200058 for v in values):
            raise RuntimeError("sampler returned an ID outside the text vocabulary")
        for q,at,value in zip(group,places,values,strict=True):
            q.tokens[at]=value
        if len(group)>1:
            batch=group[0].state.decode_batch
            if batch is not None and batch.last_device_ids is result:batch.last_ids=values
        write(dict(outputs=[[v] for v in values]))
        if log:print(t0,t1,time.perf_counter_ns(),places[0]-1,depth,len(group),file=log)
    try:
        while True:
            m=reader.next(timeout if pending else None)
            if m is None:
                if pending:flush_one()
                elif reader.eof:break
                continue
            group=eligible(runner,m)
            if pending and tuple(map(id,group))!=tuple(map(id,pending[-1][0])):
                while pending:flush_one()
            call=calls[m.pop("op")]
            if not group:
                write(call(**m))
                continue
            places=[len(q.tokens) for q in group]
            t0=time.perf_counter_ns()
            for q in group:q.defer_greedy=True
            try:
                response=call(**m)
            finally:
                for q in group:q.defer_greedy=False
            if (any(len(q.tokens)!=at+1 or q.tokens[at] is not None or q.state.position!=at
                    for q,at in zip(group,places)) or response!={"outputs":[[] for q in group]}):
                raise RuntimeError("unexpected greedy dispatch")
            result=group[0].last_device_token if len(group)==1 else group[0].state.decode_batch.last_device_ids
            if result is None:raise RuntimeError("missing device tokens")
            staged=_host_copy(result,runner.engine.device) if len(group)>1 or os.getenv("INK_READBACK")=="event" else None
            pending.append((group,places,result,t0,time.perf_counter_ns(),staged))
            if len(pending)==2:flush_one()
        return 0
    except Exception as exc:
        traceback.print_exc()
        while pending:flush_one()
        write(dict(error=str(exc)))
        return 1
    finally:
        if log:log.close()
