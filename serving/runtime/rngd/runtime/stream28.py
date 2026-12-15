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

def eligible(r,m):
    if m.get("op")!="schedule" or m.get("new") or m.get("preempted") or m.get("finished") or m.get("page_updates") or len(m.get("requests",()))!=1:
        return None
    name,pos,width=m["requests"][0]
    q=r.requests.get(name)
    if (width!=1 or q is None or getattr(q,"limit59",0) or q.sampler is not None or q.state is None or pos!=q.state.position
            or pos<q.prompt_length or pos!=len(q.tokens)-1 or q.last_device_token is None
            or getattr(r,"reporting_requests",False)):return None
    return q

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
        q,at,result,t0,t1=pending.popleft()
        token=int(result.cpu().item())
        q.tokens[at]=token
        write(dict(outputs=[[token]]))
        if log:print(t0,t1,time.perf_counter_ns(),at-1,depth,file=log)
    try:
        while True:
            m=reader.next(timeout if pending else None)
            if m is None:
                if pending:flush_one()
                elif reader.eof:break
                continue
            q=eligible(runner,m)
            if pending and (q is None or q is not pending[-1][0]):
                while pending:flush_one()
            call=calls[m.pop("op")]
            if q is None:
                write(call(**m))
                continue

            at=len(q.tokens)
            stash=[]
            def defer(req,result):
                if req is not q or stash:raise RuntimeError("unexpected deferred token")
                stash.append(result)
                req.last_device_token=result
                req.tokens.append(None)
                return []
            t0=time.perf_counter_ns()
            runner.record_greedy=defer
            try:
                response=call(**m)
            finally:
                del runner.record_greedy
            if len(stash)!=1 or q.state.position!=at or response!={"outputs":[[]]}:
                raise RuntimeError("unexpected greedy dispatch")
            pending.append((q,at,stash[0],t0,time.perf_counter_ns()))
            if len(pending)==2:flush_one()
        return 0
    except Exception as exc:
        traceback.print_exc()
        while pending:flush_one()
        write(dict(error=str(exc)))
        return 1
    finally:
        if log:log.close()
