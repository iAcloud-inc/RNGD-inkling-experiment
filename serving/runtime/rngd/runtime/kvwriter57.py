import os,threading,time,logging
from concurrent.futures import ThreadPoolExecutor
from safetensors.torch import save
import torch
log=logging.getLogger('inkling.host_cache')

def host(t):
    out=t.detach()
    return out.cpu().contiguous() if out.device.type!='cpu' else out.contiguous().clone()

def write(tgt,parts,finish):
    started=time.monotonic()
    for key,chunk in parts:
        tgt.put(key,chunk)
    if finish:
        tgt.put(*finish)
    return time.monotonic()-started

class Sink:
    def __init__(self):
        self.writer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='inkling_snapshot_io')
        self.slots=threading.BoundedSemaphore(2)
    def close(self):
        self.writer.shutdown(wait=True)
    def done(self,f):
        try:
            f.result()
        except Exception as exc:
            log.warning('Skipped remote snapshot (%s)',type(exc).__name__)
        finally:
            self.slots.release()
    def submit(self,tgt,parts,finish,defer):
        self.slots.acquire()
        try:f=self.writer.submit(write,tgt,parts,finish)
        except BaseException:
            self.slots.release()
            raise
        f.add_done_callback(self.done)
        if not defer:f.result()
    def put(self,cache,prefix,groups,found,states,tail,mode):
        t=time.monotonic()
        jobs=[]
        for i,slots in enumerate(groups):
            if found[i+1]==1:continue
            fields={f"{slot}.{idx}":host(tensor) for slot,visit in states(slots) for idx,tensor in enumerate(visit)}
            job=(cache.group_key(prefix,i),fields)
            if mode==5:
                if jobs:
                    jobs.pop().result()
                jobs.append(self.writer.submit(cache.put,*job))
            else:jobs.append(job)
        checkpoint=None if found[0]==1 else (cache.snapshot_key(prefix),tail(host))
        if mode==5:
            if jobs:jobs.pop().result()
            if checkpoint:cache.put(*checkpoint)
        else:self.submit(cache,jobs,checkpoint,mode>=7)
        if os.getenv('INK_MC_PROFILE')=='1':
            print('MC57_TAIL',mode,len(groups),int(mode>=7),round(time.monotonic()-t,5),flush=True)
