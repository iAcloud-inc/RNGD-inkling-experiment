from concurrent.futures import ThreadPoolExecutor
import os,time
import mcread57
from safetensors.torch import save

def contiguous_runs(indexed,limit):
    run=[]
    for item in indexed:
        if run and (len(run)>=limit or run[-1][1]+1!=item[1]):
            yield run;run=[]
        run.append(item)
    if run:yield run

def gather_pages(operator,slots,run):
    start=run[0][1];end=start+len(run)
    assert [v for _,v in run]==list(range(start,end))


    result={}
    for slot in slots:
        slab=operator._slabs[slot]
        for name,tensor in ((f'k{slot}',slab.keys),(f'v{slot}',slab.values)):
            result[name]=tensor[start:end].detach().cpu().contiguous()
    return [k for k,_ in run],result

def publish_run(cache,keys,rows):
    t=time.monotonic()
    payload=[save({k:v[i]for k,v in rows.items()})for i in range(len(keys))]
    serialized=time.monotonic()
    try:
        status=cache.store.put_batch(keys,payload,cache.replica)
    except (TypeError,AttributeError,RuntimeError):
        status=-1
    if status:
        for key,raw,seen in zip(keys,payload,mcread57.probe(cache.store,keys),strict=True):
            if seen==1:continue
            code=cache.store.put(key,raw,cache.replica)
            if code and cache.store.is_exist(key)!=1:raise RuntimeError(f'Mooncake page publication failed: {code}')
    return serialized-t,time.monotonic()-serialized,int(bool(status))
def publish(cache,operator,slots,missing):
    chunk=int(os.getenv('INK_MC_BATCH','8'))
    if chunk<1 or chunk>12:raise ValueError('invalid KV transfer group')
    stats=[];started=time.monotonic();read=0
    runs=contiguous_runs(missing,chunk)
    pending=None
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='kv_writer')as writer:
        for run in runs:
            t=time.monotonic()
            keys,values=gather_pages(operator,slots,run)
            read+=time.monotonic()-t
            if pending is not None:stats.append(pending.result())
            pending=writer.submit(publish_run,cache,keys,values)
        if pending is not None:stats.append(pending.result())
    if stats and os.getenv('INK_MC_PROFILE')=='1':
        print('MC57_PUBLISH',len(missing),len(stats),sum(x[2]for x in stats),*[round(x,5)for x in (time.monotonic()-started,read,sum(x[0]for x in stats),sum(x[1]for x in stats))],flush=True)
