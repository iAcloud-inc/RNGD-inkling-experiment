import asyncio,json,time,uuid,hashlib,msgspec
from aiohttp import web,ClientError,ClientTimeout

class Upstream(Exception):
    def __init__(self,status=502):
        self.status=status if status in (400,413,422,429,503,504)else 502
        super().__init__(self.status)

def prepare_validated(payload,minimum,completion_key,index,known):
    """Called only with the validated, tenant-scoped output of gateway.parse."""

    prompts=payload.get('prompt')
    if not (payload.get('n',1)==1 and payload.get('temperature')==0
            and payload.get('logprobs') is None and payload.get('max_tokens') is not None
            and not (payload.get('stream_options')or {}).get('continuous_usage_stats')
            and isinstance(prompts,list)and 2<=len(prompts)<=4):return
    text=all(isinstance(x,str) and x for x in prompts)
    if text:
        if minimum>1:
            if index is None:return
            ids=index.ids(payload,False)
            if not ids or any(len(x)<minimum for x in ids):return
    elif not(payload.get('add_special_tokens')is False and all(isinstance(x,list) and len(x)>=minimum for x in prompts)):return
    chunks=[]
    namespace=hashlib.sha256(payload['cache_salt'].encode()).hexdigest()
    active=iter(known)
    for j,x in enumerate(prompts):
        one=dict(payload,prompt=[x])
        if text:keys=[known[j]]if len(known)==len(prompts)else []
        else:keys=[next(active)]if len(x)>=256 else []
        plan=1,False,completion_key(namespace,[x]),keys
        chunks.append((msgspec.json.encode(one),plan))
    return bool(payload.get('stream')),(payload.get('stream_options')or {}).get('include_usage',False),chunks

def allocate(g,parts,cap=None):
    import route63
    if g.draining:return
    elastic=g.elastic
    peers=[p for p in g.peers if p.ok and not p.waiting and max(p.running,p.active)<p.capacity-p.reserved and (p is not g.owner or not g.vision.active)]
    free=[p for p in peers if not p.active and not p.running]
    if len(free)>=len(parts):peers=free
    elif not elastic:return
    elif elastic==2 and any(max(p.running,p.active)+len(parts)<=p.capacity-p.reserved for p in peers):return
    if len(peers)<len(parts):return


    ranked=[]
    for j,(_,(_,_,key,keys)) in enumerate(parts):
        for p in peers:
            hit=max((v for group in keys for k,v in group.items()if k in p.resident),default=0)
            repeat=key in p.known and time.monotonic()-p.known[key]<90
            ranked.append((route63.rank(p,hit,repeat),j,p,hit,not repeat))
    result={};used=set()
    for priority,j,p,h,miss in sorted(ranked,key=lambda r:(r[0],r[1])):
        port=p.port
        if j in result or port in used:continue
        result[j]=p;used.add(port)
        route63.record(g.count,cap,priority)
        g.count['resident'if h else 'load' if miss else 'affinity']+=1
        p.active+=1;p.calls+=1;p.recent=time.monotonic();g.count['routes']+=1
    g.count['distributed_requests']+=1
    return [result[j]for j in range(len(parts))]

def usage(rows):
    if any(not isinstance(x,dict)for x in rows):raise Upstream()
    keys=('prompt_tokens','completion_tokens','total_tokens')
    total={k:sum(x[k] for x in rows) for k in keys}
    if total['total_tokens']!=total['prompt_tokens']+total['completion_tokens']:raise Upstream()
    for group in ('prompt_tokens_details','completion_tokens_details'):
        if all(isinstance(x.get(group),dict)for x in rows):
            names=set.intersection(*(set(x[group])for x in rows))
            total[group]={k:sum(x[group][k]for x in rows)for k in names if all(type(x[group][k])is int for x in rows)}
    return total

async def combine(g,req,setting,peers,err,queued):
    stream,want_usage,parts=setting
    q=asyncio.Queue(maxsize=32)
    started=time.monotonic()
    g.latency['admission'].observe(started-queued)
    common=dict(id='cmpl-'+uuid.uuid4().hex,object='text_completion',created=int(time.time()),model='inkling-rngd')
    response=None
    held=set(range(len(parts)))
    async def release(i,success=False):
        async with g.cv:
            if i in held:
                held.remove(i)
                p=peers[i]
                if success:p.finished(1)
                p.active-=1
                g.cv.notify_all()
    async def read(i,p,data,key):
        fields=None
        finished=False
        try:
            async with g.http.post(p.address+'/v1/completions',data=data,headers={'Content-Type':'application/json'},
                    read_bufsize=2<<20,timeout=req.get('ink_response_timeout',g.http.timeout),allow_redirects=False) as r:
                if r.status!=200:raise Upstream(r.status)
                if stream:
                    if r.content_type!='text/event-stream':raise Upstream()
                    done=False
                    async for raw in r.content:
                        if not raw.startswith(b'data:'):continue
                        part=raw[5:].strip()
                        if part==b'[DONE]':done=True;break
                        item=json.loads(part)
                        if 'error'in item:raise Upstream()
                        fields=item.get('usage')or fields
                        for choice in item['choices']:
                            if choice['index']!=0 or finished:raise Upstream()
                            if choice.get('finish_reason')is not None:finished=True
                            choice['index']=i
                            await q.put((i,'part',choice))
                    if not done or not finished or (want_usage and fields is None):raise Upstream()
                    await q.put((i,'done',fields))
                else:
                    item=await r.json()
                    if 'error'in item or len(item['choices'])!=1:raise Upstream()
                    choice=item['choices'][0]
                    if choice['index']!=0 or choice.get('finish_reason')is None:raise Upstream()
                    choice['index']=i
                    await q.put((i,'json',(choice,item['usage'])))
                p.learn(key);p.resident=p.read_index()
            await release(i,True)
        except asyncio.CancelledError:raise
        except Exception as exc:
            code=exc.status if isinstance(exc,Upstream)else 502
            if code>=500:p.ok=False
            await q.put((i,'error',code))
    tasks=[asyncio.create_task(read(i,p,raw,plan[2]))for i,(p,(raw,plan))in enumerate(zip(peers,parts,strict=True))]
    b=len(tasks);remaining=b
    result=[None]*b;totals=[None]*b
    async def send(data):
        await response.write(b'data: '+json.dumps(data,ensure_ascii=False,separators=(',',':')).encode()+b'\n\n')
    first=True
    try:
        while remaining:
            i,kind,data=await q.get()
            if kind=='error':raise Upstream(data)
            if first:
                g.latency['upstream_first_byte'].observe(time.monotonic()-started)
                g.count['first_byte_observations']+=1
                g.count['first_byte_micros']+=int((time.monotonic()-started)*1e6)
                first=False
            if kind=='part':
                if response is None:
                    response=web.StreamResponse(headers={'Content-Type':'text/event-stream; charset=utf-8','Cache-Control':'no-cache'})
                    await response.prepare(req)
                await send(dict(common,choices=[data]))
                continue
            remaining-=1
            if kind=='json':result[i],totals[i]=data
            else:totals[i]=data
        if stream:
            if want_usage:await send(dict(common,choices=[],usage=usage(totals)))
            await response.write(b'data: [DONE]\n\n')
            await response.write_eof()
        else:response=web.json_response(dict(common,choices=result,usage=usage(totals)))
        g.count['successful_sequences']+=b;g.count['status_200']+=1
        g.latency['response'].observe(time.monotonic()-queued)
        return response
    except asyncio.CancelledError:
        g.count['cancellations']+=1
        raise
    except (Upstream,ValueError,KeyError,ConnectionError,ClientError,TypeError,asyncio.TimeoutError)as exc:
        g.count['distributed_failures']+=1;g.count['upstream_errors']+=1
        status=exc.status if isinstance(exc,Upstream)else 502
        if response is None or not response.prepared:return err(status,'one or more model requests failed')
        if req.transport:req.transport.close()
        return response
    finally:
        for task in tasks:task.cancel()
        try:await asyncio.gather(*tasks,return_exceptions=True)
        finally:
            async with g.cv:
                for i in held:peers[i].active-=1
                g.cv.notify_all()
