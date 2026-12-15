import msgspec,route63
import native_request60 as native
import hmac,stat,os,secrets,signal
import argparse,asyncio,contextlib,json,math,re,time,hashlib,sys
from collections import Counter,OrderedDict
from dataclasses import dataclass,field
from pathlib import Path
from aiohttp import ClientError,ClientSession,ClientTimeout,web
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME/'runtime/rngd/runtime'))
import rings_index
MODEL='inkling-rngd'
def digest(a):return hashlib.sha256(a).hexdigest()
def err(code,message):
    h={'Retry-After':'1'} if code in (429,503) else {}
    return web.json_response({'error':{'message':message,'code':code,'type':'router_error'}},status=code,headers=h)

class Durations:
    limits=(.01,.025,.05,.1,.25,.5,1,2,5,10,20,45,90,180,360,600)
    def __init__(self):
        self.buckets=[0]*len(self.limits)
        self.total=0.
        self.count=0
    def observe(self,seconds):
        self.total+=seconds;self.count+=1
        for j,x in enumerate(self.limits):
            if seconds<=x:self.buckets[j]+=1
    def report(self,name):
        yield f'# TYPE {name} histogram'
        for bound,count in zip(self.limits,self.buckets):
            yield f'{name}_bucket{{le="{bound}"}} {count}'
        yield f'{name}_bucket{{le="+Inf"}} {self.count}'
        yield f'{name}_count {self.count}'
        yield f'{name}_sum {self.total:.9f}'

@dataclass
class Peer:
    port:int
    capacity:int=4
    reserved:int=0
    ok:bool=False
    running:int=0
    waiting:int=0
    pressure:float=0
    active:int=0
    calls:int=0
    image_calls:int=0
    image_capable:bool=False
    recent:float=0
    resident:frozenset=field(default_factory=frozenset)
    known:OrderedDict=field(default_factory=OrderedDict)
    epoch:int=0
    draining:bool=False
    completed:float=0
    vllm:dict=field(default_factory=dict)
    rate59:float=0.
    prev59:tuple=()
    def throughput59(self,now):
        tokens=self.vllm.get('generation_tokens_total')
        last=self.prev59
        self.prev59=(now,tokens,self.running) if tokens is not None else ()
        if not self.prev59 or not last or tokens<last[1] or now-last[0]>10:
            self.rate59=0.
            return
        if self.running==last[2] and self.running>0 and now-last[0]>=.1:
            rate=(tokens-last[1])/(now-last[0])/self.running
            if rate>0:self.rate59=rate if not self.rate59 else .75*self.rate59+.25*rate
    def finished(self,n):


        if self.active==n:
            self.completed=time.monotonic()
            self.running=0;self.waiting=0
    @property
    def address(self):return f'http://127.0.0.1:{self.port}'
    def learn(self,key):
        if not key:return
        self.known[key]=time.monotonic();self.known.move_to_end(key)
        while len(self.known)>self.capacity:self.known.popitem(last=False)
    def detail(self):
        return dict(port=self.port,ready=self.ok,draining=self.draining,live=self.active,running=self.running,waiting=self.waiting,kv=self.pressure,routes=self.calls,image_routes=self.image_calls,image_capable=int(self.image_capable and self.ok),states=len(self.resident),decode_tps_per_request=round(self.rate59,3))
    def read_index(self):
        p=HOME/'work'/f'http-{self.port}.json'
        try:
            pid=int(json.loads(p.read_bytes())['pid'])
            if self.epoch!=pid:
                self.known.clear();self.epoch=pid
            if Path('/proc',str(pid)).exists():
                return rings_index.read(HOME/'work'/f'rings-{self.port}-{pid}.idx')
        except (KeyError,ValueError,OSError):pass
        return frozenset()
SERVE_COUNTERS=('prompt_tokens_total','generation_tokens_total','prefix_cache_queries_total','prefix_cache_hits_total',
    'time_to_first_token_seconds_count','time_to_first_token_seconds_sum','e2e_request_latency_seconds_sum','e2e_request_latency_seconds_count')
def signals(text,observed=None):
    metrics={'num_requests_running':0.,'num_requests_waiting':0.,'kv_cache_usage_perc':0.}
    if observed is not None:observed.clear()
    for line in text.splitlines():
        if not line.startswith('vllm:'):continue
        name=line[5:].split('{')[0].split(' ')[0]
        if name in metrics:
            v=float(line.split()[-1])
            if math.isfinite(v):metrics[name]+=v
        elif observed is not None and name in SERVE_COUNTERS:
            v=float(line.split()[-1])
            if math.isfinite(v) and v>=0:observed[name]=observed.get(name,0)+v
    return int(metrics['num_requests_running']),int(metrics['num_requests_waiting']),min(1.,max(0.,metrics['kv_cache_usage_perc']))
def completion_key(namespace,signature):
    return digest(msgspec.json.encode([MODEL,namespace,False,signature]))
def info(payload,chat):
    """Return capacity cost, media flag, short-lived affinity key, and true sealed-state keys."""
    if not isinstance(payload,dict):raise ValueError('expected an object')
    if payload.get('model')!=MODEL:raise ValueError('unknown model')
    if type(payload.get('stream',False)) is not bool:raise ValueError('invalid stream')


    blocked={'prompt_embeds','cache_salt_override','kv_transfer_params','multi_modal_data','mm_processor_kwargs','chat_template','prompt_token_ids','prompt_logprobs_override'}
    if blocked.intersection(payload):raise ValueError('unsupported option')
    n=payload.get('n',1)
    if type(n)is not int or n<1:raise ValueError('invalid n')
    salt=payload.get('cache_salt')
    if salt is not None and (not isinstance(salt,str) or not 1<=len(salt.encode())<=1024):raise ValueError('invalid cache_salt')
    namespace=digest(salt.encode()) if salt is not None else None
    media=False;rows=[]
    if chat:
        chatlog=payload.get('messages')
        if not isinstance(chatlog,list)or not chatlog:raise ValueError('empty messages')
        for message in chatlog:
            if not isinstance(message,dict):raise ValueError('invalid message')
            if not isinstance(message.get('content'),(str,list)):raise ValueError('invalid content')
            for item in message['content'] if isinstance(message['content'],list) else []:
                if not isinstance(item,dict):raise ValueError('invalid chat part')
                if item.get('type')=='text' and isinstance(item.get('text'),str):continue
                if item.get('type')!='image_url' or media or n!=1 or not isinstance(item.get('image_url'),dict):raise ValueError('expected one inline image')
                url=item['image_url'].get('url')
                if not isinstance(url,str) or not url.startswith(('data:image/png;base64,','data:image/jpeg;base64,')):raise ValueError('invalid image')
                media=True
                image_key=digest(url.encode("utf-8"))
        signature=chatlog;batch=1
    else:
        prompt=payload.get('prompt')
        if isinstance(prompt,str):signature=prompt;batch=1
        elif isinstance(prompt,list) and prompt:
            batch=len(prompt) if isinstance(prompt[0],(list,str)) else 1
            if batch*n>4:raise ValueError('at most four sequences per request')
            signature=prompt
            if type(prompt[0])is int or isinstance(prompt[0],list):
                rows=prompt if isinstance(prompt[0],list)else[prompt]
                if any(not isinstance(row,list) or not row or len(row)>131072 or any(type(t)is not int or not 0<=t<200058 for t in row) for row in rows):
                    raise ValueError('invalid token sequence')
            elif not all(isinstance(x,str)for x in prompt):raise ValueError('mixed prompt')
        else:raise ValueError('invalid prompt')
    if batch*n>4:raise ValueError('at most four sequences per request')
    keys=[rings_index.positions(namespace,v) for v in rows if len(v)>=256 and payload.get('add_special_tokens')is False]

    if media:key=digest(('image62:'+(namespace or '')+':'+image_key).encode())
    elif chat:key=digest(json.dumps([MODEL,namespace,chat,signature],ensure_ascii=False,separators=(',',':'),sort_keys=True).encode())
    else:key=completion_key(namespace,signature)
    return batch*n,media,key,keys
_DONE_ENDINGS=tuple(b'\ndata:'+space+b'[DONE]'+ending for space in (b'',b' ')for ending in (b'\n\n',b'\r\n\r\n'))
def response_timeout(payload):



    tokens=0 if payload.get('stream') else (payload.get('max_tokens') or 131071)
    return ClientTimeout(total=None,sock_connect=4,sock_read=600+(tokens+11)//12)
def event_tail(tail,part):


    return (tail+part[-32:])[-32:]
class Router:
    def __init__(self,ports,vision=None,max_pending=48,wait=10,expose=False,probe=2,*,owner=None,clients=None,metrics_port=None,minimum_pool=0,reserve_vision=False,vision_pool=False):
        if len(set(ports))!=len(ports) or not ports or not all(0<p<=65535 for p in ports):raise ValueError('invalid peers')
        if vision is not None and (vision in ports or not 0<vision<65536):raise ValueError('invalid vision port')
        if max_pending<1 or wait<=0 or probe<=0:raise ValueError('invalid limits')
        if vision_pool and (vision or owner or reserve_vision):raise ValueError('ambiguous vision routing')
        self.vision_pool=vision_pool
        self.peers=[Peer(p) for p in ports]
        self.vision=Peer(vision) if vision else None
        self.cv=asyncio.Condition();self.pending=0;self.limit=max_pending;self.wait=wait;self.probe_seconds=probe
        self.count=Counter();self.expose=expose
        self.owner=next((p for p in self.peers if p.port==owner),None)
        if owner and (not self.owner or not self.vision):raise ValueError('unknown vision engine')
        if reserve_vision:
            if not self.owner or not self.vision or len(self.peers)<2:
                raise ValueError('reserving one slot requires a shared vision endpoint and a second text worker')
            self.owner.reserved=1
        self.reserve_vision=bool(reserve_vision)
        self.clients=clients
        self.metrics_port=metrics_port;self.minimum_pool=minimum_pool
        self.mc={}
        self.stores=int(os.environ.get("INK_MC_CHILDREN","0"))
        self.mounted_generation=None
        self.index=None
        self.index_slots=asyncio.Semaphore(4)
        self.draining=False
        self.elastic=1
        self.parallel_min=int(os.getenv('INK_PARALLEL_PROMPT_MIN','0'))
        if self.parallel_min not in range(131073):raise ValueError('invalid prompt distribution threshold')
        self.drain_root=Path(os.environ["INK_DRAIN_DIR"]) if os.environ.get('INK_DRAIN_DIR')else None
        self.latency={k:Durations()for k in ('admission','upstream_first_byte','response')}
        self.busy=0
        self.order=OrderedDict()
        self.started=time.monotonic()
        self.created=int(time.time())
    def tenant(self,r):
        if not self.clients:return b'test'
        values=r.headers.getall('Authorization',[])
        if len(values)!=1 or not values[0].startswith('Bearer '):return None
        key=hashlib.sha256(values[0][7:].encode()).digest()
        return self.clients.get(key)
    async def check_store(self):
        if not self.metrics_port:return
        try:
            url=f'http://127.0.0.1:{self.metrics_port}/metrics'
            async with self.http.get(url,timeout=ClientTimeout(total=2),allow_redirects=False) as res:
                if res.status!=200:raise ValueError('metrics')
                allow={'master_client_liveness_active_clients','master_client_liveness_suspected_clients','master_client_liveness_offline_clients','master_allocated_bytes','master_total_capacity_bytes','master_evicted_key_count','master_evicted_size_bytes','master_put_failures_total','master_get_failures_total','master_evicted_key_count_mem','master_mount_segment_failures_total','master_successful_evictions_mem','mem_cache_hit_bytes_total','master_successful_evictions_total'}
                values={}
                for line in (await res.text()).splitlines():
                    if not line.startswith(('master_','mem_cache_hit_')):continue
                    cols=line.split()
                    if len(cols)==2 and cols[0] in allow and math.isfinite(float(cols[1])):values[cols[0]]=int(float(cols[1]))
                self.mc=values
                self.mounted_generation=self.storage_workers()
        except (asyncio.TimeoutError,ClientError,ValueError,OSError):self.mc={}
    @property
    def all(self):return self.peers+([self.vision] if self.vision else [])
    async def check(self,p):
        sampled=time.monotonic()
        try:
            if self.drain_root:
                mark=self.drain_root/f'drain-{p.port}'
                p.draining=mark.is_file()
                if p.draining:
                    p.ok=False
                    p.resident=frozenset()
                    p.known.clear()
                    return
            opts={'timeout':ClientTimeout(total=3),'allow_redirects':False}
            async with self.http.get(p.address+'/health',**opts) as res:
                if res.status!=200:raise ValueError('health')
                p.image_capable=res.headers.get('X-Inkling-Vision')=='62'
            if p!=self.vision:
                async with self.http.get(p.address+'/v1/models',**opts)as res:
                    if res.status!=200 or MODEL not in {m['id']for m in (await res.json())['data']}:raise ValueError('wrong model')
                async with self.http.get(p.address+'/metrics',**opts)as res:
                    p.vllm={}
                    running,waiting,p.pressure=signals(await res.text(),p.vllm) if res.status==200 else (0,0,0.)
                    if sampled>=p.completed:
                        p.running,p.waiting=running,waiting
                p.throughput59(sampled)
                p.resident=p.read_index()
            p.ok=True
        except (asyncio.TimeoutError,ClientError,KeyError,ValueError,TypeError,OSError,IndexError):
            p.ok=False;p.resident=frozenset();p.known.clear()
    async def refresh(self):
        await asyncio.gather(self.check_store(),*[self.check(p) for p in self.all])
        async with self.cv:self.cv.notify_all()
    async def monitor(self):
        while True:
            await asyncio.sleep(self.probe_seconds)
            await self.refresh()
    async def setup(self,app):
        self.http=ClientSession(timeout=ClientTimeout(total=None,sock_connect=4,sock_read=600),auto_decompress=False,headers={'Accept-Encoding':'identity'})
        try:
            await self.refresh();job=asyncio.create_task(self.monitor())
            try:yield
            finally:
                job.cancel()
                with contextlib.suppress(asyncio.CancelledError):await job
        finally:await self.http.close()
    def choose(self,plan,cap=None):
        n,media,key,keys=plan
        peers=self.peers
        if media:
            peers=([p for p in self.peers if p.image_capable] if self.vision_pool
                   else [self.vision] if self.vision else [])
        if self.draining or not any(p.ok for p in peers) or (media and self.owner and not self.owner.ok):raise LookupError('no healthy endpoint')
        ranking=[]
        for p in peers:
            if not p.ok:continue
            other=0
            if p is self.vision and self.owner:
                if not self.owner.ok:continue
                other=self.owner.active
            if p is self.owner:other=self.vision.active
            if p.active+other+n>p.capacity or p.active+n>p.capacity-p.reserved:continue
            hit=sum(max((length for h,length in row.items()if h in p.resident),default=0)for row in keys)
            repeat=key in p.known and time.monotonic()-p.known[key]<90
            penalty=0.
            if p.running and p.rate59 and not media:
                rates=[z.rate59 for z in peers if z.ok and z.running==p.running and z.rate59>0]
                if len(rates)>1:penalty=.15*(1-p.rate59/max(rates))
            priority=route63.rank(p,hit,repeat,media,other,penalty)
            ranking.append((priority,p,hit,repeat))
        if not ranking:return None
        priority,p,hit,repeat=min(ranking,key=lambda row:row[0])
        route63.record(self.count,cap,priority)
        p.active+=n;p.calls+=1;p.recent=time.monotonic()
        if media:p.image_calls+=1
        self.count['routes']+=1
        kind='resident' if hit else 'affinity' if repeat else 'load'
        self.count[kind]+=1
        return p,kind,hit
    async def reserve(self,plan,parts=None,cap=None):
        async with self.cv:
            if self.pending>=self.limit:raise OverflowError()
            self.pending+=1
            ticket=object()
            self.order[ticket]=(time.monotonic(),plan[1])
            try:
                async with asyncio.timeout(self.wait):
                    while True:


                        older=next(((t,start) for t,(start,media) in self.order.items() if media==plan[1]),None)
                        allow=not older or older[0] is ticket or time.monotonic()-older[1]<1.
                        if allow and parts and older and older[0] is ticket:
                            import parallel57
                            picked=parallel57.allocate(self,parts,cap)
                            if picked:return picked,'distributed',0
                        assigned=self.choose(plan,cap) if allow else None
                        if assigned:return assigned
                        await self.cv.wait()
            finally:
                self.pending-=1
                self.order.pop(ticket,None)
                self.cv.notify_all()
    @web.middleware
    async def authentication(self,req,handler):
        if req.path.startswith('/v1/') or req.path=='/models' or req.path.startswith('/models/'):
            tenant=self.tenant(req)
            if tenant is None:
                self.count['unauthorized']+=1
                resp=err(401,'missing or invalid API key')
                resp.headers['WWW-Authenticate']='Bearer'
                return resp
            req['tenant']=tenant
        return await handler(req)
    async def proxy(self,req):
        if self.draining:return err(503,'draining')
        if self.busy>=self.limit+4*len(self.peers)+4:
            self.count['busy']+=1
            return err(429,'request limit reached')
        self.busy+=1
        try:return await self.dispatch(req)
        finally:self.busy-=1
    async def dispatch(self,req):
        try:
            if req.content_type!='application/json' or req.headers.get('Content-Encoding','identity')!='identity':
                return err(415,'expected uncompressed JSON')
            try:
                async with asyncio.timeout(35):raw=await req.read()
            except asyncio.TimeoutError:return err(408,'request body timed out')
            chat=req.path.endswith('/chat/completions')
            if len(raw)>262144 or (self.index is not None and len(raw)>256):
                async with self.index_slots:
                    wire,plan,payload=await asyncio.to_thread(parse,raw,req['tenant'],chat,self.index,True)
            else:wire,plan,payload=parse(raw,req['tenant'],chat,None,True)
        except InvalidOption as exc:return err(400,str(exc))
        except (ValueError,KeyError,TypeError,AttributeError,RecursionError,OverflowError):return err(400,'invalid model or prompt')
        setting=None
        if self.parallel_min and not chat and 2<=plan[0]<=len(self.peers) and req.headers.get('X-Inkling-Placement','')!='single':
            import parallel57
            async with self.index_slots:
                setting=await asyncio.to_thread(parallel57.prepare_validated,payload,self.parallel_min,completion_key,self.index,plan[3])
        if (not plan[1] and plan[0]==1 and not payload.get('stream') and payload.get('temperature')==0
                and (payload.get('max_tokens') or 0)>=16 and payload.get('logprobs') is None
                and req.headers.get('X-Inkling-Decode','auto')!='normal'):
            payload['vllm_xargs']={'ink_burst59':8}
            wire=msgspec.json.encode(payload)
            self.count['burst_eligible']+=1
        req['ink_response_timeout']=response_timeout(payload)
        cap=payload.get('max_tokens')
        del payload,raw
        queued=time.monotonic()
        try:p,kind,matched=await self.reserve(plan,setting[2] if setting else None,cap)
        except LookupError:return err(503,'no healthy endpoint for this request')
        except (OverflowError,asyncio.TimeoutError):self.count['busy']+=1;return err(429,'queue full or admission timed out')
        if kind=='distributed':return await parallel57.combine(self,req,setting,p,err,queued)
        response=None
        confirmed=False
        try:
            start=time.monotonic()
            self.latency['admission'].observe(start-queued)

            target=self.owner if p is self.vision and self.owner else p
            async with self.http.post(target.address+req.path,data=wire,timeout=req['ink_response_timeout'],headers={'Content-Type':'application/json'},allow_redirects=False)as upstream:
                if 300<=upstream.status<400:
                    self.count['upstream_errors']+=1
                    p.ok=False
                    return err(502,'unexpected upstream redirect')
                self.count['status_'+str(upstream.status)]+=1
                headers={k:v for k,v in upstream.headers.items()if k.lower() in {'content-type','x-request-id','retry-after','cache-control'}}
                if self.expose:headers.update({'X-Inkling-Endpoint':str(p.port),'X-Inkling-Route':kind,'X-Inkling-Resident-Tokens':str(matched)})
                response=web.StreamResponse(status=upstream.status,headers=headers)
                await response.prepare(req)
                received=False
                events=upstream.status==200 and upstream.content_type=='text/event-stream'
                tail=b'\n'
                async for chunk in upstream.content.iter_any():
                    if not received:
                        received=True
                        self.latency['upstream_first_byte'].observe(time.monotonic()-start)
                        self.count['first_byte_observations']+=1
                        self.count['first_byte_micros']+=int((time.monotonic()-start)*1e6)
                    if events:
                        tail=event_tail(tail,chunk)
                    await response.write(chunk)
                    if events and tail.endswith(_DONE_ENDINGS):
                        confirmed=True
                if upstream.status==200 and not events:
                    confirmed=True
                if not confirmed:
                    self.count['upstream_errors']+=1
                    if upstream.status in (502,503,504):p.ok=False
                await response.write_eof()
                self.latency['response'].observe(time.monotonic()-queued)
                return response
        except asyncio.CancelledError:
            self.count['closed_after_done' if confirmed else 'cancellations']+=1;raise
        except (ClientError,asyncio.TimeoutError,ConnectionError) as e:
            self.count['closed_after_done' if confirmed else 'transport_errors']+=1
            if response is None or not response.prepared:
                p.ok=False
                return err(502,'upstream transport error')
            if req.transport:req.transport.close()
            return response
        finally:


            async with self.cv:
                if confirmed:
                    p.finished(plan[0])
                    p.learn(plan[2])
                    p.resident=p.read_index()
                    self.count['successful_sequences']+=plan[0]
                p.active-=plan[0];self.cv.notify_all()
    @property
    def vision_workers(self):
        if self.vision_pool:return sum(p.ok and p.image_capable for p in self.peers)
        return int(bool(self.vision and self.vision.ok and (not self.owner or self.owner.ok)))
    async def health(self,r):
        ok=not self.draining and any(p.ok for p in self.peers)
        return web.json_response(dict(ready=ok,healthy=sum(p.ok for p in self.peers),total=len(self.peers),vision=self.vision_workers>0,vision_workers=self.vision_workers),status=200 if ok else 503)
    def storage_workers(self):
        if not self.stores:return ()
        try:
            children=json.loads((self.drain_root/'status.json').read_bytes())['children']
            ids=[]
            for k in ['master']+['store'+str(i) for i in range(self.stores)]:
                v=children[k]
                stat=(Path('/proc')/str(v['pid'])/'stat').read_text().rsplit(')',1)[1].split()
                if stat[0]=='Z' or int(stat[19])!=v['ticks']:return None
                ids.append((v['pid'],v['ticks']))
            return tuple(ids)
        except (OSError,KeyError,ValueError,TypeError,IndexError,AttributeError):
            return None
    def store_ready(self,total):
        if not self.stores:return total>=self.minimum_pool


        return (total==self.minimum_pool and self.mc.get('master_client_liveness_active_clients')==self.stores
            and not self.mc.get('master_client_liveness_suspected_clients',0)
            and self.mounted_generation is not None and self.mounted_generation==self.storage_workers())
    async def ready(self,r):
        total=self.mc.get('master_total_capacity_bytes',0)
        ok=not self.draining and all(p.ok for p in self.all) and self.store_ready(total)
        if self.vision_pool:ok=ok and self.vision_workers==len(self.peers)
        return web.json_response(dict(ready=ok,healthy=sum(p.ok for p in self.peers),total=len(self.peers),vision=self.vision_workers>0,vision_workers=self.vision_workers,vision_reserved=int(self.reserve_vision),store_bytes=total,store_ready=self.store_ready(total),active=self.busy),status=200 if ok else 503)
    async def metrics(self,r):
        lines=[f'inkling_queue {self.pending}']+[f'inkling_{n}_total {v}'for n,v in sorted(self.count.items())]
        lines.append(f'inkling_vision_reserved {int(self.reserve_vision)}')
        lines.append(f"inkling_mooncake_ready {int(self.store_ready(self.mc.get('master_total_capacity_bytes',0)))}")
        lines.extend(f'inkling_mooncake_{k} {v}' for k,v in self.mc.items())
        for name,hist in self.latency.items():lines.extend(hist.report('inkling_'+name+'_seconds'))
        lines.extend([f'inkling_active {self.busy}',f'inkling_draining {int(self.draining)}'])
        for p in self.all:
            if p.ok:
                for k,v in p.vllm.items():lines.append(f'inkling_worker_{k}{{port="{p.port}"}} {v}')
            for k,v in p.detail().items():
                if k!='port':lines.append('inkling_endpoint_'+k+'{port="'+str(p.port)+'"} '+str(int(v)if isinstance(v,bool)else v))
        return web.Response(text='\n'.join(lines)+'\n',content_type='text/plain')
    async def models(self,r):
        model_id=r.match_info.get('model_id')
        if model_id is not None and model_id!=MODEL:
            return web.json_response({'error':{'message':'Model not found','type':'invalid_request_error',
                'param':'model','code':'model_not_found'}},status=404)
        if not any(p.ok for p in self.peers):return err(503,'unavailable')
        vision=bool(self.vision_pool or self.vision)
        model=dict(id=MODEL,object='model',created=self.created,owned_by='local',
            name='Inkling 2 Mini (RNGD)',api='chat_completions',reasoning=True,
            thinking_levels=['off','minimal','low','medium','high','xhigh'],default_thinking_level='medium',
            max_model_len=131072,context_window=131072,max_output_tokens=16384,
            input=['text','image'] if vision else ['text'],
            capabilities=dict(vision=vision,tool_calls=True,reasoning=True,streaming=True),
            max_images_per_request=int(vision),
            supported_reasoning_efforts=['none','minimal','low','medium','high','xhigh','max'],
            reasoning_effort_aliases={'off':'none'},default_reasoning_effort='medium',
            **({'image_without_tools_default_reasoning_effort':'none'} if vision else {}))
        return web.json_response(model if model_id is not None else {'object':'list','data':[model]})
    def app(self):
        app=web.Application(client_max_size=46*1024*1024,middlewares=[self.authentication])
        app.cleanup_ctx.append(self.setup)
        for path,func in [('/health',self.health),('/ready',self.ready),('/metrics',self.metrics)]:app.router.add_get(path,func)
        for base in ('/v1/models','/models'):
            for suffix in ('','/','/{model_id}','/{model_id}/'):
                app.router.add_get(base+suffix,self.models)
        for path in ('/v1/completions','/v1/chat/completions'):app.router.add_post(path,self.proxy)
        return app

BASE={'model','user','max_tokens','temperature','n','stream','stream_options','cache_salt'}
COMMON={'seed','top_p','top_k','stop','stop_token_ids','ignore_eos','return_token_ids','add_special_tokens','skip_special_tokens','logprobs','min_tokens','frequency_penalty','presence_penalty','repetition_penalty'}
def unique(pairs):
    d=dict(pairs)
    if len(d)!=len(pairs):raise ValueError('duplicate key')
    return d
class InvalidOption(ValueError):pass

def options(z,chat):
    for field,default in (('presence_penalty',0),('frequency_penalty',0),('repetition_penalty',1)):
        if field in z and (type(z[field])not in (int,float)or z[field]!=default):
            raise InvalidOption(field+' must be '+str(default)+' on this engine')
    for field in ('temperature','top_p'):
        if field not in z:continue
        v=z[field]
        if type(v)not in (float,int)or not 0<=v<=3.4e38 or field=='top_p' and not 0<v<=1:
            raise InvalidOption('invalid '+field)
    for field in ('seed','top_k','min_tokens','top_logprobs'):
        if field in z and z[field] is not None and type(z[field])is not int:
            raise InvalidOption('expected integer '+field)
    if z.get('seed') is not None and not -(1<<63)<=z['seed']<(1<<63):raise InvalidOption('seed out of range')
    if z.get('top_k') is not None and not -1<=z['top_k']<(1<<31):raise InvalidOption('top_k out of range')
    v=z.get('logprobs')
    if v is not None and (type(v)is not bool if chat else type(v)is not int or not 0<=v<=20):
        raise InvalidOption('invalid logprobs')
    if z.get('top_logprobs') is not None and (not v or not 0<=z['top_logprobs']<=20):
        raise InvalidOption('invalid top_logprobs')
    if z.get('stop_token_ids') is not None and (not isinstance(z['stop_token_ids'],list)or any(type(v)is not int or not 0<=v<200058 for v in z['stop_token_ids'])):
        raise InvalidOption('invalid stop token')
    if z.get('min_tokens') is not None and not 0<=z['min_tokens']<=(z.get('max_tokens') or 131071):
        raise InvalidOption('invalid min_tokens')
    for field in ('add_special_tokens','skip_special_tokens','return_token_ids','ignore_eos','add_generation_prompt','continue_final_message'):
        if field in z and type(z[field])is not bool:raise InvalidOption('expected boolean '+field)

def parse(raw,tenant,chat,index=None,capture=False):
    payload=json.loads(raw.decode('utf8'),object_pairs_hook=unique)
    if not isinstance(payload,dict):raise ValueError('body')
    if 'max_completion_tokens' in payload and chat:
        if 'max_tokens' in payload:raise ValueError('ambiguous length')
        payload['max_tokens']=payload.pop('max_completion_tokens')
    salt=payload.get('cache_salt')
    if salt is not None and (not isinstance(salt,str) or not 1<=len(salt.encode())<=1024):raise ValueError('invalid cache_salt')
    payload['cache_salt']=hmac.new(tenant,b'inkling/tenant/v1\x00'+(salt or '').encode(),hashlib.sha256).hexdigest()
    explicit_effort=payload.get('reasoning_effort') is not None
    if chat:
        try:native.normalize(payload)
        except (TypeError,ValueError,KeyError,AttributeError) as exc:
            raise InvalidOption('invalid messages, tool history or function schema') from exc
    plan=info(payload,chat)
    media=plan[1]
    if media:
        if not explicit_effort and not payload.get('tools'):payload['reasoning_effort']='none'
        native.media_request(payload)
    if 'stream'in payload and type(payload['stream'])is not bool:raise ValueError('stream flag')
    if payload.get('stream_options') is not None and not payload.get('stream'):raise ValueError('stream options require streaming')
    permitted=BASE|({'messages'} if chat else {'prompt'})
    permitted|=COMMON
    if chat:permitted|={'top_logprobs','reasoning_effort','add_generation_prompt','continue_final_message','tools','tool_choice','parallel_tool_calls'}
    if payload.keys()-permitted:raise InvalidOption('unsupported request field')
    options(payload,chat)
    limit=payload.get('max_tokens')
    if limit is not None and (type(limit)!=int or not 1<=limit<=131071):raise ValueError('limit')
    if 'stream_options' in payload and payload['stream_options'] is not None:
        op=payload['stream_options']
        if not isinstance(op,dict) or op.keys()-{'include_usage','continuous_usage_stats'} or not all(type(x)is bool for x in op.values()):
            raise ValueError('stream options')
    if chat:
        for turn in payload['messages']:
            role=turn.get('role')
            extra={'assistant':{'tool_calls','reasoning'},'tool':{'tool_call_id'}}.get(role,set())
            if role not in ('system','assistant','user','tool') or turn.keys()-{'role','content','name'}-extra:raise ValueError('role')
            if isinstance(turn['content'],list):
                for part in turn['content']:
                    if part.get('type')=='text':
                        if set(part)!={'type','text'}:raise ValueError('text content')
                    elif set(part)!={'type','image_url'} or part['image_url'].keys()-{'url','detail'}:raise ValueError('media content')


    if media:
        for msg in payload['messages']:
            content=msg['content']
            texts=[content] if isinstance(content,str) else [p.get('text','') for p in content]
            if any('<|unused_200054|>' in t or '<|content_image|>' in t for t in texts):
                raise ValueError('reserved image token')
    if not media:
        prompt=payload.get('prompt',[])
        if isinstance(prompt,list):
            rows=prompt if prompt and isinstance(prompt[0],list)else [prompt]
            for row in rows:
                if isinstance(row,list) and row and type(row[0])is int:
                    if 200054 in row:raise ValueError('reserved image token')
                    if limit and len(row)+limit>131072:raise ValueError('context')
        if '<|unused_200054|>' in json.dumps(payload.get('messages',prompt),ensure_ascii=False):raise ValueError('reserved placeholder')
    if chat and not media and index is not None and not payload.get('continue_final_message'):
        try:
            rows=index.ids(payload,True)
            if not rows or 200054 in rows[0]:raise ValueError('invalid text prompt')
            native.set_budget(payload,len(rows[0]))
            plan=index.augment(payload,True,plan,ids=rows)
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError):
            raise InvalidOption('invalid chat input or context budget including tools')
    elif index is not None:plan=index.augment(payload,chat,plan)
    if not chat and len(raw)>8192 and isinstance(payload.get('prompt'),list):


        remaining={k:v for k,v in payload.items() if k!='prompt'}
        head=json.dumps(remaining,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
        wire=b''.join((head[:-1],b',"prompt":',msgspec.json.encode(payload['prompt']),b'}'))
    else:
        wire=json.dumps(payload,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    return (wire,plan,payload)if capture else (wire,plan)
def clients(path):
    f=Path(path)
    if f.is_symlink() or not f.is_file() or f.stat().st_uid!=os.geteuid() or f.stat().st_mode&0o077:raise ValueError('API key file must be private to this account')
    keys=json.loads(f.read_bytes(),object_pairs_hook=unique)
    if not isinstance(keys,dict) or not keys:raise ValueError('empty API key file')
    result={}
    for name,key in keys.items():
        if not isinstance(key,str) or not re.fullmatch(r'[A-Za-z0-9._-]{32,256}',key):raise ValueError('invalid API key format')
        ident=hashlib.sha256(key.encode()).digest()
        if ident in result:raise ValueError('duplicate credential')
        result[ident]=hmac.new(ident,b'inkling/cache/v1\x00'+name.encode(),hashlib.sha256).digest()
    return result
async def serve(a):
    ports=list(map(int,a.backends.split(',')))
    if a.port in ports or a.vision in ports or a.vision==a.port:raise ValueError('duplicate port')
    gw=Router(ports,a.vision,expose=a.test_headers,wait=a.wait,max_pending=a.max_pending,owner=a.vision_owner,
              clients=clients(a.credentials),metrics_port=a.store_metrics,minimum_pool=a.pool_gib<<30,reserve_vision=a.reserve_vision,vision_pool=a.vision_pool)
    if os.getenv("INK_TEXT_INDEX"):
        from textindex57 import TextIndex
        gw.index=TextIndex(os.environ["INK_TEXT_INDEX"])
    app=gw.app()
    runner=web.AppRunner(app,access_log=None,handler_cancellation=True,shutdown_timeout=a.drain)
    await runner.setup()
    site=web.TCPSite(runner,'127.0.0.1',a.port)
    await site.start()
    loop=asyncio.get_running_loop()
    done=asyncio.Event()
    def reload_keys():
        try:gw.clients=clients(a.credentials)
        except (OSError,ValueError):
            gw.count['credential_reload_failed']+=1
            print('Credential reload failed. Previous key set retained.',flush=True)
        else:gw.count['credential_reloads']+=1
    for sig in (signal.SIGTERM,signal.SIGINT):loop.add_signal_handler(sig,done.set)
    loop.add_signal_handler(signal.SIGHUP,reload_keys)
    try:
        print('Inkling gateway ready on loopback',a.port,flush=True)
        await done.wait()
    finally:
        gw.draining=True
        async with gw.cv:gw.cv.notify_all()
        await runner.cleanup()
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--backends',required=True)
    cli.add_argument('--credentials',required=True)
    cli.add_argument('--port',type=int,default=18080)
    cli.add_argument('--vision',type=int)
    cli.add_argument('--vision-pool',action='store_true')
    cli.add_argument('--vision-owner',type=int)
    cli.add_argument('--reserve-vision',action='store_true')
    cli.add_argument('--store-metrics',type=int)
    cli.add_argument('--pool-gib',type=int,default=0)
    cli.add_argument('--wait',type=float,default=60)
    cli.add_argument('--drain',type=float,default=360)
    cli.add_argument('--max-pending',type=int,default=48)
    cli.add_argument('--test-headers',action='store_true')
    asyncio.run(serve(cli.parse_args()))
