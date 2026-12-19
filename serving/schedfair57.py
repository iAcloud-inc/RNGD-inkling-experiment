from prefix_hint import has_snapshot
import rings_index
import os,time
from furiosa_opt_vllm.inkling_runtime.scheduler import InklingScheduler

class ServingScheduler(InklingScheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if os.getenv("INK_SCHED_CPU"):
            os.sched_setaffinity(0,{int(os.environ["INK_SCHED_CPU"])})
        self._trace=os.getenv("INK_SCHEDULE_TRACE")=="1"
        self._per_token_ns=int(os.getenv("INK_COLLECT_NS_PER_TOKEN","660"))
        self._limit_ns=int(os.getenv("INK_COLLECT_MAX_MS","96"))*1_000_000
        if not (0<=self._per_token_ns<=10000 and 0<=self._limit_ns<=500_000_000):
            raise ValueError("invalid scheduler idle collection interval")
        self._ringfile=os.getenv("INK_RINGS_INDEX")
        self._lookups={}
        self._match_any=self._ringfile and os.getenv("INK_MATCH_ANCESTOR")=="1"
        self._matched={}
        if self._match_any:rings_index.clamp_lookup(self.kv_cache_manager,self._matched)
        self._seedfile=os.getenv("INK_PREFIX_HINT")
        self._snapshots=set()
        self._last_shapes=None
        self._admit_ns=0
        self._pending_ns=int(os.getenv("INK_COLLECT_EXTRA_MS","24"))*1_000_000
        self._fair=os.getenv("INK_FAIR_PREFILL","1")=="1"
        self._steps=0
        self._one_slice=os.getenv("INK_MIX_ONE","0")=="1"
        self._quantum=int(os.getenv("INKLING_MAX_PREFILL_WITH_DECODE","128"))
        self._period=int(os.getenv("INKLING_MIXED_PREFILL_INTERVAL","1"))
        if self._one_slice and (self._period<1 or self._quantum not in (16,32,64,128,256)):
            raise ValueError("invalid mixed prefill quantum")
        self._adaptive=os.getenv("INK_MIX_ADAPT","0")
        if self._adaptive not in ("0","1","short","cohort","collect","medium"):raise ValueError("unknown mixed prefill policy")
        self._long_width=int(os.getenv("INK_MIX_LONG_WIDTH","512"))
        self._long_period=int(os.getenv("INK_MIX_LONG_PERIOD","8"))
        if self._long_width not in (64,128,256,512) or not 1<=self._long_period<=24:
            raise ValueError("invalid long prefill policy")
        self._last_prefill=-max(24,self._period)
        self._held_prompt=None
        self._clock=None
        if os.getenv("INK_CAPTURE_TIMES")=="1":
            from pathlib import Path
            path=Path(__file__).resolve().parent/'runs'/f'scheduling-{os.getpid()}'
            path.parent.mkdir(exist_ok=True,parents=True)
            self._clock=path.open('x',buffering=1)
    def add_request(self,request,*args,**kwargs):
        params=request.sampling_params
        if params is not None and params.repetition_detection is None and os.getenv("INK_REPEAT_GUARD","0")=="1":
            from vllm.sampling_params import RepetitionDetectionParams
            params.repetition_detection=RepetitionDetectionParams(
                min_pattern_size=8, max_pattern_size=512, min_count=3)
        idle=not self.requests
        if idle:
            from pathlib import Path
            file=os.getenv("C56_SWEEP")
            self._rule=int(Path(file).read_text().strip()) if file else int(os.getenv("INK_MIX_RULE","508"))
            if self._rule not in (64,128,256,508,509,510,511,512,513,514,571,572,573,574,575,576,577):raise ValueError("unsupported mixed prefill rule")
            self._quantum=min(self._rule,256)
            if file:print("INK_MIX_BUDGET",self._rule,flush=True)
        n=request.num_prompt_tokens
        t=time.monotonic_ns()
        super().add_request(request,*args,**kwargs)
        if idle:self._admit_ns=t
        if not self.running and len(self.requests)<self.scheduler_config.max_num_seqs:
            target=n*self._per_token_ns
            if not idle:target=max(target,self._pending_ns)
            left=min(self._limit_ns,target)-(time.monotonic_ns()-self._admit_ns)
            if left>0:time.sleep(left*1e-9)
        namespace=(request.sampling_params.extra_args or {}).get("_inkling_prefix_namespace")
        if self._seedfile and request.prompt_token_ids and has_snapshot(request.prompt_token_ids,namespace,self._seedfile):
            self._snapshots.add(request.request_id)
        if self._ringfile and n>256 and request.request_id not in self._snapshots and not request.skip_reading_prefix_cache:
            self._lookups[request.request_id]=(rings_index.positions(namespace,request.prompt_token_ids) if self._match_any
                                             else tuple(rings_index.candidates(namespace,request.prompt_token_ids)))
        if self._trace:print('cohort_add',t,n,idle,(time.monotonic_ns()-t)//1000,flush=True)
    def schedule(self,*args,**kwargs):
        if self._clock:begin=time.perf_counter_ns()
        self._snapshots.intersection_update(self.requests)
        if self._lookups:
            hit=rings_index.read(self._ringfile)
            for rid,keys in list(self._lookups.items()):
                req=self.requests.get(rid)
                if req is None or req.num_computed_tokens:
                    del self._lookups[rid]
                    self._matched.pop(rid,None)
                else:
                    if self._match_any:
                        length=max((keys.get(k,0) for k in hit),default=0)
                        self._matched[rid]=length
                        req.skip_reading_prefix_cache=not length
                    else:
                        req.skip_reading_prefix_cache=hit.isdisjoint(keys)
                    if self._trace:print("cohort_rings",req.num_prompt_tokens,not req.skip_reading_prefix_cache,self._matched.get(rid),flush=True)
        cap=self.scheduler_config.long_prefill_token_threshold
        complete=bool(self._snapshots) and all(
            rid in self._snapshots or req.num_prompt_tokens<=256
            for rid,req in self.requests.items()) and all(
                not req.num_output_tokens for req in self.requests.values())
        budget=self.max_num_scheduled_tokens
        fair=getattr(self,'_rule',0) in (575,576,577)
        if fair and len(self.requests)>1:
            from vllm.v1.core.sched.request_queue import FCFSRequestQueue


            def remaining(r):
                return max(0,r.num_prompt_tokens-max(r.num_computed_tokens,self._matched.get(r.request_id,0)))
            now=time.time()
            def rank(r):
                n=remaining(r)
                return (getattr(r,'priority',0),0 if now-r.arrival_time>=2.0 else 1 if n<=256 else 2 if n<=1024 else 3,r.arrival_time)
            if isinstance(self.waiting,FCFSRequestQueue) and len(self.waiting)>1:
                items=sorted(self.waiting,key=rank)
                self.waiting.clear()
                self.waiting.extend(items)
            if len(self.running)>1:
                self.running.sort(key=lambda r:(0,) if r.num_output_tokens else (1,*rank(r)))

        one_slice=False
        if self._one_slice and cap>0 and not complete:


            live=[r for r in self.running if r.num_output_tokens>0 and r.num_computed_tokens>=r.num_prompt_tokens]
            if live and len(self.requests)>len(live) and self.has_long_prefill():
                decode_ids={r.request_id for r in live}
                self.running.sort(key=lambda r:r.request_id not in decode_ids)
                tick=self.current_step+1
                period,quantum=self._period,self._quantum
                collect=self._adaptive in ("collect","medium")
                cohort=collect or self._adaptive=="cohort"
                if cohort:
                    from mixed24 import promote
                    promote(self.waiting,self.running,self._matched,window=.035 if collect else .010)
                if self._adaptive!="0":
                    from mixed24 import budget as slice_budget
                    period,quantum=slice_budget(live,self.requests,self._matched,period,quantum,self.max_model_len,cohort or self._adaptive=="short",cohort,self.running,self.waiting,medium=self._adaptive=="medium")
                if getattr(self,"_rule",0)>256:
                    from itertools import chain
                    pending=[r.num_prompt_tokens-max(r.num_computed_tokens,self._matched.get(r.request_id,0)) for r in chain(self.running,self.waiting) if r.request_id not in decode_ids]
                    need=next((n for n in pending if n>0),0)
                    left=min(max(1,min(r.max_tokens-r.num_output_tokens,self.max_model_len-r.num_computed_tokens))for r in live)
                    period,quantum=4,256
                    if need<=256:period,quantum=1,max(1,need)
                    elif need<=1536:period,quantum=2,256
                    elif left<=128 and self._rule in (508,509,510,513,514):
                        period,quantum=32,64
                    else:

                        if self._rule in (509,511):period,quantum=8,512
                        if self._rule in (510,512):period,quantum=16,1024
                        if self._rule==513:period,quantum=4,512
                        if self._rule==514:period,quantum=8,1024
                if getattr(self,"_rule",0) in (571,572,573,574,575,576,577):



                    period,quantum=8,512
                    if self._rule==572:period,quantum=12,512
                    if self._rule==573:period,quantum=16,1024
                    if self._rule==574:period,quantum=6,256
                    if need<=256:period,quantum=1,max(1,need)
                    elif left<=96:
                        if need<=512:period,quantum=4,256
                        else:period,quantum=48,64
                    elif need<=1024:period,quantum=4,256
                    elif self._rule==571 and len(live)>1:period,quantum=6,512
                boost=0
                short=[]
                if fair:


                    slots=self.scheduler_config.max_num_seqs-len(live)
                    active=[r for r in self.running if r.request_id not in decode_ids]
                    eligible=(active+list(self.waiting))[:slots]
                    short=[(k,remaining(r)) for k,r in enumerate(eligible) if 0<remaining(r)<=256]
                    if short:
                        pos,n=short[0]
                        if self._rule==575:grain=128
                        elif self._rule==576:grain=64
                        else:grain=256
                        if pos>0:
                            quantum=grain
                            boost=min(cap,pos*grain+min(grain,n))
                        else:
                            quantum=max(1,n)
                        period=1
                    elif self._rule==577 and need<=1536:
                        period,quantum=2,256
                    elif self._rule!=575 and need>1024 and left<=96:
                        period,quantum=16,128
                    elif len(live)>1 and left>96 and need>1024:
                        period,quantum=6,512
                if self._rule==575 and need>1024 and left>96 and not short:
                    period,quantum=self._long_period,self._long_width
                    if len(live)>1:period=max(1,(3*period)//4)
                take=tick-self._last_prefill>=period
                if collect and take:
                    from mixed24 import postpone_first
                    hold=postpone_first(self.waiting,self.running,self._matched,self._held_prompt)
                    if hold is not None:
                        self._held_prompt=hold
                        take=False
                        if self._trace:print("cohort_collect",time.monotonic_ns(),tick,flush=True)
                extra=min(cap,max(boost,quantum)) if take else 0
                self.max_num_scheduled_tokens=min(budget,len(live)+extra)
                self.scheduler_config.long_prefill_token_threshold=min(cap,quantum)
                one_slice=True
        try:
            if not one_slice and not complete and cap>0:


                maximum=self.scheduler_config.max_num_seqs
                slots=min(len(self.requests),maximum)
                if self._fair and slots>1 and not any(r.num_output_tokens for r in self.requests.values()):
                    self.max_num_scheduled_tokens=min(budget,max(slots*cap,maximum))
                    self.scheduler_config.long_prefill_token_threshold=min(cap,self.max_num_scheduled_tokens//slots)
                else:
                    mixed=int(os.environ["INKLING_MAX_PREFILL_WITH_DECODE"])
                    decoding=sum(r.num_output_tokens>0 and r.num_computed_tokens>=r.num_prompt_tokens for r in self.running)
                    if decoding and mixed>=32:

                        nr,nw=self.get_request_counts()
                        waiting=max(1,nr+nw-decoding)
                        share=min(cap,max(1,min(mixed,budget-decoding)//waiting))
                        aligned=1<<(share.bit_length()-1)
                        self.scheduler_config.long_prefill_token_threshold=aligned
                        self.max_num_scheduled_tokens=min(budget,max(maximum,decoding+waiting*aligned))
                    else:
                        self.max_num_scheduled_tokens=min(budget,max(cap,maximum))
            if complete:
                self.scheduler_config.long_prefill_token_threshold=0
            if one_slice:

                result=super(InklingScheduler,self).schedule(*args,**kwargs)
                if any(n>1 for n in result.num_scheduled_tokens.values()):
                    self._last_prefill=tick
            else:
                result=super().schedule(*args,**kwargs)
        finally:
            self.scheduler_config.long_prefill_token_threshold=cap
            self.max_num_scheduled_tokens=budget
        if self._trace:
            shape=tuple(result.num_scheduled_tokens.values())
            self._steps+=1
            if self._last_shapes!=shape or self._steps%128==0:
                print("cohort_step",time.monotonic_ns(),shape,flush=True)
                self._last_shapes=shape
        if self._clock:
            print('pick',begin,time.perf_counter_ns(),len(result.num_scheduled_tokens),file=self._clock)
        return result

    def update_from_output(self,*args,**kwargs):
        if self._clock is None:return super().update_from_output(*args,**kwargs)
        start=time.perf_counter_ns()
        try:return super().update_from_output(*args,**kwargs)
        finally:print('emit',start,time.perf_counter_ns(),0,file=self._clock)

    def _update_request_with_output(self,request,*args,**kwargs):
        result=super()._update_request_with_output(request,*args,**kwargs)
        params=request.sampling_params
        if not result[0] or params is None or os.getenv("INK_REPEAT_GUARD","0")!="1":
            return result
        exact=result[1] and request.stop_reason=="repetition_detected"
        if result[1] and not exact:
            return result
        tokens=request.output_token_ids
        n=len(tokens)
        if n<params.min_tokens or (not exact and n<96):
            return result
        width=_repeat_width(tokens,exact)
        if width:
            if not exact:
                from vllm.v1.request import RequestStatus
                request.status=RequestStatus.FINISHED_REPETITION
                request.stop_reason="repetition_detected"
            print("INK_REPETITION id=%s output=%d width=%d repeats=3 mode=%s" %
                  (request.request_id,n,width,"exact" if exact else "similar"),flush=True)
            return result[0],True
        return result


def _repeat_width(tokens,exact):
    tail=list(tokens[-1536:])
    for w in range(8 if exact else 32,len(tail)//3+1):
        if not exact and tail[-1]!=tail[-1-w] and tail[-8]!=tail[-8-w]:
            continue
        a,b,c=tail[-3*w:-2*w],tail[-2*w:-w],tail[-w:]
        if exact:
            if a==b==c:
                return w
            continue
        limit=min(4,w//32)
        if a[:8]!=b[:8] and a[-8:]!=b[-8:]:
            continue
        if len(set(c))<12:
            continue
        if all(sum(i!=j for i,j in zip(x,y))<=limit for x,y in ((a,b),(b,c),(a,c))):
            return w
    return 0
