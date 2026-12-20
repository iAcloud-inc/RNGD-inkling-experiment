from pathlib import Path
from hashlib import sha256
import os,time,json
import numpy as np
import torch
from furiosa.torch._C import ir
from furiosa.torch._module.runnable import Runnable
from furiosa.torch.config import CompilerConfig,TacticHintConfig,TacticSortingPolicy
from device_head import compile_tcl
from headops import rerank,quant
from fastg import streaming, groupbank
ROOT=Path(__file__).resolve().parents[3]
class LazyFold:
    """B2/B4 store-path expert deferred so team.py emits it fused with the post-MLP fold (one task instead of two)."""
    def __init__(self,name,args):self.name=name;self.args=args
# fused kernels are bit-identical to expert + fixed_mlp_output (fixbpfoldr materializes the router outputs for that)
FOLDED={'fixbp_4_std':'fixbpfoldr_4_std','fixbfp_2_std':'fixbfpfold_2_std'}


def config():
    return CompilerConfig(implicit_type_casting=False,tactic_hint=TacticHintConfig.ForLlmModelIOBound,tactic_sorting_policy=TacticSortingPolicy.ByEstimation,scheduler_beam_search=False,hierarchical_tactic_population=False,max_num_unique_shapes=2,expected_total_beam_states=8,local_population_threshold=2)
def table(dtype,divisor=8):
    codes=torch.arange(256)
    base=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.,-0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.])
    raw=base[torch.stack((codes&15,codes>>4),dim=1)]
    scales=codes.byte().view(torch.float8_e4m3fn)
    if dtype==torch.float8_e4m3fn:
        if divisor==8:scales=(scales.float()/8).to(dtype)
        elif divisor in (6,12):scales=scales.float()/divisor
        else:raise ValueError('unsupported FP8 expert divisor')
    data=(scales.float()[:,None,None]*raw).to(dtype)
    return data.view(torch.uint8).numpy().view(np.uint16 if data.element_size()==1 else np.uint32).reshape(-1)
def expand(w,s,dtype,lut,device):
    raw=w.cpu().view(torch.uint8).numpy()
    scales=s.cpu().view(torch.uint8).numpy().reshape(raw.shape[:-1])
    out=np.empty(raw.shape,dtype=lut.dtype)
    for i in range(0,raw.shape[0],4):
        idx=(scales[i:i+4,...,None].astype(np.uint16)<<8)|raw[i:i+4]
        out[i:i+4]=lut[idx]
    return torch.from_numpy(out.view(np.uint8)).view(dtype).to(device)
import grouped as _grouped
class Boost:
    def __init__(self,runner):
        self.device=runner.engine.device
        self.roots={}
        self.prepared={}
        self.programs={}
        self.slots={}
        self.variants={}
        self.imode=os.getenv('INK_INT_EXPERT','')
        self.epolicy=os.getenv('INK_BACK','std')
        self.exit=os.getenv('INK_EXIT','')
        self.rapidroute=os.getenv('INK_ROUTE','')
        if self.rapidroute and (self.rapidroute not in ('20','21','30','31') or self.exit!='111'):
            raise ValueError('invalid expert selection policy')
        if self.exit and (self.exit not in ('011','111','101','201','211') or self.imode):
            raise ValueError('invalid FP8 exit')
        self.front_policy=os.getenv('INK_FRONT','')
        self.swa=os.getenv('INK_SLIDE','')
        self.slots={}
        self.swa_values={}
        self.slide_pool={}
        self.low=os.getenv("INK_LOW","")
        self.low_cache={}
        self.low_layers=set(map(int,os.getenv("INK_Q_LAYERS","1,2,3,4,7,8,9,10,13,14,15,16").split(',')))
        if self.low and self.low not in ("qi","qf","qw","li","lw","lf","ld","lb"):raise ValueError(self.low)
        if os.getenv("INK_POOL","0")=="1":
            self.pack_attention(runner.operator.base.weights)
        self.head=None
        self.screen={}
        self.headwidths=tuple(map(int,os.getenv('INK_HEAD_BATCHES','1').split(',')))
        self.expert_name=os.getenv("INK_EXPERT","")
        self.batch_routers={}
        for v in filter(None,os.getenv("INK_BATCH_ROUTER","").split(',')):
            kind,bs,policy=v.split('_')
            if kind.startswith('fix'):
                if not (bs=='4' and kind in ('fixbp','fixbfp') and policy in ('std','slim','overlap')):
                    if len(kind)<5 or kind[3] not in 'bud' or policy!='std' or (bs,kind[4:]) not in (('2','fp'),('4','p')):raise ValueError(v)
            elif v not in ("duelfa_2_std","duelfp_2_std","duela_4_std","duelp_4_std","duela_4_slim"):raise ValueError(v)
            self.batch_routers[int(bs)]=v
        self.exact=set(int(i) for i in os.getenv('INK_KEEP','').split(',') if i)
        self.native_four={int(i) for i in os.getenv('INK_NATIVE_FOUR','').split(',') if i}
        if not self.native_four <= set(range(20)): raise ValueError(self.native_four)
        self.pre_gates={}
        self.gqa={}
        self.banks={}
        self.stripes={}
        self.native_up={}
        self.hybrid_first=os.getenv("INK_BLEND_UP","0")=="1"
        self.rapid=os.getenv("INK_RAPID","")
        self.group=os.getenv("INK_BLOCKS","")
        self.blockpolicy=os.getenv("INK_BLOCKPOL","fast")
        self.modes=os.getenv("INK_MOE","base")
        self.rank=os.getenv("INK_RANK","0")=="1"
        self.gstyle=os.getenv("INK_GQA","base")
        self.end_policy=os.getenv("INK_HOT","")
        from endviews import old_plan
        self.keep_old=old_plan(os.getenv("INK_OLD_PAGES",""))
        self.old_host=os.getenv('INK_OLD_HOST')=='1'
        self.distance={}
        cut=int(os.getenv('INK_OLD_START','0'))
        if cut:
            import re
            if not self.old_host or os.getenv("INK_OLD_PAGES")!="64n128r01234567":raise ValueError('distance requires eight host phases')
            self.distance={k:v for k,v in json.loads(Path(__file__).with_name("distance56.json").read_text()).items() if int(re.search(r'n([0-9]+)a',k)[1])>=cut}
        self.match_count=int(os.getenv("INK_PHRASE_TOP","0"))
        if not 0<=self.match_count<=32 or (self.match_count and not self.old_host):
            raise ValueError('phrase selection requires host tables and 1..32 matching pages')
        if self.old_host and not self.keep_old:raise ValueError('sampled tables require a page plan')
        if self.keep_old:
            if not (os.getenv('INK_LONG_KV')=='directrest_slim' and os.getenv('INK_TERMINAL')=='mask'
                    and self.gstyle=='recover_16384_16_std_std' and self.end_policy):
                raise ValueError('sampled history requires directrest and the recover path')
            self.old_name,self.old_fusion,self.old_order,masks=self.keep_old
            if os.getenv('INK_SEAL_JOIN') and (not self.old_fusion or not os.getenv('INK_SPAN_Q','').endswith('routed')):
                raise ValueError('this sampled history has no matching exit fusion')
            if self.old_host:
                self.page_indices=torch.tensor(masks,dtype=torch.long).reshape(-1)
            else:
                self.pick_old=tuple(torch.tensor(m,dtype=torch.int32).to(self.device) for m in masks)
        self.end_shapes=set(map(int,os.getenv("INK_HOT_SHAPES","0,1,2,3").split(',')))
        if self.end_policy:
            if self.gstyle.split('_')[1:3]!=['16384','16'] or self.end_policy not in ('std','fast'):
                raise ValueError('INK_HOT expects 16K with relative blocks of 16')
            from endviews import ladder
            self.ladder=ladder(self.device)
        self.prefill_batch=os.getenv("INK_PREFILL_BATCH","")
        self.edge_plan=os.getenv("INK_EDGE_PLAN")=="1"
        if self.prefill_batch and self.prefill_batch.split('_')[:3] not in ([kind,b,'16'] for kind in ('unified','grouped','splitbatch') for b in ('4','8','16','32','64','128','256') if kind=='splitbatch' or int(b)<=128):
            raise ValueError("Unsupported prefill attention "+self.prefill_batch)
        self.prefill_gqa=os.getenv("INK_PREFILL_GQA","cold_4096_16_std")
        self.prefill=os.getenv("INK_FASTER_PREFILL","0")=="1"
        self.nr=int(os.getenv("INK_RESIDENT","12"))
        if self.modes not in ("base","live","store","dense"):raise ValueError(self.modes)
        if not 0<=self.nr<=20:raise ValueError(self.nr)
        order=[*range(6,18),*range(6),18,19]
        self.resident=set(order[:self.nr])
        if self.imode and (self.modes!="store" or self.group or (self.rapid and not self.rapid.startswith("two_"))):
            raise ValueError("INT8 weights require split dispatch")
        if self.modes!='base':
            for idx in range(20):
                if idx in self.exact:
                    self.variants[idx]='base'
                    continue
                mode=self.modes if idx in self.resident else 'live'
                self.variants[idx]=mode
                self.prepare_weight(runner.engine,idx,mode)
        self.compact=os.getenv("INK_COMPACT","0")=="1"
        if self.compact:
            if not (self.rapid and os.getenv("INK_EDGES") and self.swa and self.modes=="store"
                and not self.exact and self.nr>=18 and set(os.getenv("INK_RAPID_DEPTHS","3").split(','))=={'2','3','4'}):
                raise ValueError("row elision requires every sliding visit to update the ring in-graph")
            runner.operator.compact_ring_rows=True
        print("INKLING decode",self.modes,self.nr,self.gstyle,self.rank,flush=True)
    def pack_attention(self,layers):


        from dataclasses import replace
        from device_attention import FULL_LAYERS
        for i,layer in layers.items():
            if i in FULL_LAYERS:continue
            q,*query=layer.query
            kp,*kv=layer.key_value
            both=torch.cat((q.cpu(),kp.cpu().reshape(-1,2304)),dim=0).to(self.device)
            cut=q.shape[0]
            qview=both[:cut]
            kvview=both[cut:].reshape(kp.shape)
            if not qview.is_contiguous() or not kvview.is_contiguous():raise RuntimeError(i)
            if not torch.equal(qview.cpu(),q.cpu()) or not torch.equal(kvview.cpu(),kp.cpu()):
                raise RuntimeError('invalid shared projection view')
            layers[i]=replace(layer,query=(qview,*query),key_value=(kvview,*kv))
            self.slide_pool[id(layers[i])]=both
    def quant_rows(self,idx,shared,tail,*,packed_key=None):
        packed,qg,rg,bank,out=tail
        def code(key,w):
            if key not in self.low_cache:
                mat=w.cpu().reshape(w.shape[0],-1).float()
                mx=127 if self.low in ("qi","li","lw") else 448
                scale=(mat.abs().amax(-1)/mx).clamp_min(1e-14).bfloat16()
                raw=(mat/scale.float()[:,None]).clamp_(-mx,mx)
                q=raw.round_().to(torch.int8) if mx==127 else raw.to(torch.float8_e4m3fn)
                self.low_cache[key]=(q.view(w.shape).to(self.device),scale.to(self.device))
            return self.low_cache[key]
        return (*code(packed_key if packed_key is not None else (idx,shared),packed),qg,rg,bank,*code((idx,None),out))
    def prepare_weight(self,e,idx,mode):
        g,b,*_=e.experts[idx]
        args=[g,b]
        for i in (2,6):
            w,s,m,r=e.experts[idx][i:i+4]
            gain=m.cpu()*1536*r.cpu()
            if i==2 and self.hybrid_first and mode=='store' and idx<18 and idx%6<4:
                self.native_up[idx]=(w,s.reshape(w.shape[:-1]),gain.to(self.device))
            if mode=='store' and self.imode:
                from intpack import intpack
                if torch.bfloat16 not in self.roots:self.roots[torch.bfloat16]=table(torch.bfloat16)
                args.extend(intpack(w,s,gain,self.roots[torch.bfloat16],self.device))
                continue
            divisor=8
            if mode=='store':
                side=os.getenv('INK_EXPAND_SIDE','both')
                bounds=os.getenv('INK_EXPAND_RANGE','0:20').split(':')
                if len(bounds)!=2 or not 0<=int(bounds[0])<int(bounds[1])<=20:raise ValueError(bounds)
                allowed={'both':(2,6),'up':(2,),'down':(6,)}
                target=int(bounds[0])<=idx<int(bounds[1]) and i in allowed[side]
                divisor=int(os.getenv('INK_EXPAND_DIV','8')) if target else 8
                if divisor not in (6,8,12):raise ValueError('expected INK_EXPAND_DIV 6, 8 or 12')
                if target and os.getenv('INK_EXPAND_FIT','0')=='1':
                    if divisor not in (6,12):raise ValueError('fit requires divisor 6 or 12')
                    gain*=divisor*(11.981411006684347/12.)
                else:gain*=divisor
            elif mode!='dense':gain*=8
            if mode=='live':
                args.extend([w,(s.cpu().float()/8).to(s.dtype).to(self.device)])
            else:
                dt=torch.bfloat16 if mode=='dense' else torch.float8_e4m3fn
                lutkey=(dt,divisor)
                if lutkey not in self.roots:self.roots[lutkey]=table(dt,divisor)
                args.append(expand(w,s,dt,self.roots[lutkey],self.device))
            args.append(gain.to(self.device))
        self.prepared[idx]=args
        if idx%4==3:print('expert cache',idx+1,time.monotonic(),flush=True)
    def program(self,mode,width):
        return self.image(f'{mode}_{width}')
    def image(self,key):
        if key not in self.programs:
            path=ROOT/'bin'/(key+'.runnable')
            data=path.read_bytes()
            manifest=json.loads((ROOT/'bin/sha.json').read_text())
            if key.startswith('directv56n'):manifest=self.distance
            if key.startswith('heal57_'):manifest=json.loads(Path(__file__).with_name('heal57.json').read_text())
            if key.startswith('valid56_'):manifest=json.loads(Path(__file__).with_name('pad56.json').read_text())
            if key.startswith('sealfour'):manifest=json.loads(Path(__file__).with_name('seals56.json').read_text())
            if sha256(data).hexdigest()!=manifest[key]:raise ValueError(key)
            image=ir.Runnable.deserialize(data)
            if image.expected_num_fusion!=8:raise ValueError(key)
            self.programs[key]=Runnable(image).to(self.device)
        return self.programs[key]
    def gate(self,idx):
        if idx not in self.pre_gates:
            w=self.prepared[idx][0].cpu().transpose(0,1).reshape(128,-1)[:,:2304].contiguous()
            self.pre_gates[idx]=w.to(self.device)
        return self.pre_gates[idx]
    def back_label(self):
        if self.rapidroute:return "rapidback_"+self.rapidroute+"_std"
        if self.exit:return 'fastback_'+self.exit+'_std'
        return "iback_1_"+self.imode if self.imode else "back_0_"+self.epolicy
    def expert(self,cap,idx,x,width):
        mode=self.variants[idx]
        if mode=='store' and self.imode:
            name=f'imoe_{width}_'+self.imode
            return cap.emit_runnable(self.image(name),(x,self.gate(idx),*self.prepared[idx][1:]),name)[0]
        if mode=='store' and width in self.batch_routers:
            name=self.batch_routers[width]
            if name.split("_")[0].endswith("a"):
                args=(x,self.gate(idx),*self.prepared[idx][1:])
            else:
                args=(x,*self.prepared[idx])
            if name in FOLDED and getattr(self,'_fold_ok',False):return LazyFold(FOLDED[name],args)
            return cap.emit_runnable(self.image(name),args,name)[0]
        if width==1 and mode=='store' and self.expert_name:
            op=self.image(self.expert_name)
            if self.expert_name.split('_')[0][-1] in 'csa':
                return cap.emit_runnable(op,(x,self.gate(idx),*self.prepared[idx][1:]),self.expert_name)[0]
            return cap.emit_runnable(op,(x,*self.prepared[idx]),self.expert_name)[0]
        op=self.program(mode,width)
        return cap.emit_runnable(op,(x,*self.prepared[idx]),mode+str(width))[0]
    def pick(self,cap,x,w):
        if (x.shape[0]==1 or os.getenv("INK_BS_SCREEN")=="1") and os.getenv("INK_SCREEN"):
            k,b=map(int,os.environ["INK_SCREEN"].split(","))
            key=f"small_{k}_{b}_fast" if x.shape[0]==1 else f"screen_{x.shape[0]}_{k}_{b}_fast"
            if os.getenv("INK_GUARD")=="1":
                key=f"safe_{x.shape[0]}_{k}_{b}_fast"
            fit=os.getenv('INK_HEAD_FIT','')
            slot=(k,fit)
            if slot not in self.screen:
                from output_channels import select
                ids,short=select(w,k,fit,ROOT)
                assert len(ids)==k and len(set(ids.tolist()))==k and 0<=int(ids.min())<=int(ids.max())<2304
                h,s=quant(short)
                self.screen[slot]=(ids.to(self.device),h.to(self.device),s.to(self.device),w.view(-1,2304))
            return cap.emit_runnable(self.image(key),(x,*self.screen[slot]),key)[0]
        if self.head is None:
            h,s=quant(w.cpu())
            args=(h.to(self.device),s.to(self.device),w.view(-1,2304))
            self.head=args
        width=x.shape[0]
        key="orig_1_fast" if width==1 else f'rank_{width}_fast'
        if width==1 and os.getenv('INK_AOT_HEAD','0')!='1':
            if key not in self.programs:
                self.programs[key]=compile_tcl(rerank,dict(T=1,D=2304,C=2,V=100096,Total=200192,Real=200058),torch.empty(1,2304,dtype=torch.bfloat16),*self.head,device=self.device)
            return cap.emit(self.programs[key],(x,*self.head),label="rank")[0]
        return cap.emit_runnable(self.image(key),(x,*self.head),f'rank{width}')[0]
    def slide(self,cap,shared,weights,q,k,v,pos,kh,vh,keys,vals):
        style=self.swa.split(',')[int(shared)] if ',' in self.swa else self.swa
        op,lead,tail,name=self.slide_args(shared,weights,style)
        return cap.emit_runnable(op,(q,k,v,pos,*lead,kh,vh,*tail,keys,vals),name)[0]
    def slide_args(self,shared,weights,style):
        key=style,id(weights),shared
        if key not in self.swa_values:
            kind,flags,policy=style.split('_')
            name=f'{kind}_{int(shared)}_{flags}_{policy}'
            fn=self.image(name)
            kp,kt,vt,kd,vd=weights.key_value
            packed,qg,rg,bank,out=weights.query
            if kind!='reference':
                w=int(kind[5:])
                bias=bank.cpu()
                order=(torch.arange(1024)[:,None]-torch.arange(w)[None,:])&1023
                bank=bias[order].contiguous().to(self.device)
            if kind.startswith('quick') and shared:
                if id(weights) in self.slide_pool:packed=self.slide_pool[id(weights)]
                else:packed=torch.cat((packed.cpu(),kp.cpu().reshape(-1,2304)),dim=0).to(self.device)
                lead=(kt,vt,kd,vd)
            else:
                lead=(kp,kt,vt,kd,vd)
            self.swa_values[key]=fn,lead,(packed,qg,rg,bank,out),name
        return self.swa_values[key]
    def window(self,cap,width,bank,qs,rs,sinks,raw_keys,raw_values,positions,taps,cache):
        w=min(width,16)
        key=(id(bank),'window',w)
        if key not in self.banks:
            order=(torch.arange(1024)[:,None]-torch.arange(w)[None,:])&1023
            self.banks[key]=(bank,bank.cpu()[order].contiguous().to(self.device))
        kh,vh,keys,values=cache
        flags='01' if width>=16 else ('10' if width==8 else '00')
        boundary=int(os.getenv('INK_WINDOW_REVERSE_MIN','16'))
        if boundary not in (16,32,64,128,256,512,1024):raise ValueError('invalid reverse attention minimum')
        if width>=boundary and os.getenv('INK_WINDOW_REVERSE')=='1':flags='11'
        if width in (4,8) and os.getenv('INK_TINY_ORDER'):
            flags=os.environ['INK_TINY_ORDER']
            if flags not in ('00','01','10','11'):raise ValueError('unknown ring order')
        schedule=os.getenv('INK_WINDOW_POLICY','std') if width==int(os.getenv('INK_WINDOW_ROWS','0')) else 'std'
        if schedule not in ('std','slim','overlap'):raise ValueError(schedule)
        variant='window'
        if width==int(os.getenv('INK_WINDOW_ROWS','0')) and os.getenv('INK_WINDOW_KERNEL'):
            variant=os.environ['INK_WINDOW_KERNEL']
            if variant not in ('ringp','ringq','ringboth') or (width,flags)not in ((256,'11'),(512,'01'),(1024,'01')):
                raise ValueError('unsupported sliding prefill kernel '+variant)
        name=f'{variant}_{width}_{flags}_{schedule}'
        args=(qs,rs,sinks,raw_keys,raw_values,positions,taps[0],taps[1],kh,vh,self.banks[key][1],keys,values)
        return cap.emit_runnable(self.image(name),args,name)[0]
    def recent_plan(self,start,width):
        threshold=int(os.getenv('INK_WIDE_FROM','0'))
        if threshold:
            if (threshold<4096 or threshold%512 or threshold>=131072 or self.edge_plan or
                self.prefill_batch!='splitbatch_256_16_std' or os.getenv('INK_RESIZE_PREFILL')!='1' or
                os.getenv('INK_PAST')!='vboth_256_16_early' or os.getenv('INK_FRONTIER_KERNEL')!='edgevpm_256_16_std'):
                raise ValueError('unsupported 512-row prefill strategy')
            if start>=threshold and start%512==0 and width in (512,1024):
                return ('wide512',)
        if not self.edge_plan or width % 256 or self.prefill_batch != "splitbatch_256_16_std":
            return ()

        def tile(at):
            span=at+256-4096*max(0,(at-1023)//4096)
            if span<=1024 or 4096<span<=5120:return 1024
            if span<=2048:return 2048
            return 4096
        return tuple(tile(at) for at in range(start,start+width,256))
    def sample_history(self,cap,label):
        return bool(self.keep_old and (label=='directrest_slim' or label.startswith('directv56n')) and (not hasattr(cap,'end_by_table') or hasattr(cap,'row56')))
    def match_request(self,request):
        state=request.state.attention
        n=request.prompt_length
        if n<128*256+96 or len(request.tokens)<n or hasattr(state,'query56'):
            return
        state.query56=request.tokens[:n]
    def host_tables(self,state,label):
        from endviews import distance_plan
        from phrase48 import inventory,promote
        if label=='directrest_slim':available=448
        else:available=int(label.split('v56n')[1].split('a')[0])
        if state.page_table is None or not available<=len(state.pages)<=512:raise ValueError('incomplete prefix')
        prior56=getattr(state,'chosen56',None)
        if not prior56 or prior56[0]!=available:
            t=time.perf_counter_ns()
            name=os.environ['INK_OLD_PAGES']
            if available==128:name="32n96r01234567"
            masks=distance_plan(name,available)[-1]
            query=getattr(state,'query56',())
            selected=inventory(query,limit=self.match_count,available=available) if self.match_count else []
            changed=promote(masks,name,selected,available=available)
            index=torch.tensor(changed,dtype=torch.long).reshape(-1)
            state.chosen56=(available,index)
            if os.getenv("INK_KV_DIAG")=="1":print("INKLING history table",available,len(query),len(selected),(time.perf_counter_ns()-t)/1e6,flush=True)
        index=state.chosen56[1]
        prior=getattr(state,'history_pages',None)
        if prior is None or prior[0] is not state.page_table or prior[1] is not index:
            logical=torch.tensor(state.pages+[0]*(512-len(state.pages)),dtype=torch.int32)
            packed=logical.index_select(0,index).reshape(-1,32,16)
            state.history_pages=(state.page_table,index,packed.to(self.device))
        return state.history_pages[2]
    def history_table(self,cap,tab):
        if hasattr(cap,"row56"):
            slot=cap.phases56[id(tab)]
            assert slot<8
            cap.phases56[id(tab)]+=1
            return cap.view(cap.row56[id(tab)],(32,16),(16,1),self.old_order[slot]*512)
        if not hasattr(cap,'sampled_tables'):
            cap.sampled_tables={}
            cap.history_layer=0
        phase=self.old_order[cap.history_layer]
        cap.history_layer+=1
        key=(id(tab),phase)
        if self.old_host:
            return cap.view(cap.host_pages,(32,16),(16,1),phase*512)
        if key not in cap.sampled_tables:
            kernel="tabvec_slim"
            cap.sampled_tables[key]=cap.emit_runnable(self.image(kernel),(tab,self.pick_old[phase]),kernel)[0]
        return cap.sampled_tables[key]
    def prefill_rows(self,cap,q,r,s,bank,positions,pos,tab,orig,k,v,edge=4096):
        name=self.prefill_batch
        if os.getenv("INK_RESIZE_PREFILL")=="1" and name.startswith("splitbatch_"):
            profile=name.rsplit('_',1)[-1] if q.shape[0]>=256 else 'std'
            name=f"splitbatch_{q.shape[0]}_16_{profile}"
        w=int(name.split('_')[2])
        key=(id(bank),w)
        if key not in self.banks:
            self.banks[key]=(bank,groupbank(bank.cpu(),w).to(self.device))
        packed=self.banks[key][1]
        if name=='splitbatch_512_16_std':
            if not int(os.getenv('INK_WIDE_FROM','0')) or q.shape[0]!=512:raise ValueError('wide query rows')
            old,recent='boost1024_512_16_early','widevpb_512_16_std'
            front=cap.emit_runnable(self.image(old),(q,s,positions[:1],tab,k,v),old)
            return cap.emit_runnable(self.image(recent),(q,r,packed,positions,pos,tab,orig,k,v,*front),recent)
        if name.startswith('splitbatch_'):
            old=name.replace('splitbatch','oldbatch')
            broad=os.getenv('INK_BROAD','')
            if broad and name in ('splitbatch_128_16_std','splitbatch_256_16_std'):
                if broad!='2':raise ValueError('expected 8192-token history')
                old=old.replace('oldbatch','broad2')
            recent=name.replace('splitbatch','tailbatch')
            if edge in (1024,2048) and name=='splitbatch_256_16_std':
                recent=f'edge{edge}_256_16_std'
            frontier=os.getenv('INK_FRONTIER','')
            if frontier and q.shape[0]==128 and name=='splitbatch_128_16_std' and self.prefill_batch.startswith('splitbatch_128_'):
                if frontier not in ('512','1024','2048') or self.edge_plan:raise ValueError('unsupported 128-row strategy')
                recent=f'edgemid{frontier}_128_16_std'
            if frontier and q.shape[0]==256 and name=='splitbatch_256_16_std':
                if frontier not in ('256','512','1024','2048') or self.edge_plan:
                    raise ValueError('unsupported mixed tail strategy')
                recent=f'edgemid{frontier}_256_16_std'
            alternative=os.getenv('INK_FRONTIER_KERNEL','')
            if alternative and name=='splitbatch_256_16_std' and q.shape[0]==256:
                alg,count,pack,policy=alternative.split('_')
                if (frontier!='256' or alg not in ('edgevpa','edgevpb','edgevpm','edgevpk','edgevpn') or count!='256'
                    or pack!='16' or policy not in ('early','std','overlap') or self.prefill_batch!='splitbatch_256_16_std' or self.edge_plan):
                    raise ValueError('unsupported recent attention kernel '+alternative)
                recent=alternative
            pv=os.getenv('INK_PAST','')
            if pv.startswith(('vprob_','vboth_','vquery_','later_','soft_','quick_','faster_','brief_','round_','thin_','drops_')):
                alg,count,pack,policy=pv.split('_')
                if pack!='16' or count!='256' or policy not in ('std','early','overlap') or self.prefill_batch!='splitbatch_256_16_std':
                    raise ValueError('unsupported prefill attention projection '+pv)
                if q.shape[0]==int(count):old=pv
            elif q.shape[0]==128 and pv:
                if os.getenv('INK_PAST') not in ('pastfast_128_16_std','pastprecise_128_16_slim','oldbatch_128_16_early','oldbatch_128_16_overlap','oldbatch_128_16_tunequeue'):raise ValueError("invalid prefix kernel")
                old=os.environ['INK_PAST']
            front=cap.emit_runnable(self.image(old),(q,s,positions[:1],tab,k,v),old)
            return cap.emit_runnable(self.image(recent),(q,r,packed,positions,pos,tab,orig,k,v,*front),recent)
        return cap.emit_runnable(self.image(name),(q,r,s,packed,positions,pos,tab,orig,k,v),name)
    def attention(self,cap,op,args,prefill=False,bridge=""):
        q,r,s,bank,pos,tab,orig,k,v=args
        c=tab.shape[0]
        n=k.shape[0]
        typ=self.prefill_gqa if prefill else self.gstyle
        if typ.startswith("matched_"):
            if n==2177:
                w=int(typ.split('_')[1])
                key=(id(bank),w)
                if key not in self.banks:self.banks[key]=(bank,groupbank(bank.cpu(),w).to(self.device))
                return cap.emit_runnable(self.image(typ),(q,r,s,self.banks[key][1],pos,tab,orig,k,v),typ)[0]
            typ="4096x4096"
        if typ.split('_')[0].removesuffix('late') in ('cold','piped','fnative','fval','fkey','recover','twov','twoboth'):
            a,b,w,policy,*rest=typ.split('_')
            late=a.endswith('late')
            if late:a=a[:-4]
            hotpol=rest[0] if rest else 'fast' 
            if n==2177:
                cold=self.image(f'{a}_4096_{b}_16_{policy}')
                if late:
                    hot=self.image(f'late_4096_{b}_{hotpol}')
                    initial=cap.emit_runnable(cold,(q,s,pos,tab,k,v),"prefix_gqa")
                    return cap.emit_runnable(hot,(q,r,bank,pos,tab,orig,k,v,*initial),"late_gqa")[0]
                hot=self.image(f'hot_4096_{b}_{w}_{hotpol}')
                key=(id(bank),int(w))
                if key not in self.banks:
                    self.banks[key]=(bank,groupbank(bank.cpu(),int(w)).to(self.device))
                last=getattr(cap,'end_attention',None)
                if hasattr(cap,'end_by_table'):last=cap.end_by_table[id(tab)]
                if last and not prefill and last[0].startswith("direct"):
                    if a!="recover" or (bridge not in ("seal","long") and not (hasattr(cap,"end_by_table") and os.getenv("INK_BATCH_LONG")=="1")):
                        raise ValueError("fixed page count requires sealed FP8 attention")
                    kernel=last[0]
                    if self.sample_history(cap,kernel):
                        tab=self.history_table(cap,tab)
                        if kernel=='directrest_slim':kernel=self.old_name
                    args=(q,r,self.banks[key][1],*last[1],k,v,s,pos,tab)
                    if bridge=='long':
                        if last[0]!='directrest_slim':raise ValueError('long bridge requires 448 prefix pages')
                        return args
                    return cap.emit_runnable(self.image(kernel),args,kernel)[0]
                if last and not prefill and last[0]=='mask_4_1_std' and a=='recover' and bridge in ('seal','fuse'):
                    args=(q,r,self.banks[key][1],*last[1],k,v,s,pos,tab)
                    if bridge=='fuse':return args
                    name='sealrecover_0_std'
                    return cap.emit_runnable(self.image(name),args,name)[0]
                initial=cap.emit_runnable(cold,(q,s,pos,tab,k,v),"prefix_gqa")
                if last and not prefill:
                    name,tail_args=last
                    terminals=(q,r,self.banks[key][1],*tail_args,k,v,*initial)
                    if bridge=='end' and name=='mask_4_1_std':return terminals
                    return cap.emit_runnable(self.image(name),terminals,name)[0]
                return cap.emit_runnable(hot,(q,r,self.banks[key][1],pos,tab,orig,k,v,*initial),"suffix_gqa")[0]
            typ=f'4096x{b}'
        step,bulk=map(int,typ.split('x'))
        count=op.max_context//step
        assert op.max_context==131072 and c==32 and step>=1024 and bulk%step==0 and op.max_context%bulk==0
        tab=tab.reshape(count,step//256)
        key=n,typ
        if key not in self.gqa:
            self.gqa[key]=(None,torch.arange(count,dtype=torch.int32).mul_(step).to(self.device))
        kernel,origins=self.gqa[key]
        inputs=(q,r,s,bank,pos,tab,origins,k,v)
        if kernel is None:
            dims=dict(H=8,G=3,D=128,T=1,C=count,KVType=op.kv_type,P=step//256,N=n,A=256,R=16,E=1025)
            const=dict(step=step,bulk=bulk,ratio=bulk//step)
            kernel=compile_tcl(streaming,dims,*inputs,device=self.device,constexpr=const,compiler_config=config())
            self.gqa[key]=(kernel,origins)
        return cap.emit(kernel,inputs,label='stream')[0]
