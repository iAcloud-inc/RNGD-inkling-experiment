import os

def group_decode(owner,shadow,cap,state):
    if os.getenv('INKLING_CROSS_GROUP')!='12' or shadow._region!='joint':
        raise RuntimeError("grouped path needs 12-way controller and joint traversal")
    blocks={}
    selected=owner.group
    for slot in [0,6,12,18,24,30,36,42]:
        if selected!='all' and str(slot) not in selected.split(','):continue
        ix=slot if slot<24 else 6+((slot-24)%12)
        tag='first' if ix==0 else 'final' if ix==18 else 'gate' if slot>=24 else 'plain'
        modes={owner.variants.get(x) for x in range(ix,min(20,ix+5))}
        if len(modes)!=1:continue
        mode=modes.pop()
        if mode not in ('store','live') or (tag in ('plain','gate') and mode!='store'):continue
        blocks[slot]=mode+tag+str(ix)+'_'+owner.blockpolicy
    if not blocks:raise ValueError("no selected regions match the pre-expanded weights")
    overlap={slot+offset for slot in blocks for offset in range(1,5)}
    visit=shadow._layer
    cross=shadow.ops.cross_pass
    rows=None
    def capture_cross(completed,last,query):
        nonlocal rows
        out=cross(completed,last,query)
        rows=out.reshape(12,4,2304)
        return out
    shadow.ops.cross_pass=capture_cross
    refs=cap.single_refs
    def grouped(i,slot,hidden,completed,st,messages=None,*,first_input=None):
        if slot in overlap:return hidden,completed
        if slot not in blocks:
            join=shadow._join_ordinary
            if slot+1 in blocks:shadow._join_ordinary=False
            try:return visit(i,slot,hidden,completed,st,messages,first_input=first_input)
            finally:shadow._join_ordinary=join
        if shadow._next_attention is not None or completed!=i//6:raise RuntimeError((i,slot,completed))
        args=[hidden,first_input] if i==0 else [hidden,*st.completed[:completed]]
        for offset in range(5):
            j=i+offset
            z=slot+offset
            address=3+6*z
            kh,vh,k,v=refs[address:address+4]
            w=st.operator.base.weights[j]
            p=shadow.layers[j]
            ex=owner.prepared[j] if j<20 else shadow.experts[j]
            norm=p['stack_norms'] if messages is None else p['qkv_norms']
            args.extend((p['aq'] if j else shadow.layers[1]['aq'],norm,refs[0],*w.key_value,kh,vh,*w.query,k,v,
                         st.conv[z][0],p['conv'][0],shadow.valid if j%6 else shadow.drop_residual,p['mq'],p['mlp_norm'],*ex,
                         st.conv[z][1],p['conv'][1]))
            if messages is not None:
                args.extend((rows[j-6].reshape(1,4,2304),*p['paired_qkv'],*p['mlp_gate_pair']))
        tag=blocks[slot]
        y,done=cap.emit_runnable(owner.image(tag),args,tag)
        st.completed[completed]=done
        return y,completed+1
    shadow._layer=grouped

def join_layer(owner,shadow,cap):
    """Single sliding visits use the same mutable KV operands as five-visit groups."""
    if owner.group:raise ValueError("choose a single grouping policy")
    schedule,policy=owner.rapid.split('_')
    if schedule not in ('one','two','chain2','chain4'):raise ValueError(owner.rapid)
    depths=set(int(n) for n in os.getenv('INK_RAPID_DEPTHS','3').split(','))
    if not all(n in (2,3,4) for n in depths):raise ValueError(depths)
    refs=cap.single_refs
    previous=shadow._layer
    selected={i for i in range(18) if 0<i%6<5 and i//6+2 in depths and owner.variants.get(i)=='store'}
    count=int(schedule[-1]) if schedule.startswith('chain') else 1
    rows=None
    if count>1:
        if os.getenv("INKLING_CROSS_GROUP")!="12":raise ValueError("chains need all 12 controller rows")
        selected={i for i in selected if all(j in selected for j in range(i-i%6+1,i-i%6+5))}
        cross=shadow.ops.cross_pass
        def cache_cross(*a):
            nonlocal rows
            result=cross(*a)
            rows=result.reshape(12,4,2304)
            return result
        shadow.ops.cross_pass=cache_cross
    edges=os.getenv('INK_EDGES',"")
    boundaries={0,6,12,18,19,20,21,22} if edges else set()
    ahead={}
    for key in filter(None,os.getenv('INK_PRIOR','').split(',')):
        depth,style,option=key.split('=')
        if int(depth) not in (3,4) or style not in ('blend','follow','dot','combine','leading') or option not in ('std','overlap','early','slim'):
            raise ValueError('invalid recurrent AttnRes schedule '+key)
        k='orderxpitchrecur_'+depth+'_std'
        if k in ahead:raise ValueError('overlapping AttnRes schedules')
        ahead[k]='prior'+style+'recur_'+depth+'_'+option
    edge_modes={}
    for item in filter(None,os.getenv('INK_EDGE_Q','').split(',')):
        kind,method=item.split('=')
        if edges!='std' or os.getenv('INK_POS')!='pin,hoist' or owner.low or method not in (('std','overlap','slim') if kind.startswith(('nv','mx')) else ('std','overlap')):
            raise ValueError('invalid edge projection '+item)
        for alias,shared,which in [('plain',True,(0,6,12,18)),('recur',False,(6,12)),('nv',True,(19,20)),('mx',True,(21,22))]:
            for i in which:
                if kind in (alias,alias+str(i)):
                    if (i,shared) in edge_modes:raise ValueError('repeated edge '+item)
                    edge_modes[i,shared]=method
        if kind not in ('plain','recur','plain0','plain6','plain12','plain18','recur6','recur12','nv','nv19','nv20','mx','mx21','mx22'):
            raise ValueError('unknown edge projection '+item)
    low=owner.low_layers & selected if getattr(owner,"low","") else set()
    low_joint=owner.low in ('li','lw','lf','ld','lb')
    if low_joint and (os.getenv("INK_JOIN")!="std" or not owner.low_layers.issubset(selected)):
        raise ValueError('joint compressed projections require complete standard visits')
    if low and schedule!="two":raise ValueError("low precision front requires two kernels per visit")
    prefixes=os.getenv('INK_POS','').split(',')
    if prefixes==['']:
        prefixes=('','')
        plan=(refs[0],)
    else:
        if len(prefixes)!=2 or schedule!="two" or policy!="std" or (low and not low_joint) or owner.front_policy:
            raise ValueError("position reuse requires standard paired kernels")
        plan=cap.emit_runnable(owner.image("position_plan"),(refs[0],),"position_plan")
    def parts(i,slot,st,messages,first_input=None):
        a=3+6*slot
        kh,vh,k,v=refs[a:a+4]
        w=st.operator.base.weights[i]
        shared=messages is None
        p=shadow.layers[i]
        norm=p['stack_norms'] if shared else p['qkv_norms']
        style='quick16_01_std' if shared else 'quick16_11_std'
        _,lead,tail,_=owner.slide_args(shared,w,style)
        if i in low:tail=owner.quant_rows(i,shared,tail)
        elif (i,shared) in edge_modes:
            from alignedweights23 import aligned
            packed_key=('edge',i,shared)
            if packed_key not in owner.low_cache:
                matrix=aligned(tail[0].cpu(),'align23' if shared else 'pitch29')
                tail=(matrix,*tail[1:])
            tail=owner.quant_rows(i,shared,tail,packed_key=packed_key)
        elif i in selected and stripes[int(not shared)]:
            from stripeweights import reorder
            policy=stripes[int(not shared)]
            key=(i,shared,policy)
            if policy in narrow and os.getenv("INK_CPU_PACK")=="1":
                from alignedweights23 import aligned

                fmt='pitch29' if policy=='orderxpitch' else 'align23' if shared else 'order23'
                packed_key=key if fmt=='pitch29' else (i,shared)
                if packed_key not in owner.low_cache:
                    matrix=aligned(tail[0].cpu(),fmt)
                    tail=(matrix,*tail[1:])
                tail=owner.quant_rows(i,shared,tail,packed_key=packed_key)
            else:
                if key not in owner.stripes:
                    if policy.endswith("23") or policy in narrow or policy in routed:
                        from alignedweights23 import aligned
                        fmt=('align23' if shared else 'order23') if policy in narrow or policy in routed else policy
                        owner.stripes[key]=aligned(tail[0],fmt)
                    else:owner.stripes[key]=reorder(tail[0],8)
                tail=(owner.stripes[key],*tail[1:])
                if policy in narrow:
                    tail=owner.quant_rows(i,shared,tail)
        init=[first_input] if i==0 else [p['aq'],norm]
        args=[*init,*plan,*lead,kh,vh,*tail,k,v,st.conv[slot][0],p['conv'][0],
            shadow.valid if i%6 else shadow.drop_residual,p['mq'],p['mlp_norm']]
        if not shared:args.extend((messages,*p['paired_qkv'],*p['mlp_gate_pair']))
        weights=None
        if owner.variants.get(i)=='store':
            weights=[owner.gate(i),*owner.prepared[i][1:],st.conv[slot][1],p['conv'][1]]
        return args,weights
    full=os.getenv('INK_FULL',"") if getattr(cap,"enable_spans",False) else ""
    bridge=set(filter(None,os.getenv("INK_BRIDGE","").split(",")))
    if bridge-set(("before","after","seal","end","fuse")) or (bridge and owner.exit!='111'):
        raise ValueError("invalid full attention join")
    spans={5,11,17} if full and 'before' in bridge else set()
    span_q=os.getenv('INK_SPAN_Q',',').split(',')
    if len(span_q)!=2 or any(k not in ('','compact','adjust','routed') for k in span_q):
        raise ValueError('INK_SPAN_Q needs an entry and an exit policy')
    if any(span_q) and full and (full!='std' or bridge!={'before','after','seal'}):
        raise ValueError('Unsupported attention bridge for span quantization')
    seals={}
    for entry in filter(None,os.getenv('INK_SEAL_JOIN','').split(',')):
        kind,method=entry.split('=')
        if kind not in ('linear2','linear3','linear4','cycle3','cycle4') or method not in ('std','slim') or kind in seals:
            raise ValueError('invalid attention+expert schedule '+entry)
        seals[kind]=method
    midseals={}
    for entry in filter(None,os.getenv('INK_SEAL_MID','').split(',')):
        kind,method=entry.split('=')
        if kind not in ('linear2','linear3','linear4','cycle3','cycle4') or method not in ('std','slim') or kind in midseals:
            raise ValueError('invalid attention+expert schedule '+entry)
        midseals[kind]=method
    extensions=set(filter(None,os.getenv("INK_FINAL","").split(",")))
    if extensions-set(("nv","mx","last","finish")):raise ValueError("invalid final expert plan")
    if extensions and (edges!="std" or prefixes!=["pin","hoist"] or os.getenv("INK_MX")!="fast"):
        raise ValueError("final projections require paired visits and MXFP8 decode")
    if "nv" in extensions and not all(owner.variants.get(i)=='live' for i in (18,19)):
        raise ValueError("last two NVFP4 layers must use packed weights")
    late_joins=set()
    if 'nv' in extensions:late_joins.update((19,20))
    if 'mx' in extensions:late_joins.update((21,22))
    if full and 'last' in extensions:late_joins.add(23)
    if any(i>=19 and i not in late_joins for i,shared in edge_modes):
        raise ValueError("tail precision needs the corresponding fused expert")
    def full_span(i,slot,x,completed,st,msg):
        nonlocal pending
        if shadow._next_attention is not None:raise RuntimeError("unexpected next input at full attention")
        a=3+6*slot
        pos,table,origins=refs[:3]
        kh,vh,keys,values,key,value=refs[a:a+6]
        w=st.operator.base.weights[i]
        packed,q_scale,r_scale,bank,out=w.query
        p=shadow.layers[i]
        name="linear" if msg is None else "cycle"
        tag=name+f'in_{completed+1}_{full}'
        gains=p["stack_norms"] if msg is None else p["qkv_norms"]
        args=[x,*st.completed,p["aq"],gains]
        if msg is not None:args.extend((msg,*p['paired_qkv']))
        args.extend((pos,*w.key_value,kh,vh,packed,q_scale,r_scale,key,value))
        mode_in,mode_out=span_q if i in spans else ('','')
        compressed=('compact','adjust')
        if mode_in in compressed or mode_out in compressed:
            packed8,scale_q,_,_,_,out8,scale_o=owner.quant_rows(f'full{i}',False,w.query)
        if pending is not None:
            if mode_in in compressed:args[-5:-4]=[packed8,scale_q]
            tag='mxlast_std'  if i==23 else mode_in+'before'+name+f'_{completed+1}_{full}'
            x,q,r,sink,gate=cap.emit_runnable(owner.image(tag),[*pending[1],*args[1:]],tag)
            pending=None
        else:
            q,r,sink,gate=cap.emit_runnable(owner.image(tag),args,tag)
        last=getattr(cap,"end_attention",None)
        ending=bool('end' in bridge and owner.variants.get(i)=="store" and last and last[0]=="mask_4_1_std")
        fusion=bool('fuse' in bridge and owner.gstyle=='recover_16384_16_std_std' and owner.variants.get(i)=="store"
                    and last and last[0]=="mask_4_1_std")
        seal=seals.get(name+str(completed+1))
        merged=bool(seal and mode_out in ('routed','adjust') and owner.variants.get(i)=="store" and last and
                    last[0]=='directrest_slim' and owner.gstyle=='recover_16384_16_std_std' and full=='std' and 'seal' in bridge)
        midseal=midseals.get(name+str(completed+1))
        midmerge=bool(midseal and mode_out=='routed' and owner.variants.get(i)=="store" and last and
                      last[0]=='mask_4_1_std' and owner.gstyle=='recover_16384_16_std_std' and full=='std' and
                      'seal' in bridge and 'after' in bridge and not fusion and not ending)
        policy='long' if merged else 'fuse' if fusion or midmerge else 'end' if ending else 'seal' if 'seal' in bridge else ''
        attended=owner.attention(cap,st.operator,(q,r,sink,bank,pos,table,origins,keys,values),bridge=policy)
        tag=name+f'out_{completed+1}_{full}'
        args=[attended,gate,out,x,st.conv[slot][0],p["conv"][0],shadow.valid,*st.completed,p['mq']]
        if msg is not None:args.extend((msg,*p["mlp_gate_pair"]))
        args.append(p["mlp_norm"])
        if owner.variants.get(i)=="store":
            tail=[owner.gate(i),*owner.prepared[i][1:],st.conv[slot][1],p['conv'][1]]
            if fusion or ending or 'after' in bridge:
                if fusion or ending:args=[*attended,*args[1:]]
                if fusion:
                    tag='fuse'+name+f'_{completed+1}_'+('std' if msg is not None else 'slim')
                else:tag=('end' if ending else 'after')+name+f'_{completed+1}_{full}'
                if mode_out:
                    if fusion or ending:raise ValueError('incompatible exit graph')
                    if mode_out in compressed:args[2:3]=[out8,scale_o]
                    tag=mode_out+tag
                if midmerge:
                    args=[*attended,*args[1:]]
                    tag='sealmid'+name+f'_{completed+1}_{midseal}'
                elif merged:
                    args=[*attended,*args[1:]]
                    prefix='sealroute' if mode_out=='routed' else 'sealquant'
                    if owner.sample_history(cap,last[0]):
                        if mode_out!='routed' or not owner.old_fusion:raise ValueError('sampled exit mismatch')
                        prefix=owner.old_fusion
                    tag=prefix+name+f'_{completed+1}_{seal}'
                h,=cap.emit_runnable(owner.image(tag),[*args,*tail],tag)
            else:
                skip,act=cap.emit_runnable(owner.image(tag),args,tag)
                h,=cap.emit_runnable(owner.image(owner.back_label()),[skip,act,*tail],owner.back_label())
        elif i==23 and 'finish' in extensions:
            tag='mxfinish_std'
            h,=cap.emit_runnable(owner.image(tag),[*args,*shadow.experts[i],st.conv[slot][1],p['conv'][1]],tag)
        else:
            skip,act=cap.emit_runnable(owner.image(tag),args,tag)
            y=shadow._expert_forward(i,act)
            h=shadow.ops.fixed_mlp_output(skip,y,st.conv[slot][1],p['conv'][1])
        return h,completed
    join=os.getenv("INK_JOIN","")
    allowable=set(int(n) for n in os.getenv("INK_JOIN_DEPTHS","2,3,4").split(","))
    if join and (prefixes!=['pin','hoist'] or owner.exit!='111' or not edges or schedule!='two'):
        raise ValueError("joint visits need the reduced exit and shared ring indices")
    if join and join not in ('std','slim','fast'):raise ValueError(join)
    routes=os.getenv('INK_JOIN_ROUTE',',').split(',')
    if len(routes)!=2 or any(i not in ('','20','21','31') for i in routes):
        raise ValueError('invalid join route')
    stripes=os.getenv('INK_STRIPE',',').split(',')
    narrow=('fast24','mul24','fix24','wide24','mul24unit31','fix24unit31','mul24fast31','fix24fast31','orderxflat','orderxpitch')
    if 'orderxpitch' in stripes and os.getenv('INK_CPU_PACK')!='1':raise ValueError('pitch29 requires CPU weight layout')
    routed={family+'rg'+flavor+'31' for family in ('align','order') for flavor in ('unit','fast')}
    if len(stripes)!=2 or not all(v in ('','stripeh','stripek','align23','order23','alignout23',*narrow) or
                                  (v in routed and v.startswith(('align','order')[i]) and os.getenv("INK_STRIPE_POL")=='std')
                                  for i,v in enumerate(stripes)):raise ValueError(stripes)
    if any(v in narrow for v in stripes) and (os.getenv("INK_STRIPE_POL")!='std' or owner.low):
        raise ValueError('row-quantized aligned graphs require standard policies')
    if any(stripes) and (not join or not edges or low or count!=1 or allowable!={2,3,4}):raise ValueError('invalid grouped head graph')
    paired=os.getenv('INK_PAIRS','0')=='1'
    if owner.hybrid_first and (paired or stripes[0] not in ('align23','alignrgunit31','mul24') or owner.imode or os.getenv("INK_STRIPE_POL")!='std'):
        raise ValueError("NVFP4 up projection requires unpaired standard aligned sliding visits")
    if paired and stripes[0] not in ('','stripek','align23'): raise ValueError('unsupported paired projection')
    if paired and (join!='std' or low or routes[0]!='31'):
        raise ValueError('plain pairs require the standard route-31 graph')
    locality=os.getenv('INK_HEAD_LOCAL',',').split(',')
    if len(locality)!=2 or not all(k in ('','cut','rail') for k in locality):
        raise ValueError('invalid sliding head policy')
    duo=None
    pending=None
    def finish(i,completed,part,weights):
        nonlocal pending
        if i+1 in spans or (join and i+1 in selected and completed+1 in allowable):
            if pending is not None:raise RuntimeError("occupied joint input")

            pending=(i+1,tuple(part)+tuple(weights))
            return pending
        name=owner.back_label()
        h,=cap.emit_runnable(owner.image(name),[*part,*weights],name)
        return h
    def wrapped(i,slot,hidden,completed,st,messages=None,*,first_input=None):
        nonlocal pending,duo
        if duo is not None:
            if hidden is not duo or i!=duo[0] or messages is not None or pending is not None:
                raise RuntimeError("unexpected second layer of pair")
            head,weights=parts(i,slot,st,messages)
            args=[*duo[1],*duo[2],*head[:2],*head[7:]]
            duo=None
            label={'':'multi','stripek':'multiloc','align23':'multipad'}[stripes[0]]+f'2plain_{completed+1}_std'
            part=cap.emit_runnable(owner.image(label),args,label)
            return finish(i,completed,part,weights),completed
        if pending is not None and not (hidden is pending and i==pending[0] and (i in selected or i in spans or i in late_joins)):
            raise RuntimeError("unexpected cross-layer graph input")
        if full and i%6==5:return full_span(i,slot,hidden,completed,st,messages)
        if i in boundaries:
            if shadow._next_attention is not None:raise RuntimeError("double attention at boundary")
            head,weights=parts(i,slot,st,messages,first_input)
            args=[hidden,*st.completed,*head]
            if i%6:
                label=prefixes[0]+f'plaintail_{completed}_{edges}'
                if pending is not None:
                    cut=edge_modes.get((i,True))
                    label=('nv' if i<=20 else 'mx')+('cutnext_'+cut if cut else 'next_std')
                    args=[*pending[1],*args[1:]]
                    pending=None
                skip,act=cap.emit_runnable(owner.image(label),args,label)
            else:
                cut=edge_modes.get((i,messages is None))
                label=('cut' if cut else prefixes[int(messages is not None)])+('plainedge' if messages is None else 'recuredge')+f'_{completed}_{cut or edges}'
                done,skip,act=cap.emit_runnable(owner.image(label),args,label)
                st.completed[completed]=done
                completed+=1
            if i+1 in late_joins or (20<=i<=22 and 'mx' in extensions):
                weights=([owner.gate(i),*owner.prepared[i][1:]] if i<20 else list(shadow.experts[i]))
                args=(skip,act,*weights,st.conv[slot][1],shadow.layers[i]['conv'][1])
                if i+1 in late_joins:
                    pending=(i+1,args)
                    h=pending
                else:
                    label='mxstep_std'
                    h,=cap.emit_runnable(owner.image(label),args,label)
            elif weights is None:
                transformed=shadow._expert_forward(i,act)
                h=shadow.ops.fixed_mlp_output(skip,transformed,st.conv[slot][1],shadow.layers[i]['conv'][1])
            else:
                h=finish(i,completed,(skip,act),weights)
            return h,completed
        if i not in selected:
            old=shadow._join_ordinary
            if i+1 in selected or i+1 in boundaries or (full and i%6==4):shadow._join_ordinary=False
            try:return previous(i,slot,hidden,completed,st,messages,first_input=first_input)
            finally:shadow._join_ordinary=old
        if shadow._next_attention is not None:raise RuntimeError("input already fused")
        if (i%6-1)%count:return hidden,completed
        shared=messages is None
        args=[hidden,*st.completed]
        if count>1:
            for j in range(count):
                msg=None if shared else rows[i+j-6].reshape(1,4,2304)
                head,tail=parts(i+j,slot+j,st,msg)
                args.extend(head)
                args.extend(tail)
            label=('plain' if shared else 'recur')+f'{count}_{completed+1}_'+policy
            h,=cap.emit_runnable(owner.image(label),args,label)
            return h,completed
        head,weights=parts(i,slot,st,messages)
        args.extend(head)
        label=prefixes[int(not shared)]+('plain' if shared else 'recur')+('front' if schedule=='two' else '')+f'_{completed+1}_'+policy
        if i in low:label=owner.low+label
        elif owner.front_policy and completed==2 and schedule=='two':
            label=label.rsplit('_',1)[0]+'_'+owner.front_policy
        if schedule=='one':
            h,=cap.emit_runnable(owner.image(label),[*args,*weights],label)
        else:
            if pending is not None:
                route=routes[int(not shared)]
                custom=locality[int(not shared)]
                join_op=owner.low if i in low else custom or (('select'+route) if route else 'joint')
                label=join_op+('plain' if shared else 'recur')+f'_{completed+1}_{join}'
                args=[*pending[1],*args[1:]]
                pending=None
                if stripes[int(not shared)]:
                    label=stripes[int(not shared)]+('plain' if shared else 'recur')+f'_{completed+1}_'+os.getenv("INK_STRIPE_POL","slim")
                if label in ahead:label=ahead[label]
                if getattr(cap,'ring_full',False) and label.startswith('orderxpitchrecur_'):
                    label=label.replace('orderxpitchrecur_', 'planepastrecur_')
                if owner.hybrid_first and shared:
                    if not (0 < i%6 < 5 and i-1 in owner.native_up):
                        raise ValueError(("unsupported compact predecessor",i))
                    args=[*args[:4],*owner.native_up[i-1],*args[6:]]
                    label=f'hqmul24plain_{completed+1}_std' if stripes[0]=='mul24' else f'dpehyalignplain_{completed+1}_std'
                if paired and shared and i%6 in (1,3) and i+1 in selected:
                    duo=(i+1,tuple(args),tuple(weights))
                    return duo,completed
            elif i in low and low_joint:
                raise ValueError('unjoined compressed visit')
            if os.getenv("INK_MORE_BITS") and label.startswith(("select31plain_","select20recur_")):
                bits=os.environ["INK_MORE_BITS"].split(",")
                layers=set(range(1,18)) if len(bits)==1 else set(map(int,bits[1:]))
                if bits[0] not in ("b","u","d"): raise ValueError("unknown compensation mode")
                if i in layers:label="high"+bits[0]+label[8:]
            part=cap.emit_runnable(owner.image(label),args,label)
            h=finish(i,completed,part,weights)
        return h,completed
    shadow._layer=wrapped
