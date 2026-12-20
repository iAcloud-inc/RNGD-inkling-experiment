import os
def prepare(owner,cap,width,pos,lanes,rows,visits):
    kinds=os.getenv('INK_TEAM','')
    if not kinds or width not in (2,4) or visits[0].shape[0]!=4:return
    if len(kinds)!=4 or set(kinds)-set('up-'):raise ValueError(kinds)
    if not owner.swa or not owner.slide_pool:raise ValueError('packed attention weights required')
    pair=kinds[:2] if width==2 else kinds[2:]
    tag=f'teamplan_{width}_std'
    plan=cap.emit_runnable(owner.image(tag),(pos,lanes),tag)
    def args(layer,slot,weights,shared):
        kh,vh,keys,values=visits[slot*4:slot*4+4]
        style='quick16_01_std' if shared else 'quick16_11_std'
        tail=owner.slide_args(shared,weights,style)[2]
        return (*plan,lanes,rows,*weights.key_value,kh,vh,*tail,keys.reshape(-1,8,128),values.reshape(-1,8,128))
    def advance(layer,slot,weights,q,k,v):
        shared=q is k and k is v
        kind=pair[int(not shared)]
        if kind=='-':return None
        prefix=('s' if shared else 'r')+kind
        op=f'{prefix}body_{width}_std'
        return cap.emit_runnable(owner.image(op),(q,k,v,*args(layer,slot,weights,shared)),op)[0]
    cap.team=(pair,width,args,advance)

def install(owner,shadow,cap):
    levels=set(filter(None,os.getenv('INK_TEAM_DEPTHS','').split(',')))
    if not levels:return
    choices,width,build,_=cap.team
    previous=shadow._layer
    fold=os.getenv('INK_FOLD_FUSE','1')=='1' and not getattr(shadow.ops,'prefill',False)
    if fold:
        base_mlp=shadow.ops.fixed_mlp_output
        def mlp(residual,activation,history,weight):
            if type(activation).__name__=='LazyFold':
                return cap.emit_runnable(owner.image(activation.name),[*activation.args,residual,history,weight],activation.name)[0]
            return base_mlp(residual,activation,history,weight)
        shadow.ops.fixed_mlp_output=mlp
    def wrapped(i,slot,hidden,completed,st,messages=None,*,first_input=None):
        shared=messages is None
        kind=choices[int(not shared)]
        edge=i%6==0
        depth=f'edge{completed}' if edge else f'front{completed+1}'
        if i%6==5 or (depth not in levels and 'all' not in levels) or kind=='-':
            owner._fold_ok=fold
            try:return previous(i,slot,hidden,completed,st,messages,first_input=first_input)
            finally:owner._fold_ok=False
        if shadow._next_attention is not None:raise RuntimeError('unexpected joined input')
        p=shadow.layers[i]
        w=st.operator.base.weights[i]
        args=[hidden,*st.completed]
        if i==0:args.append(first_input)
        else:args.extend([p['aq'],p['stack_norms' if shared else 'qkv_norms']])
        args.extend(build(i,slot,w,shared))
        args.extend([st.conv[slot][0],p['conv'][0],shadow.drop_residual if edge else shadow.valid,p['mq'],p['mlp_norm']])
        if not shared:args.extend([messages,*p['paired_qkv'],*p['mlp_gate_pair']])
        tag=('s' if shared else 'r')+kind+depth+f'_{width}_std'
        part=cap.emit_runnable(owner.image(tag),args,tag)
        if edge:
            done,skip,act=part
            st.completed[completed]=done
            completed+=1
        else:skip,act=part
        owner._fold_ok=fold
        try:transformed=shadow._expert_forward(i,act)
        finally:owner._fold_ok=False
        h=shadow.ops.fixed_mlp_output(skip,transformed,st.conv[slot][1],p['conv'][1])
        return h,completed
    shadow._layer=wrapped

def cross_group(owner,shadow,cap,width):
    """The recurrent message bank is invariant throughout each twelve-visit pass."""
    norm=os.getenv('INK_CROSS_NORM')=='1'
    tag=('normcross' if norm else 'manycross')+f'_{width}_std'
    if norm:shadow._region='cross'
    if width==1 and os.getenv('INKLING_CROSS_GROUP')!='12':
        raise ValueError('single decode pass requires INKLING_CROSS_GROUP=12')
    count=0
    bundle=None
    def shared(completed,last,query):
        nonlocal count,bundle
        if width==1:
            if query.shape[0]!=48:raise ValueError('expected 48 controller queries')
            rows,=cap.emit_runnable(owner.image(tag),(completed,last,shadow.messages),tag)
            return rows.reshape(1,48,2304)
        if count==0:
            bundle=cap.emit_runnable(owner.image(tag),(completed,last,shadow.messages),tag)[0]
        index=count
        count=(count+1)%12
        return bundle[index]
    shadow.ops.cross_pass=shared
