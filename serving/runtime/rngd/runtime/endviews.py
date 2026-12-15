def layout(pos):
    if not 0<=pos<131072:raise ValueError(pos)
    age=max(0,pos-1023)//4096
    start=(age//4)*4
    end=pos//4096+1
    return start,age,end
def ladder(device):
    import torch
    n=torch.arange(16384,dtype=torch.int32)
    rows=torch.arange(64,dtype=torch.int32)
    return (8191-n[None,:]-rows[:,None]).reshape(-1).to(device)
def views(pos,table,reverse):
    start,age,end=layout(pos)
    shape=(age-start,end-age)
    flat=table.reshape(512)
    early=flat.narrow(0,start*16,max(1,16*shape[0]))
    recent=flat.narrow(0,age*16,16*shape[1])


    origin=8191-pos+4096*age
    offset=(origin%64)*16384+origin-(origin%64)
    ages=reverse.narrow(0,offset,4096*shape[1])
    return shape,(early,recent,ages)
def suffix(shape,policy):
    a,b=shape
    return f"endatt_{a}_{b}_{policy if a else 'std'}"

def terminal_ladder(device):
    import torch
    n=torch.arange(32768,dtype=torch.int32)
    rows=torch.arange(64,dtype=torch.int32)
    return (24575-n[None,:]-rows[:,None]).reshape(-1).to(device)

def terminal_views(pos,table,rev,mode):
    if mode not in ('terminal','joined','mask'):raise ValueError(mode)
    start,age,end=layout(pos)
    full=end-start
    recent=end-age
    a=start if mode=='terminal' else age
    size=(end-a)*4096
    origin=24575-pos+a*4096
    offset=(origin%64)*32768+origin-origin%64
    pages=table.reshape(512).narrow(0,start*16,16*full)
    ages=rev.narrow(0,offset,size)
    return (full,1 if mode=='terminal' else recent),(pages[:1],pages,ages)

def lane_choice(start,age,end,policy,mask,long_plan,window_plan):
    a,b=age-start,end-age
    if not (0<=start<=age<end<=32 and start%4==0 and a<4 and b<=2):
        raise ValueError((start,age,end))
    name=suffix((a,b),policy)
    if (a,b)==(3,1) and mask:
        name='mask_4_1_std'
        if start==28 and long_plan:
            if long_plan not in ('directrest_slim','directseven_slim','directthree_slim','directfour_slim'):raise ValueError(long_plan)
            name=long_plan
    if window_plan not in ('','first','dyn','all','safe','stable','early','matched'):raise ValueError(window_plan)
    if window_plan=='early':
        if start==0 and (a==0 or (a,b)==(3,1)):return f'directp0a{a}b{b}_slim'
        return name
    if window_plan=='matched':

        if a==2:return f"direct{'zero' if start==0 else 'exact'}a2b{b}_slim"
        window_plan='safe'
    if window_plan=='safe':
        if start==0 and (a==0 or (a,b)==(3,1)):return f'directp0a{a}b{b}_slim'
        if a==0:return f'directdyna{a}b{b}_slim'
        return name
    if window_plan=='stable':
        if (a,b)==(3,1):
            return 'directp0a3b1_slim' if start==0 else name
        key=('zero' if start==0 else 'exact') if a else ('p0' if start==0 else 'dyn')
        return f'direct{key}a{a}b{b}_slim'
    if start==0 and window_plan in ('first','all'):return f'directp0a{a}b{b}_slim'
    if window_plan=='all' and (a,b)==(3,1) and start in (4,12,20):return f'directp{start}a3b1_slim'
    if window_plan in ('dyn','all') and (a,b)!=(3,1):return f'directdyna{a}b{b}_slim'
    return name

def lane_plans(geom,allowed,policy,mask,long_plan,window_plan,individual):
    shapes={(j-i,k-j) for i,j,k in geom}
    if any(a not in allowed for a,b in shapes):return None
    if len(shapes)>1 and not individual:return None
    if individual:
        labels=tuple(lane_choice(*g,policy,mask,long_plan,window_plan)for g in geom)
        if len(set(labels))!=1:return labels
        return labels[0]


    if len({i for i,j,k in geom})>1:
        long_plan=''
        window_plan={'first':'','all':'dyn','safe':'','early':'','stable':'','matched':''}.get(window_plan,window_plan)
    return lane_choice(*geom[0],policy,mask,long_plan,window_plan)

def lane_tail(position,table,reverse,name):
    shape,args=views(position,table,reverse)
    if name=='mask_4_1_std' or name.startswith('direct'):
        start,_,_=layout(position)
        pages=table.reshape(512).narrow(0,start*16,sum(shape)*16)
        args=pages[:1],pages,args[-1]
    return args

def old_plan(name):
    if not name:return None
    base,sep,order=name.partition('r')
    family={'64n192':'sealsix','128n256':'sealeight','64n128':'sealfour','128n320':'sealten','0n128':None,'0n256':None}
    if base not in family:raise ValueError(name)
    anchor,total=map(int,base.split('n'))
    if not sep:order='00000000'
    if len(order)!=8 or any(x not in '01234567' for x in order):raise ValueError(name)
    order=tuple(map(int,order))
    phases=max(order)+1
    if sorted(set(order))!=list(range(phases)):raise ValueError(name)
    masks=[]
    count=total-anchor
    for phase in range(phases):
        pages=[*range(anchor)]
        pages.extend(anchor+((2*i*phases+2*phase+1)*(448-anchor))//(2*count*phases) for i in range(count))
        if len(set(pages))!=total or pages!=sorted(pages) or max(pages)>=448:raise ValueError(name)
        masks.append(pages+list(range(448,512))+[0]*(448-total))
    return ('bc'+base+'a3b1_slim',family[base],order,tuple(masks))

def sampled_at(position):
    return layout(position)==(28,31,32)

def distance_plan(name,available):
    if not name:return None
    base,sep,order=name.partition('r')
    family={'32n96':None,'64n192':'sealsix','128n256':'sealeight','64n128':'sealfour','128n320':'sealten','0n128':None,'0n256':None}
    if base not in family:raise ValueError(name)
    anchor,total=map(int,base.split('n'))
    if not sep:order='00000000'
    if len(order)!=8 or any(x not in '01234567' for x in order):raise ValueError(name)
    order=tuple(map(int,order))
    phases=max(order)+1
    if sorted(set(order))!=list(range(phases)):raise ValueError(name)
    masks=[]
    count=total-anchor
    for phase in range(phases):
        pages=[*range(anchor)]
        pages.extend(anchor+((2*i*phases+2*phase+1)*(available-anchor))//(2*count*phases) for i in range(count))
        if len(set(pages))!=total or pages!=sorted(pages) or max(pages)>=available:raise ValueError(name)
        masks.append(pages+list(range(available,512))+[0]*(available-total))
    return ('bc'+base+'a3b1_slim',family[base],order,tuple(masks))


def distance_select(labels,geom,manifest,individual):
    if not labels:return labels
    planned=[]
    for j,(start,age,end) in enumerate(geom):
        key=f'directv56n{start*16}a{age-start}b{end-age}_slim'
        label=labels[j] if isinstance(labels,tuple) else labels
        planned.append(key if key in manifest else label)
    if len(set(planned))==1:return planned[0]
    return tuple(planned) if individual else labels
