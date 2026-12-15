def rank(p,hit,repeat,media=False,other=0,rate_penalty=0.):
    load=max(p.active+other,p.running)
    idle=not load and not p.waiting


    pressure=load+2.5*p.waiting
    secondary=.55*p.pressure+rate_penalty-(.60 if media else .22)*int(repeat)
    return (int(not idle),pressure,-hit,secondary,p.recent,p.port)

def record(stats,cap,rank):
    stats[('short' if cap is not None and 0<cap<=32 else 'long')+'_requests']+=1
    stats[('shared' if rank[0] else 'idle')+('_resident' if rank[2] else '')]+=1
