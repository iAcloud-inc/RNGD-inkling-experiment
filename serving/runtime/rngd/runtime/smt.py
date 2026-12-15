import os
from pathlib import Path
def siblings(target):
    p=Path('/sys/devices/system/cpu')/f'cpu{target}'/'topology/thread_siblings_list'
    cpus=set()
    for r in p.read_text().strip().split(','):
        first,*tail=r.split('-')
        cpus.update(range(int(first),int(tail[-1] if tail else first)+1))
    return cpus
def align():
    if os.getenv('INK_CQ_SIBLING')!='1':return
    chosen=int(os.environ['INK_SCHED_CPU'])
    tasks=Path('/proc/self/task')
    try:
        cpus=siblings(chosen)-{chosen,int(os.environ['INK_SDK_CPU'])}
        for t in tasks.iterdir():
            try:
                if t.joinpath('comm').read_text().strip()!='uring-reaper':continue
                tid=int(t.name)
                allowed=os.sched_getaffinity(tid)
                viable=allowed&cpus
                if not viable:continue
                dest=min(viable)
                os.sched_setaffinity(tid,{dest})
                print('SDK reaper',tid,'on CPU',dest,'scheduler on CPU',chosen,flush=True)
                return
            except (FileNotFoundError,ProcessLookupError):pass
        print('SDK sibling affinity unavailable',flush=True)
    except OSError as exc:print('SDK sibling affinity skipped',exc,flush=True)
