from pathlib import Path
import json,os,sys,time
def numbers(key,default=''):
    return [int(n) for n in os.getenv(key,default).split(',') if n]
def edge_visits():
    kinds={k.split('=')[0] for k in os.getenv('INK_EDGE_Q','').split(',') if k}
    counts=[4 if 'plain' in kinds else sum('plain'+str(i) in kinds for i in (0,6,12,18)),
            4 if 'recur' in kinds else 2*sum('recur'+str(i) in kinds for i in (6,12))]
    tail=sum(alias in kinds or alias+str(n) in kinds for n,alias in ((19,'nv'),(20,'nv'),(21,'mx'),(22,'mx')))
    if tail:counts.append(tail)
    return counts
def capture():
    keep=set(numbers('INK_KEEP'))
    nr=int(os.getenv('INK_RESIDENT','12'))
    visited=[*range(6,18),*range(6),18,19][:nr]
    model=dict(screen=numbers('INK_SCREEN'),bs_screen=os.getenv('INK_BS_SCREEN')=='1',resident=nr,fmt=os.getenv('INK_MOE','base'),rank=os.getenv('INK_RANK','0')=='1',
               headwidths=numbers('INK_HEAD_BATCHES','1'),skipped=sorted(keep.intersection(visited)),
               int8=bool(os.getenv('INK_INT_EXPERT')),qlayers=numbers('INK_Q_LAYERS','1,2,3,4,7,8,9,10,13,14,15,16') if os.getenv('INK_LOW') else [])
    if 'INK_STRIPE' in os.environ:
        model['qstripes']=[s.startswith(('mul24','fast24','wide24','fix24','orderx')) for s in os.environ['INK_STRIPE'].split(',')]
    if 'INK_SPAN_Q' in os.environ:
        model['qspan']=[k in ('compact','adjust') for k in os.environ['INK_SPAN_Q'].split(',')]
    if os.getenv('INK_EDGE_Q'):
        model['qedges']=edge_visits()
    if os.getenv("INK_OLD_PAGES"):
        model['old_pages']=os.environ['INK_OLD_PAGES']
    fields=('INK_PHRASE_TOP','INK_OLD_HOST','INK_OLD_PAGES','INK_EDGE_Q','INK_INDIVIDUAL_END','INK_LANE_LIMIT','INK_MX_1024','INK_MX_SCHEDULE','INK_WINDOW_REVERSE_MIN','INK_WIDE_FROM','INK_WINDOW_KERNEL','INK_WINDOW_POLICY','INK_PREFILL_SCHEDULE','INK_EXPAND_SIDE','INK_EXPAND_RANGE','INK_RANGE_KV','INK_SHORT_PATH','INK_PRIOR','INK_SEAL_MID','INK_SEAL_JOIN','INK_EXPAND_FIT','INK_EXPAND_DIV','INK_HEAD_FIT','INK_FRONTIER_KERNEL','INK_PAST','INK_PREFILL_TILE','INK_ROW_CELLS','FURIOSA_TORCH_STREAM_MAX_INFLIGHT','INK_PREFILL_PROOF','INK_BROAD','INK_TINY_ORDER','INK_FRONTIER','INK_SKIP_MASK','INK_LAST_SINGLE','INKLING_BATCH_FINAL_PROMPT','INKLING_MERGE_FINAL_PROMPT','INKLING_ASYNC_PREFIX_COPY','INK_SERVE_CAPTURE','INK_PACK_HEADERS','INK_PIPE28','INK_PIPE_WAIT_US','INK_FULL_PAGE_OVERWRITE','INK_SPAN_Q','INK_CARD' ,'INK_GQA','INK_SLIDE','INK_EXPERT','INK_HEAD_BATCHES','INK_AOT_HEAD',
        'INK_SCREEN','INK_MIX_ONE','INK_GUARD','INKLING_MIXED_PREFILL_INTERVAL','INKLING_LOCAL_PREFIX_SNAPSHOTS','INK_PROJECT_K','INK_PROJECT_Q','INK_WINDOW_REVERSE','INK_MORE_BITS','INK_MX_GROUP','INK_CQ_SIBLING','INK_BS_SCREEN','INK_WARM_SHAPES','INK_WINDOW','INK_PUSH','INK_NV_TILE','INK_STRIPE','INK_STRIPE_POL','INK_RESIZE_PREFILL','INK_FULL_OUT','INK_GATHER','INK_GROUP16','INK_FASTER_PREFILL','INK_PREFILL_GQA','INK_PREFILL_BATCH','INKLING_PREFILL_WIDTH',
        'INK_RAPID','INK_RAPID_DEPTHS','INK_PROJ','INK_EDGES','INK_BATCH_ROUTER','INK_POOL',
        'INK_FULL','INK_COMPACT','INK_POS','INK_HOT','INK_HOT_SHAPES','INK_EXIT','INK_JOIN','INK_JOIN_DEPTHS','INK_PREFILL_EXPERT','INK_RESIDENT_END','INK_TEAM','INK_TEAM_DEPTHS','INK_MX','INK_MX_PREFILL','INK_TERMINAL','INK_CAPTURE_TIMES','INK_CROSS_LANES','INK_CROSS_NORM','INK_CROSS_PREFILL','INK_ROUTE','INK_JOIN_ROUTE','INK_BRIDGE','INK_FINAL','INK_PAIRS','INK_HEAD_LOCAL','INK_LOW','INK_Q_LAYERS','INK_MATCH_RINGS','INK_MATCH_ANCESTOR','INK_SAVE_NEARBY','INK_PACKED','INK_BACK','INK_FRONT',
        'INKLING_SHARED_KV_BYTES','INKLING_MAX_PREFILL_WITH_DECODE','PREFILL_CHUNK','BUDGET',
        'INK_COHORT','INK_CHAT','INK_COLLECT_MAX_MS','INK_COLLECT_NS_PER_TOKEN','INK_SCHEDULE_TRACE','INK_SDK_CPU','INK_SCHED_CPU','INK_MIX_ADAPT','INK_CPU_PACK','INK_BATCH_LONG','INK_EDGE_PLAN','INK_BLEND_UP','INK_NATIVE_FOUR','INK_BOUND_PREFIX','INK_STRIPE','INK_LONG_KV','INK_SCREEN','INK_GUARD','INK_VERIFY_TILE','INK_VERIFY_TAIL','INK_VERIFY_REF','INK_BS_SCREEN','MIXED','INKLING_MIXED_PREFILL_INTERVAL','INKLING_LOCAL_PREFIX_SNAPSHOTS','INK_GATHER','INK_GATHER_MIN','INK_EXACT_FROM','INK_WINDOW_ROWS')
    return dict(model_options=model,launch={k:os.environ[k] for k in fields if k in os.environ})
def path(port):
    return Path(__file__).resolve().parent/'work'/f'http-{int(port)}.json'
def settings(port):
    p=path(port)
    if not p.is_file():return {}
    d=json.loads(p.read_text())
    if not Path('/proc',str(d.pop('pid'))).is_dir():return {}
    return d
if __name__=='__main__':
    port=int(sys.argv[1])
    dest=path(port);dest.parent.mkdir(exist_ok=True)
    temp=dest.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(pid=int(sys.argv[2]),start_time=time.time(),**capture())))
    temp.replace(dest)
