import json,os,time
from pathlib import Path

def available():
    """Skip optional transfers during a known master outage. Local KV is unaffected."""
    path=os.getenv('INK_MC_GUARD_PATH')
    if not path:return True
    try:
        master=json.loads(Path(path).read_bytes())['children']['master']
        fields=(Path('/proc')/str(int(master['pid']))/'stat').read_text().rsplit(')',1)[1].split()
        return fields[0] not in ('Z','X') and int(fields[19])==int(master['ticks'])
    except (OSError,ValueError,KeyError,IndexError,TypeError):
        return False

def probe(store,keys):
    """Only the read-only metadata lookup can be reissued. A miss is an ordinary result."""
    if not keys:return []
    start=time.monotonic()
    result=store.batch_is_exist(keys)
    if len(result)==len(keys) and -900 in result and time.monotonic()-start<.25 and available():
        result=store.batch_is_exist(keys)
        ok=len(result)==len(keys) and all(v in (0,1)for v in result)
        print(f'INKLING mooncake_probe_reconnect={int(ok)} objects={len(keys)}',flush=True)
    return result
