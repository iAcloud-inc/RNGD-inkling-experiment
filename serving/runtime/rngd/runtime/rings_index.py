from hashlib import sha256
from pathlib import Path
from struct import pack
import os, tempfile

def identity(namespace,ids,n):
    if n<=0 or n>len(ids) or n%256:raise ValueError(n)
    h=sha256(b"inkling/rings/1\0")
    if namespace is None:h.update(b"\0")
    else:h.update(b"\1"+bytes.fromhex(namespace))
    for i in range(0,n,256):
        h.update(pack("<256I",*ids[i:i+256]))
    return h.hexdigest()

def read(path):
    if not path:return frozenset()
    try:
        return frozenset(Path(path).read_text(encoding="ascii").splitlines())
    except (OSError,UnicodeError):
        return frozenset()

def candidates(namespace,ids,page=256):
    """A longer prefix may share the paged KV but lacks the recurrent state of its ancestors."""
    last=(len(ids)-1)//page*page
    if last>=page:yield identity(namespace,ids,last)
    if len(ids)%page==0 and len(ids)>0:yield 'exact '+identity(namespace,ids,len(ids))

def positions(namespace,ids):
    """Hash each block once, including the exact end when a readout was captured."""
    h=sha256(b"inkling/rings/1\0")
    if namespace is None:h.update(b"\0")
    else:h.update(b"\1"+bytes.fromhex(namespace))
    results={}
    for i in range(0,len(ids)-255,256):
        h.update(pack("<256I",*ids[i:i+256]))
        end=i+256
        results[("exact " if end==len(ids) else "")+h.hexdigest()]=end
    return results

def clamp_lookup(cache,limits):
    """Stop paged prefix reuse at a saved recurrent state. Preserve vLLM block event reporting."""
    get=cache.get_computed_blocks
    def bounded(request):
        limit=limits.get(request.request_id)
        if limit is None or limit>=request.num_tokens-1 or not cache.prefix_cache_lookup_enabled(request):
            return get(request)
        if not limit:return cache.empty_kv_cache_blocks,0,0
        blocks,n,unfilled=cache.coordinator.find_longest_cache_hit(request.block_hashes,limit)
        if n>limit or n%256:raise ValueError("unaligned Inkling page hit")
        if n>0 and cache.enable_kv_cache_events and getattr(request,"kv_cache_report_mode","incremental")=="full":
            cache.coordinator.emit_cached_block_events(request,blocks)
        return cache.create_kv_cache_blocks(blocks),n,n+unfilled if unfilled else 0
    cache.get_computed_blocks=bounded

class Published:
    def __init__(self):
        self.path=os.environ.get("INK_RINGS_INDEX")
        self._known={}
        self.publish({})

    def publish(self,entries):
        if not self.path:return
        keys={}
        for (scope,ids),(_,state) in entries.items():
            prev=self._known.get(id(ids))
            dig=prev[1] if prev and prev[0] is ids else identity(scope,ids,len(ids))
            keys[id(ids)]=(ids,dig,state[0].prefix_readout is not None)
        self._known=keys
        dest=Path(self.path)
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(mode='w',dir=dest.parent,encoding="ascii",delete=False) as fp:
                tmp=Path(fp.name)
                for _,k,exact in keys.values():
                    print(k,file=fp)
                    if exact:print("exact",k,file=fp)
            tmp.replace(dest)
            tmp=None
        except OSError:

            dest.unlink(missing_ok=True)
        finally:
            if tmp:tmp.unlink(missing_ok=True)
