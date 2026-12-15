from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
import logging
import os
import mcread57
from pathlib import Path
from struct import pack, unpack
import sys

from safetensors.torch import load, save
import torch

from device_attention import FULL_LAYERS, VIRTUAL_LAYERS
import inkling_profile as profile
import pagegroups57
from kv_pages import KVCapacityError


LOG = logging.getLogger(__name__)
FULL_SLOTS = tuple(slot for slot, layer in enumerate(VIRTUAL_LAYERS) if layer in FULL_LAYERS)
SLIDING_SLOTS = tuple(slot for slot, layer in enumerate(VIRTUAL_LAYERS) if layer not in FULL_LAYERS)
SLIDING_GROUPS = tuple(SLIDING_SLOTS[i:i + 4] for i in range(0, len(SLIDING_SLOTS), 4))
RESTORE_PAGE_BATCH = int(os.environ.get("INK_MC_READ","8"))
if not 1<=RESTORE_PAGE_BATCH<=12:raise ValueError("invalid KV read group")


def cpu(tensor):
    return tensor.detach().cpu().contiguous().clone()


def copy_to(dst, src):
    if dst.shape != src.shape or dst.dtype != src.dtype:
        raise ValueError("Mooncake tensor shape or dtype differs from the Inkling cache ABI")
    dst.copy_(src)


def input_table_digest(stream):
    header_size = unpack("<Q", stream.read(8))[0]
    if not 1 <= header_size <= 1 << 20:
        raise ValueError("invalid Inkling input table header size")
    header = json.loads(stream.read(header_size))
    digest = sha256(json.dumps(header, sort_keys=True, separators=(",", ":")).encode())
    for chunk in iter(lambda: stream.read(16 << 20), b""):
        digest.update(chunk)
    return digest.digest()


class MooncakePrefix:
    @classmethod
    def from_env(cls, checkpoint, operator):
        master = os.environ.get("INKLING_MOONCAKE_MASTER")
        if not master:
            return None
        site = os.environ.get("INKLING_MOONCAKE_SITE")
        if site:
            sys.path.append(site)
        from mooncake.store import MooncakeDistributedStore, ReplicateConfig

        store = MooncakeDistributedStore()
        status = store.setup(os.environ["INKLING_MOONCAKE_HOST"], "P2PHANDSHAKE",
                             int(os.environ.get("INKLING_MOONCAKE_BYTES", str(4 << 30))), 64 << 20,
                             os.environ.get("INKLING_MOONCAKE_PROTOCOL", "tcp"),
                             os.environ.get("INKLING_MOONCAKE_RDMA_DEVICES", ""), master)
        if status:
            raise RuntimeError(f"Mooncake store setup failed: {status}")
        fingerprint = sha256()
        for name in ("config.json", "model-00001-of-00001.safetensors", "inkling-input-tables.safetensors"):
            path = Path(checkpoint) / name
            if path.is_file():
                with path.open("rb") as stream:
                    digest = (input_table_digest(stream) if name == "inkling-input-tables.safetensors"
                              else file_digest(stream, "sha256").digest())
                    fingerprint.update(digest)
        namespace = os.environ.get("INKLING_MOONCAKE_NAMESPACE", "inkling-rngd")
        from prefix_math_abi import prefix_state_abi
        runtime = Path(__file__).resolve().parent
        aot = Path(os.environ.get("INKLING_AOT_DIR", runtime.parent / "aot"))
        state_abi = prefix_state_abi(runtime, aot)
        abi = f"{namespace}/v3/{state_abi}/{operator.page_size}/{operator.dtype}/{fingerprint.hexdigest()}"
        replica = ReplicateConfig()
        providers = os.environ.get("INKLING_MOONCAKE_PREFERRED_SEGMENTS", "").split(",")
        replica.preferred_segments = [provider.strip() for provider in providers if provider.strip()]
        print(f"INKLING mooncake_ready abi={sha256(abi.encode()).hexdigest()[:16]}", flush=True)
        return cls(store, abi, replica)

    def __init__(self, store, abi, replica):
        self.store = store
        self.seed = abi.encode()
        self.replica = replica
        from kvwriter57 import Sink
        self.sink=Sink()

    def keys(self, tokens, page_size, *, namespace=None):
        full_pages = len(tokens) // page_size
        prefix = sha256(self.seed)
        if namespace is not None:

            prefix = sha256(b"inkling/salted/v1\0" + prefix.digest() + bytes.fromhex(namespace))
        for i in range(full_pages):
            part = tokens[i * page_size:(i + 1) * page_size]
            prefix.update(pack(f"<{page_size}I", *part))
            yield prefix.hexdigest()

    @staticmethod
    def snapshot_key(prefix):
        return f"inkling:{prefix}:checkpoint"

    @staticmethod
    def page_key(prefix):
        return f"inkling:{prefix}:page"

    @staticmethod
    def group_key(prefix, index):
        return f"inkling:{prefix}:sliding:{index}"

    def put(self, key, data):
        status = self.store.put(key, save(data), self.replica)
        if status and self.store.is_exist(key) != 1:
            raise RuntimeError(f"Mooncake put failed: {status}")

    def get(self, key):
        data = self.store.get(key)
        if not data:
            raise KeyError(key)
        return load(data)

    def get_pages(self, keys):
        try:
            with profile.span("mooncake_get_batch"):
                data = self.store.get_batch(keys)
            if len(data) == len(keys) and all(data):
                profile.count("mooncake_batched_pages", len(keys))
                return [load(item) for item in data]
        except (AttributeError, RuntimeError):
            pass
        profile.count("mooncake_sequential_pages", len(keys))
        return [self.get(key) for key in keys]

    @staticmethod
    def copy_pages(operator, pages, tensors):
        start = pages[0]
        contiguous = pages == list(range(start, start + len(pages)))
        with profile.span("mooncake_page_upload"):
            for slot in FULL_SLOTS:
                slab = operator._slab(slot)
                for name, cache in ((f"k{slot}", slab.keys), (f"v{slot}", slab.values)):
                    sources = [page[name] for page in tensors]
                    if contiguous and len(pages) > 1:
                        copy_to(cache[start:start + len(pages)], torch.stack(sources))
                    else:
                        for page, source in zip(pages, sources, strict=True):
                            copy_to(cache[page], source)

    @staticmethod
    def sliding_state(state, slots, length):
        for slot in slots:
            kh, vh, keys, values = state.ordinary.caches[slot]
            rows = min(length, keys.shape[0])
            yield slot, (kh, vh, keys[:rows], values[:rows])

    def spread_pages(self, request, operator, start, count):
        """Publish fully written pages from an unfinished mixed prefill.
        Snapshot metadata, window state and remaining pages are still sealed
        and rechecked by publish(). Only the device owner accesses the slabs.
        """
        page_size = operator.page_size
        end = start + count
        n = request.prompt_length
        boundary = (n - 1) // page_size
        first, stop = start // page_size, end // page_size
        if (n < 4096 or stop >= boundary or stop <= first or stop - first > 4
                or request.state is None or request.state.position != end):
            return
        if not mcread57.available() or getattr(request, '_spread_disabled', False):
            return
        try:

            if getattr(request, '_spread_keys', None) is None:
                if os.environ.get('INK_ENABLE_VISION')=='1' and any(x>=200064 for x in request.tokens[:n]):
                    request._spread_disabled = True
                    return
                request._spread_keys = tuple(self.page_key(prefix) for prefix in
                    self.keys(request.tokens[:n], page_size, namespace=request.prefix_namespace))
            state = request.state.attention
            keys = request._spread_keys[first:stop]
            pages = state.pages[first:stop]
            if len(keys) != len(pages) or len(keys) != stop-first:
                return
            found = mcread57.probe(self.store, keys)
            if len(found) != len(keys) or any(x not in (0, 1) for x in found):
                request._spread_disabled = True
                return
            missing = [(key, page) for key, page, present in zip(keys, pages, found, strict=True) if not present]
            if missing:
                from batchedkv57 import publish
                publish(self, operator, FULL_SLOTS, pagegroups57.reorder(missing,operator.mc_layout))
                if os.getenv('INK_MC_PROFILE')=='1':
                    print('MC57_MIXED', start, end, len(missing), flush=True)
        except (RuntimeError, OSError, ValueError, TypeError) as exc:
            if isinstance(exc,torch.OutOfMemoryError):raise
            request._spread_disabled = True
            LOG.warning('Skipping incremental Mooncake copy (%s)', type(exc).__name__)

    def publish(self, tokens, operator, state, conv, completed, *, namespace=None, readout=None):
        if os.environ.get('INK_ENABLE_VISION')=='1' and any(x>=200064 for x in tokens):return None
        if not mcread57.available():return None
        prefixes = list(self.keys(tokens, operator.page_size, namespace=namespace))
        prefix = prefixes[-1]

        keys = [self.page_key(item) for item in prefixes]
        exists = mcread57.probe(self.store,keys)
        if os.environ.get("INK_MC_BATCH","0")!="0":
            from batchedkv57 import publish
            missing=[(key,page)for key,page,seen in zip(keys,state.pages,exists,strict=True) if seen!=1]
            if missing:publish(self,operator,FULL_SLOTS,pagegroups57.reorder(missing,operator.mc_layout))
        else:
            for key, page, present in zip(keys, state.pages, exists, strict=True):
                if present == 1:
                    continue
                tensors = {}
                for slot in FULL_SLOTS:
                    slab = operator._slabs[slot]
                    tensors[f"k{slot}"] = cpu(slab.keys[page])
                    tensors[f"v{slot}"] = cpu(slab.values[page])
                self.put(key, tensors)
        group_keys = [self.group_key(prefix, i) for i in range(len(SLIDING_GROUPS))]
        found = mcread57.probe(self.store,[self.snapshot_key(prefix)] + group_keys)
        if len(found)!=1+len(group_keys):raise RuntimeError("short object-status vector")
        if all(x==1 for x in found):
            return
        policy=getattr(operator,'cache_policy',0)
        if policy>=5:
            def reader(slots):
                return self.sliding_state(state,slots,len(tokens))
            def tail(cpu):
                checkpoint = {"conv": cpu(conv), **{f"block{i}": cpu(tensor) for i, tensor in enumerate(completed)}}
                for slot, (histories, next_position) in state.full_slots.items():
                    if next_position != len(tokens):
                        raise ValueError("full-attention histories must end at the sealed token boundary")
                    checkpoint.update({f"history{slot}.{i}": cpu(tensor) for i, tensor in enumerate(histories)})
                if readout is not None:
                    checkpoint["final_hidden"] = cpu(readout)
                return checkpoint
            self.sink.put(self,prefix,SLIDING_GROUPS,found,reader,tail,policy)
            print(f"INKLING mooncake_{'enqueued' if policy>=7 else 'published'}_tokens={len(tokens)} pages={len(prefixes)}",flush=True)
            return
        for index, slots in enumerate(SLIDING_GROUPS):
            if found[1+index]==1:continue
            tensors = {f"{slot}.{field}": cpu(tensor)
                       for slot, visit in self.sliding_state(state, slots, len(tokens))
                       for field, tensor in enumerate(visit)}
            self.put(self.group_key(prefix, index), tensors)
        if found[0]==1:
            print("INKLING mooncake_repaired_groups",sum(v!=1 for v in found[1:]),flush=True)
            return
        checkpoint = {"conv": cpu(conv), **{f"block{i}": cpu(tensor) for i, tensor in enumerate(completed)}}
        for slot, (histories, next_position) in state.full_slots.items():
            if next_position != len(tokens):
                raise ValueError("full-attention histories must end at the sealed token boundary")
            checkpoint.update({f"history{slot}.{i}": cpu(tensor) for i, tensor in enumerate(histories)})
        if readout is not None:
            checkpoint["final_hidden"] = cpu(readout)
        self.put(self.snapshot_key(prefix), checkpoint)
        print(f"INKLING mooncake_published_tokens={len(tokens)} pages={len(prefixes)}", flush=True)

    def restore(self, tokens, operator, min_length=0, *, namespace=None, allow_exact=False):
        if os.environ.get('INK_ENABLE_VISION')=='1' and any(x>=200064 for x in tokens):return None
        if not mcread57.available():return None
        end = len(tokens) if allow_exact else len(tokens) - 1
        skip = min_length // operator.page_size
        if end // operator.page_size <= skip:
            return None
        prefixes = list(self.keys(tokens[:end], operator.page_size, namespace=namespace))
        snapshots = [self.snapshot_key(item) for item in prefixes[skip:]]
        exists = mcread57.probe(self.store,snapshots)
        if len(exists)!=len(snapshots):return None
        for index in reversed(range(len(snapshots))):
            if exists[index] == 1:
                last = skip + index
                try:
                    exact = (last + 1) * operator.page_size == len(tokens)


                    preflight = [self.group_key(prefixes[last], j) for j in range(len(SLIDING_GROUPS))]
                    preflight.extend(self.page_key(k) for k in prefixes[:last+1])
                    present = mcread57.probe(self.store,preflight)
                    if len(present)!=len(preflight) or any(v!=1 for v in present):continue
                    result = self.restore_at(operator, prefixes[:last + 1], snapshots[index], exact=exact)
                    if result is not None:
                        return result
                except (KeyError, KVCapacityError, ValueError) as error:
                    LOG.warning("Mooncake checkpoint %d could not be restored: %s", (last + 1) * operator.page_size, error)
        return None

    def _restore_pages(self, operator, state, prefixes):
        groups = ([self.page_key(p) for p in prefixes[start:start + RESTORE_PAGE_BATCH]]
                  for start in range(0, len(prefixes), RESTORE_PAGE_BATCH))

        def upload(keys, tensors):
            pages=pagegroups57.claim_for_upload(operator,state,len(keys))
            if operator.mc_layout>=2:
                for a,b in pagegroups57.consecutive(pages):
                    self.copy_pages(operator,pages[a:b],tensors[a:b])
            else:
                self.copy_pages(operator,pages,tensors)

        if len(prefixes) <= RESTORE_PAGE_BATCH:
            for keys in groups:
                upload(keys, self.get_pages(keys))
            return
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-kv-read") as reader:
            keys = next(groups)
            pending = reader.submit(self.get_pages, keys)
            while keys is not None:
                tensors = pending.result()
                following = next(groups, None)
                if following is not None:
                    pending = reader.submit(self.get_pages, following)
                upload(keys, tensors)
                keys = following

    def restore_at(self, operator, prefixes, snapshot, *, exact=False):
        length = len(prefixes) * operator.page_size
        checkpoint = self.get(snapshot)
        readout = checkpoint.get("final_hidden")
        if exact and readout is None:
            return None
        if readout is not None and (tuple(readout.shape) != (1, 2304) or readout.dtype != torch.bfloat16):
            raise ValueError("invalid final hidden in Mooncake prefix checkpoint")
        from time import monotonic
        t0=monotonic()

        direct=bool(operator.resident_lane_limit and length>=operator.base.capacity)
        state=operator.new_resident_state() if direct else operator.new_state()
        try:
            if exact:
                state.prefix_readout = readout.to(operator.device)
            import time
            mc_started=time.monotonic()
            self._restore_pages(operator, state, prefixes)
            mc_full=time.monotonic()
            from window63 import transfer
            mirror=direct and operator.device_snapshots<operator.prefixes.limit and operator.prefixes.device_window_count()>=operator.device_snapshots
            if mirror:state._restored_windows63={}
            def upload(dst,src):
                copy_to(dst,src)
                if mirror and dst.shape[0]==operator.base.capacity:
                    state._restored_windows63[id(dst)]=src.clone()
            transfer(self,prefixes[-1],SLIDING_GROUPS,state,length,upload)
            for slot in FULL_SLOTS:
                histories=state.full_slots[slot][0] if direct else operator._history(operator.device)
                for i, tensor in enumerate(histories):
                    copy_to(tensor, checkpoint[f"history{slot}.{i}"])
                state.full_slots[slot] = histories, length
            operator._upload_pages(state)
            conv = checkpoint["conv"].to(operator.device)
            completed = [checkpoint[f"block{i}"].to(operator.device) for i in range(4)]
            if os.getenv('INK_MC_PROFILE')=='1':print('MC57_RESTORE',len(prefixes),round(mc_full-mc_started,5),round(time.monotonic()-mc_full,5),flush=True)
            print('MC63 restore',length,int(direct),int(mirror),*[round(1000*v,2) for v in
                  (mc_started-t0,mc_full-mc_started,monotonic()-mc_full)],flush=True)
            return length, state, conv, completed
        except Exception:
            operator.release(state)
            raise

    def close(self):
        self.sink.close()
        self.store.close()
