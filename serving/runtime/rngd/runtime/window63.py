from concurrent.futures import ThreadPoolExecutor
from struct import unpack_from
import os,json,math,torch
from safetensors.torch import load



def unpack_window(handle,slots):
    buf=memoryview(handle).cast('B')
    if len(buf)<8:raise ValueError("short window")
    size=unpack_from('<Q',buf)[0]
    if not 0<size<=65536 or 8+size>=len(buf):raise ValueError("window header length")
    header=json.loads(bytes(buf[8:8+size]))
    if not isinstance(header,dict) or set(header)!={f'{s}.{i}' for s in slots for i in range(4)}:
        raise ValueError("window fields")
    start=8+size
    tensors={}
    cursor=0
    for name,item in sorted(header.items(),key=lambda p:p[1]['data_offsets'][0]):
        shape=item['shape']
        if item['dtype']!='BF16':return load(bytes(buf))
        if not (len(shape)==3 and shape[1:]==[8,128] and 1<=shape[0]<=1024):
            raise ValueError('window shape')
        a,b=item['data_offsets']
        if a!=cursor or b-a!=2*math.prod(shape) or start+b>len(buf) or (start+a)%2:
            raise ValueError('window offsets')
        tensors[name]=torch.frombuffer(buf,dtype=torch.bfloat16,count=(b-a)//2,offset=start+a).view(*shape)
        cursor=b
    if start+cursor!=len(buf):raise ValueError('window length')
    return tensors

def fetch(cache,prefix,i,slots):
    key=cache.group_key(prefix,i)
    if hasattr(cache.store,'get_buffer'):
        try:
            handle=cache.store.get_buffer(key)
            if handle and len(handle):
                return unpack_window(handle,slots)
        except (KeyError,IndexError,TypeError,ArithmeticError,ValueError,RuntimeError,BufferError):
            pass
    return cache.get(key)

def transfer(cache,prefix,groups,state,length,copy):
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='mc63-window')as reader:
        pending=reader.submit(fetch,cache,prefix,0,groups[0])
        for i,slots in enumerate(groups):
            data=pending.result()
            pending=None
            if i+1<len(groups):
                pending=reader.submit(fetch,cache,prefix,i+1,groups[i+1])
            for slot,visit in cache.sliding_state(state,slots,length):
                for j,dst in enumerate(visit):

                    target=state.ordinary.caches[slot][j]
                    if target.shape==dst.shape:dst=target
                    copy(dst,data[f'{slot}.{j}'])
            del data

def checkpoints(tokens,boundary):

    if boundary<3072 or (os.getenv('INK_ENABLE_VISION')=='1' and any(t>=200064 for t in tokens)):
        return ()
    return tuple(k for k in (2048,4096,8192,16384,32768,65536,98304) if k+1024<=boundary)
