import signal,sys,threading
from mooncake.store import MooncakeDistributedStore

done=threading.Event()
def stop(*_):
    done.set()

if __name__=='__main__':
    master,capacity=sys.argv[1:]
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    store=MooncakeDistributedStore()
    status=store.setup("127.0.0.1","P2PHANDSHAKE",int(capacity)<<30,64<<20,"tcp","",master)
    if status:
        raise RuntimeError(f'Cannot mount Mooncake segment ({status})')
    try:
        print('mounted GiB',capacity,flush=True)
        done.wait()
    finally:
        store.close()
