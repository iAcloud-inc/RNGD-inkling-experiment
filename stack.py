#!/usr/bin/env python3

import argparse,contextlib,fcntl,hashlib,json,os,platform,re,resource,secrets,shutil,signal
import socket,stat,subprocess,sys,time,urllib.error,urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parent
P=ROOT/'serving'
RUN=ROOT/'var/run'
LOG=ROOT/'var/log'
KEYS=ROOT/'secrets/clients.json'
STATE=RUN/'status.json'
CLI=ROOT/'http-env/bin/python'
MOON=ROOT/'vendor/moon57'
LOOP=ROOT/'vendor/loopback57.so'
HOST='127.0.0.1'
def log(*a):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*a,flush=True)
def read(p):
    return json.loads(p.read_bytes())
def write(p,x):
    tmp=p.with_name(p.name+'.'+secrets.token_hex(6)+'.tmp')
    with tmp.open('x') as f:
        json.dump(x,f,indent=2,sort_keys=True);f.write('\n')
    tmp.replace(p)
def now():
    return time.monotonic()
def config(cards=None,vision=None,store=None,history=None,vision_snapshots=None,reserve_vision=None,mixed_prefill=None,mixed_kv=None):
    c=read(ROOT/'stack.json')
    if vision_snapshots is not None:c['vision_snapshots']=vision_snapshots
    if c['vision_snapshots'] not in (2,4):raise ValueError('vision snapshots must be 2 or 4')
    if type(c['vision_device_snapshots'])!=int or not 1<=c['vision_device_snapshots']<=c['vision_snapshots']:
        raise ValueError('vision device snapshots must fit the local prefix limit')
    if mixed_kv is not None:c['mixed_kv']=mixed_kv
    if c['mixed_kv'] not in ('finish','spread'):raise ValueError('expected finish or spread for mixed KV')
    if mixed_prefill is not None:
        if mixed_prefill not in ('512x8','256x6'):raise ValueError('expected 512x8 or 256x6 for mixed prefill')
        c['mixed_width'],c['mixed_period']=map(int,mixed_prefill.split('x'))
    if c['mixed_width'] not in (64,128,256,512) or type(c['mixed_period'])!=int or not 1<=c['mixed_period']<=24:raise ValueError('mixed prefill configuration')
    if history is not None:c['history']=history
    if c['history']not in ('full','sampled'):raise ValueError('history must be full or sampled')
    if c['history']=='full':c['cache_namespace']+='-full'
    if cards is not None:
        c['cards']=list(map(int,cards.split(',')))
        if c['vision_card'] not in c['cards']:c['vision_card']=None
    if vision is not None:
        c['vision_pool']=vision=='all'
        c['vision_card']=None if vision in ('all','off') else int(vision)
    if type(c.get('vision_pool',False))!=bool or (c.get('vision_pool') and c['vision_card'] is not None):
        raise ValueError('select shared vision pool or dedicated card')
    if store:c['store_gib']=list(map(int,store.split(',')))
    ids=c['cards']
    if not ids or len(set(ids))!=len(ids) or any(type(i)!=int or i not in range(8) for i in ids):raise ValueError('cards must be distinct in 0..7')
    if reserve_vision is not None:c['reserve_vision']=reserve_vision
    if type(c['reserve_vision'])!=bool:raise ValueError('reserve_vision must be boolean')
    if c['reserve_vision'] and (c['vision_card'] is None or len(ids)<2):raise ValueError('reserving a slot requires vision and at least two cards to serve B4')
    if c['vision_card'] is not None and c['vision_card'] not in ids:raise ValueError('vision worker needs a selected device')
    if not 1<=len(c['store_gib'])<=4 or any(type(k)!=int or not 4<=k<=256 for k in c['store_gib']):raise ValueError('expected 1..4 pool sizes in GiB')
    if not (0.2<c['eviction_high_watermark']<1 and 0<c['eviction_ratio']<.5):raise ValueError('eviction settings')
    if c['model']!='inkling-rngd':raise ValueError('served model')
    if not 1<=c['launch_parallelism']<=8:raise ValueError('parallelism')
    for k in ('queue_limit','queue_timeout','shutdown_grace','startup_timeout','document_tokens','vision_tokens','vision_decode_threads'):
        if type(c[k])!=int or c[k]<1:raise ValueError(k)
    if type(c.get('parallel_prompt_min'))is not int or c['parallel_prompt_min']not in range(131073):raise ValueError('parallel_prompt_min must be in 0..131072')
    if max(c['document_tokens'],c['vision_tokens'])>1023:raise ValueError('image token limit')
    ports=list(listeners(c))
    if len(set(ports))!=len(ports) or any(type(i)!=int or not 1024<=i<=65535 for i in ports):raise ValueError('use distinct unprivileged ports')
    return c
def listeners(c):
    for k in ('master_port','master_metrics_port','gateway_port'):yield c[k]
    if c['vision_card'] is not None:yield c['vision_port']
    for i in c['cards']:yield c['engine_port_base']+i
def setup():
    os.umask(0o077)
    if any(x.isspace()or x==':' for x in str(ROOT)):raise ValueError('install under a path without whitespace or colon')
    os.chdir(ROOT)
    if sys.platform!='linux' or platform.machine()!='x86_64':raise RuntimeError('RNGD host requires Linux x86_64')
    for d in (RUN,LOG,KEYS.parent,P/'work',P/'runs',P/'logs',P/'work/visionwide57',ROOT/'scale/locks',ROOT/'scale/cache'):
        d.mkdir(mode=0o700,parents=True,exist_ok=True)
    if KEYS.parent.is_symlink() or KEYS.parent.stat().st_mode&0o077 or KEYS.parent.stat().st_uid!=os.geteuid():raise PermissionError('secrets/ must be private')
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
def credentials():
    if not KEYS.exists():
        with KEYS.open('x') as f:json.dump({'local':secrets.token_urlsafe(36)},f);f.write('\n')
    if KEYS.is_symlink() or KEYS.stat().st_uid!=os.geteuid() or KEYS.stat().st_mode&0o077:raise PermissionError('insecure credential permissions')
    subprocess.run([CLI,'-c',"import sys;sys.path.insert(0,'serving');from gateway import clients;clients(sys.argv[1])",KEYS],check=True,env=env())
def model_check(root,full,lock='model'):
    for key,value in read(ROOT/'locks'/(lock+'.json')).items():
        if Path(key).name!=key:raise ValueError('invalid checkpoint manifest')
        path=root/key
        if not path.is_file():raise FileNotFoundError(path)
        if full:
            with path.open('rb')as inp:
                if hashlib.file_digest(inp,'sha256').hexdigest()!=value:raise RuntimeError('checkpoint digest mismatch '+key)
def attach(path):
    root=Path(path)
    if not root.is_absolute():raise ValueError('use an absolute path to the checkpoint directory')
    root=root.resolve(strict=True)
    if not root.is_dir():raise NotADirectoryError(root)
    target=ROOT/'checkpoint'
    if (target.exists() or target.is_symlink()) and target.resolve()!=root:
        raise FileExistsError('checkpoint already present. Extract into an empty directory.')
    model_check(root,True)
    if not target.exists():target.symlink_to(root,target_is_directory=True)
    print('Verified checkpoint and input tables')
def check_files(full=False):
    if not Path('/usr/bin/python3.12').exists():raise RuntimeError('Python 3.12 is required')
    for name in ['numactl','furiosa-smi','flock','ss','sha256sum']:
        if shutil.which(name) is None:raise RuntimeError(f'missing {name}')
    for k in [CLI,LOOP,MOON/'bin/mooncake_master',ROOT/'sdk-current/tcl/bin/python',P/'bin/sha.json',P/'runtime/native-build/sdk6-aot/aot/sdk6-manifest.json',P/'runtime/rngd/runtime/vllm_device_worker.py',ROOT/'checkpoint/tokenizer.json']:
        if not k.is_file():raise FileNotFoundError(k)
    model_check(ROOT/'checkpoint',full)
    if full:
        subprocess.run(['sha256sum','--quiet','--strict','-c','SHA256SUMS'],check=True)
        for path,value in read(ROOT/'locks/links.json').items():
            p=ROOT/path
            if not p.is_symlink() or os.readlink(p)!=value or not p.exists():raise RuntimeError('symlink mismatch '+path)
    for d in ('http-env','sdk-current/tcl'):
        packages=read(ROOT/'locks'/(d.split('/')[0]+'.json'))
        live=json.loads(subprocess.check_output([ROOT/d/'bin/python','-I','-c','import importlib.metadata as m,json;print(json.dumps({d.name:d.version for d in m.distributions()}))'],env=env()))
        diff={k for k in packages if live.get(k)!=packages[k]}
        if diff:raise RuntimeError(f'{d} version mismatch {sorted(diff)}')
def preflight(c):
    check_files()
    credentials()
    avail=int(re.search(r'MemAvailable:\s*(\d+)',Path('/proc/meminfo').read_text())[1])>>10
    need=1024*sum(c['store_gib'])+1024*(16+14*len(c['cards']))
    if avail<need:raise RuntimeError(f'available host RAM {avail} MiB below {need} MiB launch budget')
    for port in listeners(c):
        with socket.socket()as s:
            s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            s.bind((HOST,port))
            s.listen()
    ps=subprocess.check_output(['furiosa-smi','ps'],text=True,timeout=20)
    devices=subprocess.check_output(['furiosa-smi','status'],text=True,timeout=20)
    for i in c['cards']:
        if not re.search(rf'\bnpu{i}\b',devices):raise RuntimeError(f'no npu{i}')
        if re.search(rf'\bnpu{i}:',ps):raise RuntimeError(f'npu{i} already in use')
        probe=ROOT/f'scale/locks/npu{i}.lock'
        with probe.open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for f in RUN.glob('drain-*'):
        if re.fullmatch('drain-[0-9]+',f.name):f.unlink()
    for f in (P/'work/visionwide57').glob('*.rgb'):
        if re.fullmatch('[a-f0-9]{64}.rgb',f.name):f.unlink()
def env(**opts):
    clean={k:os.environ[k] for k in ('HOME','USER','LOGNAME','LANG','LC_ALL','PATH','TZ','XDG_CACHE_HOME')if k in os.environ}
    clean.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',TOKENIZERS_PARALLELISM='false',
                 NO_PROXY=HOST+',localhost',MC_TCP_BIND_ADDRESS=HOST,LD_PRELOAD=str(LOOP),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    clean.update({k:str(v)for k,v in opts.items()})
    return clean
def commands(c):
    m=c['master_port'];mg=c['master_metrics_port'];base=c['engine_port_base'];master=f'{HOST}:{m}'
    result={'master':([CLI,MOON/'bin/mooncake_master',f'--rpc_address={HOST}',f'--rpc_port={m}',f'--metrics_host={HOST}',f'--metrics_port={mg}',
        f'--http_metadata_server_host={HOST}','--rpc_thread_num=8','--eviction_high_watermark_ratio='+str(c['eviction_high_watermark']),'--eviction_ratio='+str(c['eviction_ratio'])],env(PYTHONPATH=MOON))}
    two=Path('/sys/devices/system/node/node1').exists()
    def bind(n):
        return ['numactl','--cpunodebind='+str(n if two else 0),'--localalloc']
    for j,size in enumerate(c['store_gib']):
        result['store'+str(j)]=(bind(j%2)+[CLI,'-u','store.py',master,str(size)],env(PYTHONPATH=MOON))
    for i in c['cards']:
        vision=c.get('vision_pool',False) or i==c['vision_card']
        options=read(ROOT/'engine.json')
        if c['history']=='full':
            options.update(read(ROOT/'history-full.json'))
            for name in ['directrest_slim','sealroutelinear_3_std','sealroutelinear_4_std','sealroutecycle_3_slim','sealroutecycle_4_std']:
                if not (P/'bin'/(name+'.runnable')).is_file():raise FileNotFoundError(name)
        options.update(INK_MC_GUARD_PATH=STATE,INK_CARD=i,INK_SCHED_CPU=8*i+2,INK_SDK_CPU=8*i+3,INK_ENABLE_VISION=int(vision),INK_VISION_ROOT=P,
                        INKLING_MOONCAKE_MASTER=master,INKLING_MOONCAKE_SITE=MOON,INKLING_MOONCAKE_BYTES=0,INKLING_MOONCAKE_HOST=HOST,
                        INKLING_MOONCAKE_PROTOCOL='tcp',INKLING_MOONCAKE_NAMESPACE=c['cache_namespace'],SNAPSHOTS=c['vision_snapshots'] if vision else 4,
                        INKLING_LOCAL_PREFIX_SNAPSHOTS=c['vision_snapshots'] if vision else 4,INK_PREFIX_DEVICE_LIMIT=c['vision_device_snapshots'] if vision else 4,
                        INK_MIXED_KV=c['mixed_kv'],INK_MIX_LONG_WIDTH=c['mixed_width'],INK_MIX_LONG_PERIOD=c['mixed_period'])
        result['npu'+str(i)]=(bind(i//4)+['bash','serving/serve_worker.sh',str(i),str(base+i)],env(**options))
    extras=['--vision-pool'] if c.get('vision_pool') else []
    if c['vision_card'] is not None:
        http=c['vision_port'];owner=base+c['vision_card']
        result['vision']=([CLI,'-u','serving/visionrc57.py'],env(INK_VISION_PORT=owner,INK_HTTP_PORT=http,INK_VISIBLE_TEXT='balanced',INK_SIGN_ROI=1,INK_DOCUMENT_ROWS=c['document_tokens'],
            INK_VISION_ROWS=c['vision_tokens'],INK_IMAGE_DECODERS=c['vision_decode_threads'],INK_QUEUE_SECONDS=c['queue_timeout'],INK_VISION_TEST=0))
        extras=['--vision',str(http),'--vision-owner',str(owner)]
        if c['reserve_vision']:extras.append('--reserve-vision')
    result['gateway']=([CLI,'-u','serving/gateway.py','--credentials',KEYS,'--port',str(c['gateway_port']),'--backends',','.join(str(base+i)for i in c['cards']),
        '--store-metrics',str(mg),'--pool-gib',str(sum(c['store_gib'])),'--wait',str(c['queue_timeout']),'--max-pending',str(c['queue_limit']),'--drain',str(c['shutdown_grace']),*extras],env(INK_DRAIN_DIR=RUN,INK_TEXT_INDEX=ROOT/'checkpoint',INK_MC_CHILDREN=len(c["store_gib"]),INK_PARALLEL_PROMPT_MIN=c['parallel_prompt_min']))
    return result
def get(port,path,timeout=2):
    try:
        with urllib.request.urlopen(f'http://{HOST}:{port}{path}',timeout=timeout) as resp:
            return resp.read() or b'{}'
    except urllib.error.HTTPError as e:
        with e:
            if path=='/ready' and e.code==503:
                try:
                    data=json.loads(e.read(1024))
                    if isinstance(data,dict) and data.get('ready') is False:return json.dumps(data).encode()
                except (TypeError,ValueError):pass
        return b''
    except (ValueError,TimeoutError,ConnectionError,OSError):
        return b''
def ready(c):
    try:
        d=json.loads(get(c['gateway_port'],'/ready')or b'{}')
        return d if isinstance(d,dict) else {}
    except (ValueError,TypeError):return {}
def start_ticks(pid):
    try:
        f=Path(f'/proc/{int(pid)}')
        if f.stat().st_uid!=os.geteuid():return 0
        a=(f/'stat').read_text().rsplit(')',1)[1].split()
        return int(a[19]) if a[0]!='Z' else 0
    except (OSError,IndexError,ValueError):return 0
def alive(meta):
    return bool(meta and meta.get('ticks') and start_ticks(meta['pid'])==meta['ticks'])
def status():
    try:
        s=read(STATE)
        return s
    except FileNotFoundError:return {}
def identity(pid):
    return dict(pid=pid,ticks=start_ticks(pid))
def filelog(name):
    f=LOG/(name+'.log')
    if f.exists() and f.stat().st_size>16<<20:f.replace(f.with_suffix('.log.1'))
    return f.open('ab',buffering=0)

def trimlog(name,threshold=32<<20):



    path=LOG/(name+'.log')
    try:info=path.lstat()
    except FileNotFoundError:return False
    if info.st_size<threshold:return False
    if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_uid!=os.getuid():
        raise PermissionError("unexpected log file")
    length=((info.st_size-threshold//2)>>20)<<20
    if length<=0:return False
    fd=os.open(path,os.O_WRONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        actual=os.fstat(fd)
        if (info.st_dev,info.st_ino)!=(actual.st_dev,actual.st_ino):return False
        subprocess.run(['/usr/bin/fallocate','--collapse-range','--offset','0','--length',str(length),f'/proc/self/fd/{fd}'],
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,pass_fds=[fd],check=True,timeout=3)
    finally:os.close(fd)
    return True

class Pool:
    def __init__(self,c):
        self.c=c
        self.spec=commands(c)
        self.procs={}
        self.meta=dict(**identity(os.getpid()),started=time.time(),config=c,children={},phase='starting',failures={})
        self.stop=False
        self.restarts={name:[] for name in self.spec}
        self.deferred={}
    def save(self):
        write(STATE,self.meta)
    def start(self,name):
        cmd,e=self.spec[name]
        if self.stop:raise InterruptedError()
        with filelog(name) as f:
            child=subprocess.Popen(cmd,env=e,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        self.procs[name]=child
        self.meta['children'][name]={**identity(child.pid),'started':time.time(),'restarts':len(self.restarts[name])}
        log('started',name,child.pid)
        self.save()
    def terminate(self,names,timeout):
        active=[(name,self.procs[name])for name in names if name in self.procs]
        for name,u in active:
            if u.poll() is None:

                try:
                    if name=='gateway':u.send_signal(signal.SIGTERM)
                    else:os.killpg(u.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        end=now()+timeout
        for name,u in active:
            try:u.wait(timeout=max(.05,end-now()))
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):os.killpg(u.pid,signal.SIGKILL)
                u.wait(timeout=10)

            with contextlib.suppress(ProcessLookupError):os.killpg(u.pid,signal.SIGTERM)
            self.procs.pop(name,None)
            self.meta['children'].pop(name,None)
            log('exited',name,u.pid,u.returncode)
        self.save()
    def stop_all(self):
        self.meta['phase']='draining';self.save()
        self.terminate(['gateway'],self.c['shutdown_grace']+6)
        self.terminate(['vision'],10)
        self.terminate([k for k in self.spec if k.startswith('npu')],30)
        self.terminate([k for k in self.spec if k.startswith('store')],15)
        self.terminate(['master'],10)
        self.meta['phase']='stopped'
        self.save()
    def waitfor(self,check,label,timeout):
        end=now()+timeout
        while now()<end:
            if self.stop:raise InterruptedError()
            for name,u in self.procs.items():
                if u.poll() is not None:raise RuntimeError(f'{name} exited ({u.returncode}) during {label}. See var/log/{name}.log')
            if check():return
            time.sleep(.6)
        raise TimeoutError(label)
    def pool_size(self):
        b=get(self.c['master_metrics_port'],'/metrics')
        m=re.search(rb'(?m)^master_total_capacity_bytes (\d+)',b)
        return int(m[1]) if m else 0
    def launch(self):
        c=self.c
        self.start('master')
        self.waitfor(lambda:get(c['master_metrics_port'],'/metrics'),'master metrics',30)
        for x in self.spec:
            if x.startswith('store'):self.start(x)
        self.waitfor(lambda:self.pool_size()==(sum(c['store_gib'])<<30),'storage mount',90)
        self.start('gateway')
        if c['vision_card'] is not None:self.start('vision')
        pending=set()
        def warmed():
            for i in list(pending):
                if get(c['engine_port_base']+i,'/health',1):pending.remove(i)
            return len(pending)<c['launch_parallelism']
        for i in c['cards']:
            self.waitfor(warmed,'worker warmup',c['startup_timeout'])
            self.start(f'npu{i}');pending.add(i)
        self.waitfor(lambda:ready(c).get('ready'),'pool readiness',c['startup_timeout'])
        self.meta['phase']='serving';self.save()
        log('serving',c['cards'],'gateway',c['gateway_port'])
    def drain_worker(self,name):
        c=self.c
        if name.startswith('npu'):
            i=int(name[3:]);ports=[c['engine_port_base']+i]
            if i==c['vision_card']:ports.append(c['vision_port'])
        elif name=='vision':ports=[c['vision_port']]
        else:return []
        markers=[RUN/f'drain-{port}'for port in ports]
        for f in markers:f.touch(mode=0o600)
        log('draining',name)
        end=now()+c['shutdown_grace']
        while not self.stop and now()<end:
            body=get(c['gateway_port'],'/metrics').decode('utf-8','replace')
            seen={(attr,int(port)):int(n)for attr,port,n in re.findall(r'(?m)^inkling_endpoint_(draining|live)\{port="(\d+)"\} (\d+)$',body)}
            if all(seen.get(('draining',port))==1 and seen.get(('live',port))==0 for port in ports):
                log('drained',name)
                return markers
            time.sleep(.3)
        log('grace elapsed',name)
        return markers
    def handle_commands(self):
        for file in RUN.glob('cmd.*.json'):
            try:
                d=read(file)
                if d['ticks']!=self.meta['ticks']:continue
                name=d['name']
                if name not in self.spec:continue
                if d['action']=='recycle':
                    marks=self.drain_worker(name) if name in self.procs else []
                    try:
                        if name in self.procs:self.terminate([name],self.c['shutdown_grace']+6 if name=='gateway' else 30)
                    finally:
                        for m in marks:m.unlink(missing_ok=True)
                    self.restarts[name]=[]
                    self.deferred[name]=now()+1.
                elif d['action']=='reload' and name=='gateway' and name in self.procs:
                    self.procs[name].send_signal(signal.SIGHUP)
            finally:file.unlink(missing_ok=True)
    def loop(self):
        warned=set()
        last=0
        next_log_check=now()+60
        while not self.stop:
            self.handle_commands()
            for name,u in list(self.procs.items()):
                if u.poll() is None:continue
                self.procs.pop(name)
                log(name,'exited',u.returncode)


                with contextlib.suppress(ProcessLookupError):os.killpg(u.pid,signal.SIGTERM)
                self.meta['children'].pop(name,None)
                self.meta['failures'][name]={'status':u.returncode,'at':time.time()}
                times=[t for t in self.restarts[name] if now()-t<900]
                if len(times)<4:
                    self.deferred[name]=now()+min(30,3*2**len(times))
                    times.append(now())
                else:log('restart budget exhausted',name)
                self.restarts[name]=times
                self.meta['phase']='degraded';self.save()
            for name,t in list(self.deferred.items()):
                if t>now():continue
                if name.startswith('store') and not get(self.c['master_metrics_port'],'/metrics'):continue
                del self.deferred[name]
                self.start(name)
            if now()>=next_log_check:
                next_log_check=now()+60
                for name in ['manager',*self.procs]:
                    try:trimlog(name)
                    except (OSError,subprocess.SubprocessError) as exc:
                        if name not in warned:
                            log('live log trimming unavailable',name,type(exc).__name__)
                            warned.add(name)
            if now()-last>5:
                last=now()
                phase='serving' if ready(self.c).get('ready') else 'degraded'
                if phase!=self.meta['phase']:
                    self.meta['phase']=phase;self.save();log(phase)
            time.sleep(.45)
    def signal(self,*_):
        self.stop=True
    def run(self):
        with (RUN/'manager.lock').open('a')as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            signal.signal(signal.SIGINT,self.signal)
            signal.signal(signal.SIGTERM,self.signal)
            preflight(self.c)
            self.save()
            try:
                self.launch()
                self.loop()
            except InterruptedError:
                if not self.stop:raise
            finally:self.stop_all()

def wait_ready(c,manager,timeout):
    end=now()+timeout
    while now()<end:
        current=status()
        if manager and not alive(manager):raise RuntimeError('supervisor exited, see var/log/manager.log')
        if current.get('phase')=='serving' and current.get('ticks')==manager.get('ticks'):
            data=ready(c)
            if data.get('ready'):
                print(json.dumps(data))
                return
        time.sleep(1)
    raise TimeoutError('readiness timeout. See var/log/manager.log and var/log/npu*.log')
def main():
    setup()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',help='absolute path of the model and the Inkling input tables')
    ap.add_argument('command',choices=('attach','run','up','wait','status','doctor','verify','down','recycle','reload','smoke'))
    ap.add_argument('--cards',help='comma-separated RNGD IDs')
    ap.add_argument('--vision',help='all, card ID or off')
    ap.add_argument('--reserve-vision',action='store_true',default=None,help='keep one shared-card slot available to image requests')
    ap.add_argument('--mixed-kv',choices=['finish','spread'],help='when to copy complete pages during mixed prefill')
    ap.add_argument('--mixed-prefill',choices=['512x8','256x6'],help='long prompt width and step interval while decoding')
    ap.add_argument('--vision-snapshots',type=int,choices=[2,4],help='local prefix slots for the shared vision card')
    ap.add_argument('--store',help='per-segment GiB, comma-separated')
    ap.add_argument('--history',choices=['sampled','full'],help='KV page selection for long histories, chosen at startup')
    ap.add_argument('--unit',help='single service to restart')
    ap.add_argument('--no-wait',action='store_true')
    ap.add_argument('--timeout',type=int,default=None)
    a=ap.parse_args()
    s=status()
    c=config(a.cards,a.vision,a.store,a.history,a.vision_snapshots,a.reserve_vision,a.mixed_prefill,a.mixed_kv)
    cmd=a.command
    if cmd=='attach':
        if not a.checkpoint:ap.error('attach requires --checkpoint')
        if alive(s):raise RuntimeError('stop this release before attaching a checkpoint')
        return attach(a.checkpoint)
    if a.checkpoint:ap.error('use --checkpoint with attach')
    if cmd in ('up','run','doctor','verify'):
        if cmd in ('doctor','verify'):
            check_files(cmd=='verify')
            subprocess.run([CLI,'serving/check_gateway.py'],check=True,env=env())
            print('Verified runtime and gateway' if cmd=='doctor' else 'Verified checkpoint, package, runtime and gateway')
            return
        if alive(s):
            if cmd=='up' and s.get('config')==c:
                print('Already running',s['pid'])
                if not a.no_wait:wait_ready(c,s,a.timeout or c['startup_timeout'])
                return
            raise RuntimeError('release already running')
        if any(alive(v) for v in s.get('children',{}).values()):
            raise RuntimeError('previous supervised children still live. Use down before recovery.')
        if cmd=='run':Pool(c).run();return
        with filelog('manager')as f:
            u=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'run',*sys.argv[2:]],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        meta=identity(u.pid)


        end=now()+100
        while True:
            current=status()
            if u.poll() is not None:
                raise RuntimeError('start failed, see var/log/manager.log')
            if current.get('pid')==u.pid and current.get('ticks')==meta['ticks'] and alive(current):break
            if now()>=end:
                u.terminate()
                raise TimeoutError('supervisor registration, see var/log/manager.log')
            time.sleep(.08)
        print('Starting',u.pid,flush=True)
        if not a.no_wait:
            wait_ready(c,meta,a.timeout or c['startup_timeout']*((len(c['cards'])+c['launch_parallelism']-1)//c['launch_parallelism'])+180)
        return
    if not alive(s):
        if cmd=='down':

            for name,meta in reversed(list(s.get('children',{}).items())):
                if alive(meta) and os.getpgid(meta['pid'])==meta['pid'] and (Path('/proc')/str(meta['pid'])/'cwd').resolve()==ROOT:
                    os.killpg(meta['pid'],signal.SIGTERM)
                    log('orphan shutdown requested',name)
            return
        if cmd=='status':print(json.dumps({'phase':'stopped'}));return
        raise RuntimeError('no running supervisor')
    c=s['config']
    if cmd=='status':
        report=dict(phase=s['phase'],mixed_kv=c['mixed_kv'],history=c['history'],reserve_vision=c['reserve_vision'],vision_snapshots=c['vision_snapshots'],vision_device_snapshots=c['vision_device_snapshots'],mixed_width=c['mixed_width'],mixed_period=c['mixed_period'],pid=s['pid'],gateway_port=c['gateway_port'],cards=c['cards'],vision_card=c['vision_card'],vision_pool=c.get('vision_pool',False),health=json.loads(get(c['gateway_port'],'/health') or b'{}'),ready=ready(c),
                    units={k:dict(pid=v['pid'],alive=alive(v),restarts=v['restarts']) for k,v in s['children'].items()},failures=s.get('failures',{}))
        print(json.dumps(report,indent=2));return
    if cmd=='wait':return wait_ready(c,s,a.timeout or c['startup_timeout'])
    if cmd=='smoke':
        if not ready(c).get('ready'):raise RuntimeError('wait for the full pool before smoke testing')
        subprocess.run([CLI,'smoke.py',str(c['gateway_port']),str(KEYS),str(int(c.get('vision_pool',False) or c['vision_card']is not None))],check=True,env=env());return
    if cmd=='down':
        os.kill(s['pid'],signal.SIGTERM)
        if not a.no_wait:
            end=now()+(a.timeout or c['shutdown_grace']+100)
            while now()<end and alive(s):time.sleep(.4)
            if alive(s):raise TimeoutError('still draining')
            if any(alive(v) for v in s['children'].values()):raise RuntimeError('shutdown incomplete')
        return
    if cmd in ('recycle','reload'):
        name='gateway' if cmd=='reload' else a.unit
        if name not in commands(c):raise ValueError('unknown --unit')
        if cmd=='reload':
            credentials()
            def reloaded():
                body=get(c['gateway_port'],'/metrics')
                match=re.search(rb'(?m)^inkling_credential_reloads_total (\d+)$',body)
                return int(match[1]) if match else 0
            before=reloaded()
        old=s['children'].get(name,{}).get('pid')
        f=RUN/('cmd.'+secrets.token_hex(8)+'.json')
        write(f,dict(name=name,action=cmd,ticks=s['ticks']))
        if a.no_wait:return
        end=now()+(a.timeout or (15 if cmd=='reload'else c['startup_timeout']+c['shutdown_grace']))
        while now()<end and alive(s):
            st=status()
            child=st['children'].get(name,{})
            if not f.exists() and alive(child) and (cmd=='reload' or old!=child['pid']):
                if cmd=='reload':
                    if reloaded()>before:print('Credentials reloaded');return
                    time.sleep(.2)
                    continue
                if name.startswith('npu') and not get(c['engine_port_base']+int(name[3:]),'/health'):time.sleep(.8);continue
                if ready(c).get('ready'):print(name,child['pid']);return
            time.sleep(1)
        raise TimeoutError(name)
if __name__=='__main__':main()
