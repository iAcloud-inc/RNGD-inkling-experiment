#!/usr/bin/env python3

import ipaddress,os,json,re,subprocess,sys,time,urllib.request,urllib.error
from pathlib import Path
import stack

def audit():
    stack.setup()
    s=stack.status()
    if not stack.alive(s):raise RuntimeError("not running")
    c=s['config']
    children=s['children']
    expected=stack.commands(c)
    missing=[n for n in expected if not stack.alive(children.get(n))]
    sessions={v['pid']:k for k,v in children.items() if stack.alive(v)}
    owners={};public=[]
    for row in subprocess.check_output(['ss','-H','-lntp'],text=True,timeout=12).splitlines():
        endpoint=row.split()[3]
        address,port=endpoint.rsplit(':',1)
        for v in re.findall(r'pid=([0-9]+)',row):
            try:session=os.getsid(int(v))
            except ProcessLookupError:continue
            if session not in sessions:continue
            owners[int(port)]=sessions[session]
            try:
                a=ipaddress.ip_address(address.strip('[]'))
                local=(getattr(a,'ipv4_mapped',None)or a).is_loopback
            except ValueError:local=False
            if not local:public.append([sessions[session],endpoint])
    wanted={c['master_port']:'master',c['master_metrics_port']:'master',c['gateway_port']:'gateway'}
    wanted.update({c['engine_port_base']+i:'npu'+str(i)for i in c['cards']})
    if c['vision_card'] is not None:wanted[c['vision_port']]='vision'
    mismatch=[port for port,name in wanted.items()if owners.get(port)!=name]
    oncard={}
    rows=subprocess.check_output(['furiosa-smi','ps'],text=True,timeout=20)
    for pid,card in re.findall(r'\|\s*([0-9]+)\s*\|\s*npu([0-9]+):',rows):
        try:owner=sessions.get(os.getsid(int(pid)))
        except ProcessLookupError:continue
        if owner:oncard.setdefault(int(card),[]).append(owner)
    bad_cards=[i for i in c['cards']if oncard.get(i)!=['npu'+str(i)]]

    checks=('INK_OLD_HOST','INK_OLD_START','INK_OLD_PAGES','INK_PHRASE_TOP','INK_SEAL_JOIN',
            'INKLING_MOONCAKE_NAMESPACE','INKLING_MAX_PREFILL_WITH_DECODE','INKLING_PREFILL_WIDTH','INK_CARD',
            'INKLING_LOCAL_PREFIX_SNAPSHOTS','INK_PREFIX_DEVICE_LIMIT','INK_ENABLE_VISION','INK_MIXED_KV','INK_MIX_LONG_WIDTH','INK_MIX_LONG_PERIOD','INK_MIX_RULE')
    drift={}
    for i in c['cards']:
        name='npu'+str(i)
        if name in missing:continue
        try:
            pid=children[name]['pid']
            fields=(Path('/proc')/str(pid)/'environ').read_bytes().split(b'\0')
            live={k.decode():v.decode() for val in fields if b'='in val for k,v in [val.split(b'=',1)] if k in [x.encode()for x in checks]}
            diff=[k for k in checks if expected[name][1][k]!=live.get(k)]
        except (OSError,UnicodeError,KeyError):diff=['unavailable']
        if diff:drift[name]=diff
    mode=(stack.KEYS.stat().st_mode&0o777) if stack.KEYS.is_file() and not stack.KEYS.is_symlink()else None
    private=mode==0o600 and stack.KEYS.stat().st_uid==os.geteuid()
    ready=stack.ready(c)
    unauthenticated=None
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open('http://127.0.0.1:%d/v1/models'%c['gateway_port'],timeout=5)as r:unauthenticated=r.status
    except urllib.error.HTTPError as e:unauthenticated=e.code
    except OSError:pass
    versions=stack.read(stack.ROOT/'locks/http-env.json')
    report=dict(phase=s['phase'],vision_pool=c.get('vision_pool',False),mixed_kv=c['mixed_kv'],history=c['history'],reserve_vision=c['reserve_vision'],vision_snapshots=c['vision_snapshots'],vision_device_snapshots=c['vision_device_snapshots'],mixed_width=c['mixed_width'],mixed_period=c['mixed_period'],setting_mismatch=drift,ready=ready,services=len(sessions),missing=missing,unexpected_listeners=public,
        unmatched_ports=mismatch,checks_tcp=len(owners),ports=wanted,devices=oncard,
        unmatched_cards=bad_cards,credentials_private=private,without_key=unauthenticated,
        version={k:v for k,v in versions.items() if k.lower() in ('vllm','furiosa-opt-vllm')},
        driver=subprocess.check_output(['furiosa-smi','--version'],text=True).strip(),
        failures=s.get('failures',{}),time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    report['ok']=bool((not c.get('vision_pool') or ready.get('vision_workers')==len(c['cards'])) and ready.get('ready') and ready.get('vision_reserved')==int(c['reserve_vision']) and not (missing or public or mismatch or bad_cards or drift) and private and unauthenticated==401)
    print(json.dumps(report,indent=2))
    return 0 if report['ok']else 1
if __name__=='__main__':sys.exit(audit())
