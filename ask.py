#!/usr/bin/env python3

from pathlib import Path
import argparse,base64,os,json,stat,sys,urllib.request,urllib.error

ROOT=Path(__file__).resolve().parent
def secret(path,tenant):
    info=path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode&0o077 or info.st_uid!=os.geteuid():
        raise ValueError('private key file required')
    keys=json.loads(path.read_bytes())
    if tenant not in keys:raise ValueError('unknown client name')
    return keys[tenant]
def attachment(path):
    if path.stat().st_size>32<<20:raise ValueError('image exceeds 32 MiB')
    raw=path.read_bytes()
    if raw.startswith(b'\x89PNG\r\n\x1a\n'):typ='png'
    elif raw.startswith(b'\xff\xd8'):typ='jpeg'
    else:raise ValueError('PNG or JPEG required')
    url='data:image/'+typ+';base64,'+base64.b64encode(raw).decode('ascii')
    return dict(type='image_url',image_url={'url':url})
def query(args):
    port=args.port
    if port is None:
        p=ROOT/'stack.json'
        port=json.loads(p.read_bytes())['gateway_port'] if p.is_file() else 18080
    if not 1<=port<=65535:raise ValueError('invalid port')
    prompt=args.prompt if args.prompt is not None else sys.stdin.read()
    if not prompt.strip():raise ValueError('prompt required')
    if args.image:prompt=[attachment(args.image),dict(type='text',text=prompt)]
    payload=dict(model='inkling-rngd',messages=[dict(role='user',content=prompt)],
        temperature=0,max_tokens=args.max_tokens,stream=not args.json)
    if args.salt:payload['cache_salt']=args.salt
    if args.effort is not None:
        if args.image:raise ValueError('--effort is for text prompts only')
        payload['reasoning_effort']=args.effort
    if payload['stream']:payload['stream_options']={'include_usage':True}
    auth=secret(args.keys,args.client)
    req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
        data=json.dumps(payload,ensure_ascii=False).encode('utf-8'),
        headers={'Authorization':'Bearer '+auth,'Content-Type':'application/json'})
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    timeout=720+((args.max_tokens+11)//12 if args.json else 0)
    with opener.open(req,timeout=timeout)as stream:
        if args.json:
            print(json.dumps(json.load(stream),ensure_ascii=False))
            return
        done=False;finish=None;usage=None;visible=False
        for line in stream:
            if not line.startswith(b'data:'):continue
            data=line[5:].strip()
            if data==b'[DONE]':done=True;break
            chunk=json.loads(data)
            if 'error'in chunk:raise RuntimeError('upstream stream error')
            usage=chunk.get('usage') or usage
            for choice in chunk.get('choices',[]):
                finish=choice.get('finish_reason')or finish
                content=choice.get('delta',{}).get('content')
                if content:
                    visible=visible or bool(content.strip())
                    print(content,end='',flush=True)
        print(flush=True)
        if not done or not finish:raise RuntimeError('incomplete response')
        if args.usage:print(json.dumps(dict(finish=finish,usage=usage),ensure_ascii=False),file=sys.stderr)

        if not visible and finish=='length':raise RuntimeError('token limit reached before visible content, increase --max-tokens')
        if not visible:raise RuntimeError('model returned no visible content')
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('prompt',nargs='?',help='omit for stdin')
    a.add_argument('--keys',type=Path,default=ROOT/'secrets/clients.json')
    a.add_argument('--client',default='local')
    a.add_argument('--port',type=int)
    a.add_argument('--image',type=Path)
    a.add_argument('--salt')
    a.add_argument('--effort',choices=['none','minimal','low','medium','high','xhigh','max'])
    a.add_argument('--max-tokens',type=int)
    a.add_argument('--usage',action='store_true')
    a.add_argument('--json',action='store_true')
    args=a.parse_args()
    if args.max_tokens is None:args.max_tokens=192 if args.image else 512
    try:query(args)
    except urllib.error.HTTPError as e:
        print(f'HTTP {e.code}',file=sys.stderr)
        return 2
    except (OSError,ValueError,RuntimeError)as e:
        print(str(e)[:160],file=sys.stderr)
        return 2
    return 0
if __name__=='__main__':sys.exit(main())
