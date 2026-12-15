#!/usr/bin/env python3

import argparse,fcntl,json,os,re,secrets,subprocess,sys
from pathlib import Path
import stack

def name(s):
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}',s):
        raise argparse.ArgumentTypeError('invalid tenant name')
    return s
def main():
    stack.setup()
    ap=argparse.ArgumentParser(description=__doc__)
    subs=ap.add_subparsers(dest='cmd',required=True)
    subs.add_parser('list')
    for action in ('add','retire','export'):
        p=subs.add_parser(action)
        p.add_argument('client',type=name)
        if action=='export':p.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    with (stack.RUN/'credentials.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not stack.KEYS.is_file():raise RuntimeError('start the service once to initialize clients')
        stack.credentials()
        before=stack.read(stack.KEYS)
        if a.cmd=='list':
            for n in sorted(before):print(n)
            return
        current=dict(before)
        if a.cmd=='add':
            if a.client in before:raise ValueError('client already exists')
            current[a.client]=secrets.token_urlsafe(36)
        else:
            if a.client not in before:raise ValueError('unknown client')
            if a.cmd=='export':
                if not a.output.is_absolute():raise ValueError('absolute destination required')
                with a.output.open('x') as out:
                    json.dump({a.client:current[a.client]},out)
                    out.write('\n')
                print('Exported one key to',a.output)
                return
            if len(before)<2:raise ValueError('keep at least one tenant')
            del current[a.client]
        state=stack.status()
        online=stack.alive(state)
        if online and state['phase'] not in ('serving','degraded'):raise RuntimeError('wait for startup or shutdown')
        def apply(values):
            stack.write(stack.KEYS,values)
            stack.credentials()
            if online:
                subprocess.run([sys.executable,'stack.py','reload'],cwd=stack.ROOT,check=True,timeout=30)
        try:apply(current)
        except Exception:
            apply(before)
            raise
        print('Active tenant names' if online else 'Tenant names for next start',', '.join(sorted(current)))
if __name__=='__main__':main()
