#!/usr/bin/env python3
"""vLLM source patches for the package.
collect SITE_PACKAGES OUTDIR : files of the installed vllm distribution whose content differs from its RECORD
                               are copied to OUTDIR/<relpath>; OUTDIR/PATCHES.json lists base and patched sha256.
apply   SITE_PACKAGES DIR    : for each entry, the installed file must match the base sha256 (or already the
                               patched one); it is replaced and checked. Stale bytecode for it is removed."""
import base64, csv, hashlib, json, shutil, sys
from pathlib import Path

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def record(sp):
    di = sorted(sp.glob('vllm-*.dist-info'))
    assert len(di) == 1, di
    out = {}
    with open(di[0] / 'RECORD', newline='') as f:
        for row in csv.reader(f):
            if len(row) > 1 and row[1].startswith('sha256=') and not row[0].startswith('../'):
                h = base64.urlsafe_b64decode(row[1][7:] + '==').hex()
                out[row[0]] = h
    return out

cmd, sp, d = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
if cmd == 'collect':
    rows = {}
    for rel, base in sorted(record(sp).items()):
        p = sp / rel
        if '__pycache__' in rel or not p.is_file():
            continue
        cur = sha(p)
        if cur != base:
            rows[rel] = dict(base_sha256=base, patched_sha256=cur)
    if d.exists():
        shutil.rmtree(d)
    if rows:
        for rel in rows:
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(sp / rel, d / rel)
        (d / 'PATCHES.json').write_text(json.dumps(rows, indent=1) + '\n')
    print('vllm patches', len(rows), *rows, sep='\n  ')
elif cmd == 'apply':
    rows = json.loads((d / 'PATCHES.json').read_text())
    for rel, r in rows.items():
        src, dst = d / rel, sp / rel
        if sha(src) != r['patched_sha256']:
            sys.exit(f'patch file {rel} does not match PATCHES.json')
        cur = sha(dst)
        if cur not in (r['base_sha256'], r['patched_sha256']):
            sys.exit(f'installed {rel} is neither the base nor the patched version')
        shutil.copyfile(src, dst)
        if sha(dst) != r['patched_sha256']:
            sys.exit(f'install of {rel} failed')
        for pyc in (dst.parent / '__pycache__').glob(dst.stem + '.*.pyc'):
            pyc.unlink()
        print('patched', rel)
else:
    sys.exit('usage: vpatch.py collect|apply SITE_PACKAGES DIR')
