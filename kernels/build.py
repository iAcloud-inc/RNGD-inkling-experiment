"""Build named RNGD programs without importing the service or loading model weights."""
import argparse
import hashlib
import importlib
import json
import re
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE / 'ops'), str(HERE / 'visa'), str(ROOT / 'serving/runtime/rngd/runtime')]


def read(name):
    return json.loads((HERE / name).read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def make_config(options):
    from furiosa.torch.config import CompilerConfig, TacticHintConfig
    kw = dict(options)
    if 'tactic_hint' in kw:
        kw['tactic_hint'] = getattr(TacticHintConfig, kw['tactic_hint'])
    return CompilerConfig(**kw)


def graph_digest(dfg, spec):
    listing = dfg.pprint()
    if 'visa' in spec:
        # The SDK hashes the absolute crate path into vISA symbol comments.
        listing = re.sub(r'(?m)^(\s*# \w+)-[a-f0-9]{12}$', r'\1', listing)
    return sha(listing.encode())


def graph(spec):
    import furiosa.tcl as tcl
    from furiosa.tcl.kernel import specialize_kernel
    from furiosa.torch._module.kernel import _parse_tcl

    if 'visa' in spec:
        import visa_inputs
        visa_inputs.configure(spec['visa'])
    kernel = getattr(importlib.import_module(spec['module']), spec['kernel'])
    axes = {k: getattr(tcl, v) if isinstance(v, str) else v for k, v in spec['axes'].items()}
    return _parse_tcl(specialize_kernel(kernel, axes, constexpr=spec['constexpr']))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('names', nargs='*')
    ap.add_argument('--resume', action='store_true', help='reuse only byte-identical release outputs')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--require-release', action='store_true', help='reject a binary whose SHA-256 differs from the release')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--check', action='store_true', help='lower and verify graphs without code generation')
    ap.add_argument('--output', type=Path, default=ROOT / 'build/kernels/bin')
    args = ap.parse_args()
    entries = read('kernels.json')
    if args.list:
        for name, item in entries.items():
            print(name, item['module'], item['kernel'])
        return
    if bool(args.names) == args.all:
        ap.error('choose program names or --all')
    unknown = set(args.names) - entries.keys()
    if unknown:
        ap.error(f'unknown programs: {sorted(unknown)}')
    import furiosa.torch as ft
    ft.set_fusion(8)
    configs = {k: make_config(v) for k, v in read('compiler.json').items()}
    expected = read('sha256.json')
    failures = []
    built = {}
    for name in (entries if args.all else args.names):
        spec = entries[name]
        try:
            previous = args.output / (name + '.runnable')
            if args.resume and not args.check and previous.is_file() and sha(previous.read_bytes()) == expected[name]:
                built[name] = expected[name]
                continue
            dfg = graph(spec)
            actual = graph_digest(dfg, spec)
            if spec['graph_sha256'] and actual != spec['graph_sha256']:
                raise ValueError('compiler input differs from the recorded graph')
            if args.check:
                print('graph', name, actual, flush=True)
                continue
            image = dfg.compile(configs[spec['config']], task_name=spec.get("task_name", name))
            data = image.serialize()
            digest = sha(data)
            if digest != expected[name]:
                if args.require_release:
                    raise ValueError(f'binary SHA-256 differs from release: {digest}')
                print('binary differs from release', name, digest, file=sys.stderr)
            built[name] = digest
            write(args.output / (name + '.runnable'), data)
            print('built', name, digest, flush=True)
        except Exception as exc:
            failures.append(name)
            print('failed', name, str(exc)[:500], file=sys.stderr, flush=True)
    if failures:
        raise SystemExit(f'{len(failures)} program(s) failed')
    if args.all and not args.check:
        write(args.output / 'sha.json', json.dumps(built, sort_keys=True, indent=2).encode())


if __name__ == '__main__':
    main()

