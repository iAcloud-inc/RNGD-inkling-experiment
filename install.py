"""Install locally built Inkling programs and link the supplied environments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parent


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_lock(key):
    return json.loads((SOURCE / 'locks' / f'{key}.json').read_bytes())


def validate_sources():
    for name, expected in read_lock('source').items():
        path = SOURCE / name
        if not path.resolve().is_relative_to(SOURCE) or path.is_symlink() or digest(path) != expected:
            raise ValueError(f'Invalid source file: {name}')
        if path.suffix == '.py':
            compile(path.read_bytes(), name, 'exec')
        if path.suffix == '.sh':
            subprocess.run(['bash', '-n', str(path)], check=True)


def install_built(stage, args):
    build = SOURCE / 'build'
    programs = json.loads((SOURCE / 'kernels/kernels.json').read_bytes())
    binary = build / 'kernels/bin'
    hashes = json.loads((binary / 'sha.json').read_bytes())
    if programs.keys() != hashes.keys():
        raise ValueError('Incomplete serving/bin build')
    for name, value in hashes.items():
        if digest(binary / (name + '.runnable')) != value:
            raise ValueError(f'Invalid build output: {name}')

    runtime = build / 'serving/runtime'
    native = runtime / 'native-build'
    contracts = json.loads((SOURCE / 'kernels/sdk/contracts.json').read_bytes())
    contract_dir = native / 'sdk6-contracts'
    if not (contract_dir / 'require-contract').is_file():
        raise ValueError('Missing SDK6 contract verification marker')
    for row in contracts:
        path = native / 'sdk6-contracts' / (row['key'] + '.runnable')
        value = digest(path)
        if value != path.with_suffix('.sha256').read_text().strip():
            raise ValueError(f'Invalid SDK6 output: {path.name}')
        if row['name'] == 'mx_decode' and 'C' in row['axes'] and value != row['sha256']:
            raise ValueError('MXFP8 output does not match the worker ABI')
    for name in json.loads((SOURCE / 'kernels/sdk/runtime/sha256.json').read_bytes()):
        if not (runtime / 'rngd/runtime' / (name + '.runnable')).is_file():
            raise FileNotFoundError(name)
    for spec in (SOURCE / 'kernels/sdk/tcl').glob('*.json'):
        path = build / 'scale/compiled' / spec.name
        if digest(path.with_suffix('.runnable')) != json.loads(path.read_bytes())['sha256']:
            raise ValueError(f'Invalid batch program: {spec.stem}')
    aot = native / 'sdk6-aot/aot'
    for name, expected in json.loads((aot / 'sdk6-manifest.json').read_bytes())['sha256'].items():
        if digest(aot / name) != expected:
            raise ValueError(f'Invalid quantizer: {name}')
    if digest(aot / 'b1_w2/finish.runnable') != (aot / 'b1_w2/finish.sha256').read_text().strip():
        raise ValueError('Invalid B1 W2 output')

    for src, dst in [(binary, 'serving/bin'), (runtime, 'serving/runtime'),
                     (build / 'scale/compiled', 'scale/compiled'),
                     (build / 'sdk6-vendor-kernels', 'worker/sdk6-vendor-kernels')]:
        shutil.copytree(src, stage / dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('cut-w2-repck64', 'scaled-w13-1'):
        path = stage / 'serving/runtime/rngd/runtime' / (name + '.runnable')
        path.with_suffix('.sha256').write_text(digest(path) + '\n')
    links = {
        'http-env': str(args.http_env.resolve(strict=True)),
        'sdk-current/tcl': str(args.sdk.resolve(strict=True)),
        'vendor/moon57': str(args.mooncake.resolve(strict=True)),
        'serving/runtime/sdk6-vendor-kernels': '../../worker/sdk6-vendor-kernels',
        'serving/runtime/native-build/sdk6-full': '../../../sdk-current/tcl/lib/python3.12/site-packages',
        'serving/runtime/rngd/aot': '../native-build/sdk6-aot/aot',
        'worker/sdk6release/aot': '../../serving/runtime/native-build/sdk6-aot/aot',
    }
    for name, target in links.items():
        path = stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target, target_is_directory=True)
    (stage / 'locks').mkdir(exist_ok=True)
    (stage / 'locks/links.json').write_text(json.dumps(links, indent=2) + '\n')
    subprocess.run(['cc', '-shared', '-fPIC', '-O2', str(SOURCE / 'serving/loopback.c'),
                    '-ldl', '-o', str(stage / 'vendor/loopback57.so')], check=True)
    return ''.join(f'{digest(p)}  {p.relative_to(stage)}\n' for p in sorted(stage.rglob('*'))
                   if not p.is_symlink() and p.is_file())



def prepare_tables(stage, model):
    name = 'inkling-input-tables.safetensors'
    target = model / name
    if target.exists():
        return
    weights = 'model-00001-of-00001.safetensors'
    lock = read_lock('model')
    if digest(model / weights) != lock[weights]:
        raise ValueError('Unexpected Inkling weights. Check the Hugging Face revision.')
    with tempfile.TemporaryDirectory(dir=model, prefix='.tables-') as folder:
        (Path(folder) / weights).symlink_to(model / weights)
        subprocess.run(['bash', '-ec', """
            source env.sh
            export PYTHONPATH="$PWD/serving/runtime/rngd/runtime:$PWD/serving/runtime/sdk6-vendor-kernels:$PYTHONPATH"
            exec sdk-current/tcl/bin/python -B -m inkling_kernels.inkling_input_tables "$1"
        """, 'prepare-tables', folder], cwd=stage, check=True)
        path = Path(folder) / name
        # safetensors metadata ordering varies. Match the original release header.
        with path.open('r+b') as f:
            size = int.from_bytes(f.read(8), 'little')
            header = json.loads(f.read(size))
            order = ('residual_sha256', 'embedding_sha256', 'inverse_sha256',
                     'format', 'embedding_gain_sha256')
            header['__metadata__'] = {k: header['__metadata__'][k] for k in order}
            encoded = json.dumps(header, separators=(',', ':')).encode()
            if len(encoded) > size:
                raise ValueError('Unexpected input table header')
            f.seek(8)
            f.write(encoded.ljust(size))
        if digest(path) != lock[name]:
            raise ValueError('Generated input tables do not match the release')
        os.link(path, target)


def install(args):
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise RuntimeError('Installation requires an x86-64 Linux host')
    model = args.checkpoint.resolve(strict=True)
    target = args.destination.absolute()
    if target.exists() or target.is_symlink() or any(ch.isspace() or ch == ':' for ch in str(target)):
        raise ValueError('Choose a new directory without spaces or colons')
    target.parent.mkdir(parents=True, exist_ok=True)
    os.umask(0o077)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.inkling-') as temporary:
        stage = Path(temporary) / 'app'
        stage.mkdir()
        listing = install_built(stage, args)
        for name, sha in read_lock('source').items():
            dst = stage / name
            if dst.exists() or dst.is_symlink():
                raise FileExistsError(name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / name, dst)
            listing += f'{sha}  {name}\n'
        (stage / 'SHA256SUMS').write_text(listing)
        prepare_tables(stage, model)
        subprocess.run([sys.executable, 'stack.py', 'attach', '--checkpoint', str(model)],
                       cwd=stage, check=True)
        subprocess.run([sys.executable, 'stack.py', 'verify'], cwd=stage, check=True)
        stage.rename(target)
    print(f'Ready to start in {target}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-source', action='store_true')
    flags = ('sdk', 'http-env', 'mooncake', 'checkpoint', 'destination')
    for flag in flags:
        parser.add_argument('--' + flag, type=Path)
    options = parser.parse_args()
    validate_sources()
    if options.check_source:
        print('Sources and shell syntax verified')
    elif any(getattr(options, f.replace('-', '_')) is None for f in flags):
        parser.error('specify ' + ' '.join('--' + f for f in flags))
    else:
        install(options)

