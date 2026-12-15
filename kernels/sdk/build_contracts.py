"""Build the SDK6 contract kernels directly from their TCL definitions."""
import argparse
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(1, str(ROOT / 'serving/runtime/rngd/runtime'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'build/serving/runtime/native-build/sdk6-contracts')
    args = parser.parse_args()
    import torch
    import furiosa.tcl as tcl
    import furiosa.torch as ft
    from furiosa.torch._module.runnable import CompileModule
    import inkling_kernels
    # The SDK6 contracts use the original, unpadded vocabulary.
    inkling_kernels.__path__.insert(0, str(HERE / 'legacy'))
    from inkling_compile import export_tcl
    from inkling_experts import expert_compiler_config
    from furiosa.tcl.kernel import specialize_kernel
    from furiosa.torch import compiler
    from furiosa.torch.export.exported_program import preprocess_exported_program
    from sdk6_prebuilt import key, signature
    ft.set_fusion(8)
    records = json.loads((HERE / 'contracts.json').read_bytes())
    unknown = set(args.names) - {r['name'] for r in records}
    if unknown:
        parser.error(f'unknown kernels: {sorted(unknown)}')
    for row in records:
        name = row['name']
        if args.names and name not in args.names:
            continue
        module = importlib.import_module(row['module'])
        if row.get('source'):
            spec = importlib.util.spec_from_file_location(row['module'], HERE / row['source'])
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        kernel = getattr(module, name)
        axes = {axis: getattr(tcl, value['tcl']) if isinstance(value, dict) else value
                for axis, value in row['axes'].items()}
        constants = row['constexpr']
        config = expert_compiler_config() if row['config'] else None
        recorded = row['config'] or ''
        for option in ('implicit_type_casting_all_activation', 'allow_external_operators', 'use_attention_kernel'):
            if option + ':' not in str(config):
                recorded = recorded.replace(option + ': false, ', '')
        if config is not None and str(config) != recorded:
            raise ValueError(f'compiler options differ for {name}')
        operands = [torch.empty_strided(v['shape'], v['stride'], dtype=getattr(torch, v['dtype']))
                    for v in row['operands']]
        graph = export_tcl(kernel, axes, operands, constexpr=constants)
        path = args.output / key(kernel, axes, constants, operands, config).name
        if path.stem != row['key']:
            raise ValueError(f'contract key mismatch for {name}')
        prepared, _ = preprocess_exported_program(graph, None)
        definition = specialize_kernel(kernel, axes, constexpr=constants)
        stamp = signature(graph, definition, compiler.import_dfg(prepared), config)
        if 'release_graph' in row:
            changed = [k for k, v in row['release_graph'].items() if stamp.get(k) != v]
            if changed:
                print('graph differs from release', name, path.stem, changed, file=sys.stderr)
        if args.check:
            print('graph', name, path.stem, flush=True)
            continue
        module = CompileModule.from_exported(graph, compiler_config=config, task_name=f'inkling:{name}')
        data = module.runnable._inner.serialize()
        if hashlib.sha256(data).hexdigest() != row['sha256']:
            print('binary differs from release', name, path.stem, file=sys.stderr)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'require-contract').touch()
        path.write_bytes(data)
        contract = dict(binary=hashlib.sha256(data).hexdigest(), graph=stamp)
        path.with_suffix('.contract.json').write_text(json.dumps(contract, sort_keys=True) + '\n')
        path.with_suffix('.sha256').write_text(hashlib.sha256(data).hexdigest() + '\n')
        print('built', name, path, flush=True)


if __name__ == '__main__':
    main()

