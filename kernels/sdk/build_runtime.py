"""Recompile the nine standalone SDK6 programs. Report differences from the release."""
import argparse
import hashlib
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
    parser.add_argument('--output', type=Path, default=ROOT / 'build/serving/runtime/rngd/runtime')
    args = parser.parse_args()
    import torch
    import furiosa.torch as ft
    from furiosa.tcl.kernel import specialize_kernel
    from furiosa.torch._C import ir
    from furiosa.torch._module.runnable import CompileModule
    from accel import config
    from inkling_compile import export_tcl
    from merged_scale_route import merged_route
    from sdk6_fused_down import fused_down
    from sdk6_merged_middle import merged_middle
    from sdk6_fused_projection import vendor_dequant_w13
    from scaled_w13 import scaled_w13
    from fold_activation import fold_w2

    ft.set_fusion(8)
    torch.set_num_threads(1)
    upper = dict(T=1, G=144, B=16, J=8, E=128, R=2304, P=8)
    programs = {
        'scaled-w13-1': (vendor_dequant_w13, upper, {'tiles': 1}, 'vendor_nvfp4_dequant_w13'),
        'sdk6-reference-w13': (scaled_w13, upper, {'tiles': 1}, 'scaled_w13'),
        'merged-middle-prepare': (merged_middle, dict(T=1, K=8, R=2304, F=1152, G=72, B=16), {}, 'merged_middle'),
        'fused-down-limited': (fused_down, dict(J=8, D=1152, G=72, E=128, R=2304, P=8, T=1, B=16), {}, 'fused_down'),
    }
    expected = json.loads((HERE / 'runtime/sha256.json').read_bytes())
    for name in args.names or sorted(expected):
        if name not in expected:
            parser.error(f'unknown program: {name}')
        options = config()
        if name in ('routequant', 'cut-w2-repck64'):
            if name == 'routequant':
                kernel = merged_route
                axes = dict(T=1, D=2304, C=3, E=128, U=1024, K=8, G=144, B=16)
                constants = dict(joint=False)
                operands = (torch.empty(1, 2304, dtype=torch.bfloat16),
                            torch.empty(3, 128, 1024, dtype=torch.bfloat16), torch.empty(128))
            else:
                kernel = fold_w2
                options = None
                constants = {}
                axes = dict(T=1, J=8, G=72, B=16, E=128, H=36, A=32, L=64, R=2304)
                fp8 = torch.float8_e4m3fn
                operands = (torch.empty(1, 8, 72, 16, dtype=fp8), torch.empty(1, 8, 72, dtype=fp8),
                            torch.empty(1, 8), torch.empty(8, dtype=torch.int32),
                            torch.empty(128, 36, 72, 16, 32, dtype=torch.uint8),
                            torch.empty(128, 36, 72, 64, dtype=fp8), torch.empty(128), torch.empty(128))
            graph = export_tcl(kernel, axes, operands, constexpr=constants)
            if not args.check:
                image = CompileModule.from_exported(graph, compiler_config=options,
                                                    task_name='inkling:' + kernel.__name__).runnable._inner
        else:
            if name in programs:
                kernel, axes, constants, task = programs[name]
                dsl = specialize_kernel(kernel, axes, constexpr=constants).dsl
                if name in ('scaled-w13-1', 'sdk6-reference-w13'):
                    options = None
            else:
                task = 'mega_' + name
                dsl = (HERE / 'runtime' / (name + '.tcl')).read_text()
            graph = ir.Dfg.from_tcl(dsl)
            if not args.check:
                image = graph.compile(compiler_config=options, task_name='inkling:' + task)
        if args.check:
            print('graph', name, flush=True)
            continue
        data = image.serialize()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected[name]:
            print('binary differs from release', name, digest, file=sys.stderr)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / (name + '.runnable')).write_bytes(data)
        print('built', name, digest, flush=True)


if __name__ == '__main__':
    main()

