"""Lower or compile the 36 specialized batch programs in scale/compiled."""
import argparse
import hashlib
import json
from pathlib import Path

import furiosa.torch as ft
from furiosa.torch._C import ir
from furiosa.torch.config import CompilerConfig, TacticHintConfig

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--output', type=Path, default=HERE.parents[1] / 'build/scale/compiled')
    args = parser.parse_args()
    ft.set_fusion(8)
    config = CompilerConfig(
        implicit_type_casting=False,
        tactic_hint=TacticHintConfig.ForLlmModelIOBound,
        scheduler_beam_search=False, hierarchical_tactic_population=False,
        max_num_unique_shapes=2, expected_total_beam_states=8, local_population_threshold=2,
    )
    programs = {p.stem: p for p in (HERE / 'tcl').glob('*.json')}
    for name in args.names or sorted(programs):
        path = programs[name]
        options = json.loads(path.read_bytes())
        graph = ir.Dfg.from_tcl(path.with_suffix('.tcl').read_text())
        if args.check:
            print('graph', name)
            continue
        label = f"inkling:vendor_{options['batch']}_{options['name']}"
        result = graph.compile(compiler_config=config, task_name=label).serialize()
        digest = hashlib.sha256(result).hexdigest()
        if options['sha256'] != digest:
            raise ValueError(f'{name}: unexpected binary {digest}')
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / (name + '.runnable')).write_bytes(result)
        (args.output / path.name).write_bytes(path.read_bytes())
        print('built', name, digest)


if __name__ == '__main__':
    main()

