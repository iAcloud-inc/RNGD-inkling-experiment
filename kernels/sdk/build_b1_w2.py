import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import furiosa.torch as ft
from inkling_compile import compile_tcl_module
from inkling_experts import expert_compiler_config
from quant_split import finish_quant
from quant_table import prepare_table_quant

def build(directory):
    ft.set_fusion(8)
    axes = dict(T=8, D=1152, G=72, B=16)
    activation = torch.empty(8, 1152, dtype=torch.bfloat16)
    block = torch.empty(8, 72, dtype=torch.float32)
    maximum = torch.empty(8, dtype=torch.float32)
    finish = (activation, block, block.clone(), block.clone(), block.clone(), maximum)
    programs = (('prepare.runnable', prepare_table_quant, (activation,)),
                ('finish.runnable', finish_quant, finish))
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staging = Path(temporary)/'b1_w2'
        staging.mkdir()
        manifest = []
        for name, kernel, inputs in programs:
            module = compile_tcl_module(kernel, axes, inputs, compiler_config=expert_compiler_config())
            binary = module.runnable._inner.serialize()
            (staging/name).write_bytes(binary)
            (staging / name).with_suffix(".sha256").write_text(sha256(binary).hexdigest() + "\n")
            manifest.append(f'{sha256(binary).hexdigest()}  {name}')
        (staging/'SHA256SUMS').write_text('\n'.join(manifest)+'\n')
        staging.rename(directory)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    build(parser.parse_args().output)
