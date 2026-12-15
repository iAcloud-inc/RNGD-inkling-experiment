import argparse
from pathlib import Path

import furiosa.torch as ft
import torch

from fold_activation import fold_w2
from inkling_compile import compile_tcl_module


def build(output):
    ft.set_fusion(8)
    torch.set_num_threads(2)
    fp8 = torch.float8_e4m3fn
    axes = dict(T=1, J=8, G=72, B=16, E=128, H=36, A=32, L=64, R=2304)
    operands = (
        torch.empty(1, 8, 72, 16, dtype=fp8),
        torch.empty(1, 8, 72, dtype=fp8),
        torch.empty(1, 8),
        torch.empty(8, dtype=torch.int32),
        torch.empty(128, 36, 72, 16, 32, dtype=torch.uint8),
        torch.empty(128, 36, 72, 64, dtype=fp8),
        torch.empty(128),
        torch.empty(128),
    )
    image = compile_tcl_module(fold_w2, axes, operands).runnable._inner
    if image.expected_num_fusion != 8:
        raise ValueError("W2 requires all eight RNGD PEs")
    output.write_bytes(image.serialize())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
