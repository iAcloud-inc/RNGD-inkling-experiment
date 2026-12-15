from __future__ import annotations

import argparse
import json
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch
from furiosa.torch import set_fusion

from inkling_compile import compile_tcl_module, export_tcl
from inkling_experts import expert_compiler_config
from quant_split import finish_quant, prepare_amax, prepare_exact_scale
from quant_table import prepare_table_quant
from quant_tiled import finish_quant_tiled, prepare_amax_tiled, prepare_exact_scale_tiled, prepare_table_quant_tiled
from quantizers import BASE_WIDTHS, OPTIONAL_WIDTH, OPTIONAL_WIDTHS, quantizer_names, verify_artifacts


def specs(batch, tile_b8=False):
    rows = batch * 8
    bf16, fp32 = torch.bfloat16, torch.float32
    w13 = dict(T=batch, D=2304, G=144, B=16)
    w2 = dict(T=rows, D=1152, G=72, B=16)

    def activation(axes):
        return (torch.empty((axes["T"], axes["D"]), dtype=bf16),)

    def finish_operands(axes):
        block = torch.empty((axes["T"], axes["G"]), dtype=fp32)
        row = torch.empty((axes["T"],), dtype=fp32)
        return (*activation(axes), block, block.clone(), block.clone(), block.clone(), row)

    scale = (
        torch.empty((rows, 72), dtype=fp32),
        torch.empty((rows,), dtype=fp32),
        torch.empty((rows,), dtype=fp32),
    )
    programs = (
        (prepare_table_quant, w13, activation(w13), None),
        (finish_quant, w13, finish_operands(w13), None),
        (prepare_amax, w2, activation(w2), None),
        (prepare_exact_scale, dict(T=rows, G=72), scale, {"inv": 0.25}),
        (prepare_exact_scale, dict(T=rows, G=72), scale, {"inv": 1.0 / 6.0}),
        (finish_quant, w2, finish_operands(w2), None),
    )
    if not tile_b8:
        return programs
    tile_kernels = (prepare_table_quant_tiled, finish_quant_tiled, prepare_amax_tiled,
                    prepare_exact_scale_tiled, prepare_exact_scale_tiled, finish_quant_tiled)
    return tuple((kernel, dict(axes, Tile=8 if index < 2 else 64), operands, constexpr)
                 for index, (kernel, (_, axes, operands, constexpr)) in enumerate(zip(tile_kernels, programs, strict=True)))


def build(directory, widths, export_only, tile_b8):
    for batch in widths:
        for name, (kernel, axes, operands, constexpr) in zip(quantizer_names(batch), specs(batch, tile_b8), strict=True):
            print(name, flush=True)
            if export_only:
                export_tcl(kernel, axes, operands, constexpr=constexpr)
            else:
                result = compile_tcl_module(
                    kernel, axes, operands, constexpr=constexpr, compiler_config=expert_compiler_config(),
                )
                (directory / name).write_bytes(result.runnable._inner.serialize())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--extend", type=Path, help="add a width to a verified artifact directory")
    parser.add_argument("--width", type=int, choices=OPTIONAL_WIDTHS, help="width to add with --extend (default B8)")
    parser.add_argument("--tile-b8", action="store_true", help="build B16/B32 programs around the verified B8 tiles")
    args = parser.parse_args()
    set_fusion(8)
    if args.width is not None and args.extend is None:
        parser.error("an optional width requires --extend")
    if args.tile_b8 and args.width not in (16, 32):
        parser.error("B8 tiling requires --width 16 or 32")
    widths = (args.width or OPTIONAL_WIDTH,) if args.extend else BASE_WIDTHS
    if args.export_only:
        build(None, widths, True, args.tile_b8)
        return
    if args.output is None or args.output.exists():
        parser.error("provide an output directory that does not yet exist")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as scratch:
        directory = Path(scratch) / "aot"
        directory.mkdir()
        if args.extend:
            for width in verify_artifacts(args.extend):
                for name in quantizer_names(width):
                    copyfile(args.extend / name, directory / name)
        build(directory, widths, False, args.tile_b8)
        manifest = []
        for path in sorted(directory.glob("*.runnable")):
            with path.open("rb") as stream:
                manifest.append(f'{file_digest(stream, "sha256").hexdigest()}  {path.name}')
        (directory / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
        digests = {line.split()[1]: line.split()[0] for line in manifest}
        complete = [w for w in sorted(set(BASE_WIDTHS + OPTIONAL_WIDTHS))
                    if all(name in digests for name in quantizer_names(w))]
        (directory / "sdk6-manifest.json").write_text(
            json.dumps(dict(widths=complete, sha256=digests), indent=2) + "\n")
        directory.rename(args.output)


if __name__ == "__main__":
    main()
