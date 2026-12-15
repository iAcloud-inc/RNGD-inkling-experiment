"""Prepare the SDK6 compatibility imports in a local copy of furiosa.kernels."""
from pathlib import Path
import shutil
import tempfile

import furiosa.kernels


def main():
    source = Path(furiosa.kernels.__file__).resolve().parent
    output = Path(__file__).resolve().parents[2] / 'build/sdk6-vendor-kernels'
    if output.exists():
        raise FileExistsError(f'Choose a clean build directory: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'sdk6-vendor-kernels'
        kernels = stage / 'furiosa/kernels'
        shutil.copytree(source, kernels, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        common = kernels / 'common'
        with (common / 'contract.py').open('a') as f:
            f.write('\neinsum_dpe_typed = einsum_dpe\nfine_grained_fp8_einsum_ve = block_quantized_fp8_einsum\n')
        with (common / 'rms_norm.py').open('a') as f:
            f.write('\nrms_norm_bf16_naive = rms_norm_bf16\nrms_norm_no_scale_bf16_naive = rms_norm_no_scale_bf16\n')
        (common / 'blockwise_moe_index.py').write_text('from .moe.blockwise.index import *\n')
        (common / 'weight_stationary_moe_index.py').write_text(
            'from .moe.weight_stationary.index import active_expert_ids_and_valid_eo\n')
        stage.rename(output)
    print(output)


if __name__ == '__main__':
    main()

