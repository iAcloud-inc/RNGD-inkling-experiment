import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

from .inkling_input import EMBEDDING_ROWS, HIDDEN_SIZE

TABLE_NAME = "inkling-input-tables.safetensors"
_TABLE_FORMAT = "inkling-stage1-group16-eps1e-6-v2"
_CHECKPOINT_NAME = "model-00001-of-00001.safetensors"
_EMBEDDING = "model.llm.embed.weight"
_GAIN = "model.llm.embed_norm.weight"


def _digest(tensor):
    data = memoryview(tensor.contiguous().view(torch.uint8).numpy()).cast("B")
    return hashlib.sha256(data).hexdigest()


def _fingerprint(embedding, gain, residual, inverse):
    return {
        "format": _TABLE_FORMAT,
        "embedding_sha256": _digest(embedding),
        "embedding_gain_sha256": _digest(gain),
        "residual_sha256": _digest(residual),
        "inverse_sha256": _digest(inverse),
    }


def load_input_tables(folder, checkpoint):
    """Validate the file against the checkpoint before allocating device tensors."""
    path = Path(folder) / TABLE_NAME
    prepare = f"python -m inkling_kernels.inkling_input_tables {folder}"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}. Run {prepare}")
    with safe_open(path, framework="pt", device="cpu") as table:
        metadata = table.metadata() or {}
        if metadata.get("format") != _TABLE_FORMAT:
            raise ValueError(f"unsupported input table format in {path}. Run {prepare}")
        residual = table.get_tensor("residual")
        inverse = table.get_tensor("inverse")
    if residual.shape != (EMBEDDING_ROWS, HIDDEN_SIZE) or residual.dtype != torch.bfloat16:
        raise ValueError(f"invalid BF16 residual table in {path}")
    if inverse.shape != (EMBEDDING_ROWS,) or inverse.dtype != torch.float32:
        raise ValueError(f"invalid FP32 inverse RMS table in {path}")
    fingerprint = _fingerprint(checkpoint.get_tensor(_EMBEDDING), checkpoint.get_tensor(_GAIN), residual, inverse)
    if metadata != fingerprint:
        raise ValueError(f"input table SHA-256 mismatch in {path}. Run {prepare}")
    return residual, inverse.reshape(-1, 64)


@torch.inference_mode()
def prepare_input_tables(folder):
    """Build the table once on CPU using the SDK's TCL interpreter."""
    from furiosa.tcl.kernel import specialize_kernel
    from furiosa.torch._module.kernel import TclFunction as TclModule
    from safetensors.torch import save_file

    from .inkling_input import prepare_inkling_input

    folder = Path(folder)
    with safe_open(folder / _CHECKPOINT_NAME, framework="pt", device="cpu") as source:
        embedding = source.get_tensor(_EMBEDDING)
        gain = source.get_tensor(_GAIN)
    if embedding.shape != (EMBEDDING_ROWS, HIDDEN_SIZE) or embedding.dtype != torch.bfloat16:
        raise ValueError("unexpected Inkling embedding shape or dtype")
    if gain.shape != (HIDDEN_SIZE,) or gain.dtype != torch.bfloat16:
        raise ValueError("unexpected Inkling embedding norm gain shape or dtype")

    residual = torch.empty_like(embedding)
    inverse = torch.empty(EMBEDDING_ROWS, dtype=torch.float32)
    modules = {}
    for offset in range(0, EMBEDDING_ROWS, 1024):
        tile = embedding[offset:offset + 1024]
        width = tile.shape[0]
        if width not in modules:
            axes = {"T": width, "D": HIDDEN_SIZE}
            modules[width] = TclModule(specialize_kernel(prepare_inkling_input, axes))
        rows, scales = modules[width](tile, gain)
        residual[offset:offset + width].copy_(rows)
        inverse[offset:offset + width].copy_(scales)

    output = folder / TABLE_NAME
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as file:
        temporary = Path(file.name)
    try:
        metadata = _fingerprint(embedding, gain, residual, inverse)
        save_file({"residual": residual, "inverse": inverse}, temporary, metadata=metadata)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    torch.set_num_threads(4)
    print(prepare_input_tables(parser.parse_args().checkpoint_dir))
