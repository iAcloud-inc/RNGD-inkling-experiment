from hashlib import file_digest
import os
from pathlib import Path

from furiosa.torch._C import ir
from furiosa.torch._module.runnable import Runnable


def load_single_w13(aot, device):
    folder = Path(aot) / "b1_w13"
    if os.environ.get("INKLING_B1_W13_EXACT", "0") != "1" or not folder.exists():
        return None
    manifest = [line.split() for line in (folder / "SHA256SUMS").read_text().splitlines()]
    if [name for _, name in manifest] != ["w13-fused.runnable"]:
        raise ValueError("B1 W13 manifest must contain the fused program")
    digest, name = manifest[0]
    with (folder / name).open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError(f"B1 W13 SHA-256 mismatch for {name}")
        source.seek(0)
        return Runnable(ir.Runnable.deserialize(source.read())).to(device)


def quantize_single_w13(capture, program, activation):
    return capture.emit_runnable(program, (activation,), "w13_quant_single")
