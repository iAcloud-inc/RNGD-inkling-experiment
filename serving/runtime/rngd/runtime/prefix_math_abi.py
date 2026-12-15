from hashlib import file_digest, sha256
import json
import os
from pathlib import Path

PREFILL_OPTIONS = (
    "INK_MOE","INK_RESIDENT","INK_EXACT_FROM","INK_EXPAND_DIV","INK_EXPAND_FIT",
    "INK_GATHER","INK_GATHER_MIN","INK_PAD56","INK_PAD_MIN","INK_HEAL_WRAPPED","INK_SHARED_POLICY","INK_CACHE_POLICY",
    "INK_MX_GROUP","INK_MX_1024","INK_MX_PREFILL","INK_PREFILL_SCHEDULE","INK_GQA",
    "INK_PREFILL_BATCH","INK_PREFILL_GQA","INK_PAST","INK_PREFILL_EXPERT",
    "INKLING_PREFILL_WIDTH", "INKLING_CAUSAL_SLIDING_PREFILL", "INKLING_FULL_GROUPED_PREFILL",
    "INKLING_CAUSAL_PREFILL_GQA", "INKLING_B16_ROUTE_WIDTH", "INKLING_ROUTE_QUANT",
    "INKLING_CROSS_GROUP", "INKLING_GATE_PAIR", "INKLING_FOLD_POST", "INKLING_POST_NEXT",
    "INKLING_MIDDLE_PREPARE", "INKLING_HF_FULL_TILE", "INKLING_PREFILL_PAGED_OLD",
)


def prefix_state_abi(runtime, aot, env=None):
    runtime, aot = Path(runtime), Path(aot)
    env = os.environ if env is None else env
    digest = sha256()
    for base, label in ((runtime, "runtime"), (aot, "aot")):
        paths = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in (".py", ".runnable"))
        for path in paths:
            digest.update(f"{label}/{path.relative_to(base).as_posix()}\0".encode())
            with path.open("rb") as stream:
                digest.update(file_digest(stream, "sha256").digest())
    image_db=runtime.parents[2]/"bin"/"sha.json"
    if image_db.is_file():digest.update(sha256(image_db.read_bytes()).digest())
    for entry in sorted(runtime.glob('*.json')):digest.update(sha256(entry.read_bytes()).digest())
    options = {name: env.get(name) for name in PREFILL_OPTIONS}
    digest.update(json.dumps(options, sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()
