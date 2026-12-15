import ctypes
from errno import EEXIST
import os
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

COMPONENTS = ("furiosa-native-llm-common", "furiosa-torch", "furiosa-kernels")
MEMBER = re.compile(r"([0-9a-f]{16})/(key|output)\.bin")


def restore(bundle_path, cache_path, components):
    root = Path(cache_path)
    root.mkdir(parents=True, exist_ok=True)


    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    installed = present = partial = 0
    with ZipFile(bundle_path) as bundle:
        expected = json.loads(bundle.read("versions.json"))
        if expected != components:
            return {"sdk_match": False}
        manifest = json.loads(bundle.read("sha256.json"))
        keys = set()
        for entry in manifest:
            match = MEMBER.fullmatch(entry)
            if match is None:
                raise ValueError(f"unexpected native cache entry {entry}")
            keys.add(match[1])
        if len(manifest) != 2 * len(keys):
            raise ValueError("incomplete native cache manifest")
        for key in sorted(keys):
            target = root / key
            if target.exists():
                if not (target / "key.bin").is_file() or not (target / "output.bin").is_file():
                    partial += 1
                    continue
                if sha256((target / "key.bin").read_bytes()).hexdigest() != manifest[f"{key}/key.bin"]:
                    raise ValueError(f"native compiler key collision for {key}")
                present += 1
                continue
            with TemporaryDirectory(dir=root, prefix=".inkling-") as temporary:
                entry = Path(temporary) / key
                entry.mkdir()
                for name in ("key.bin", "output.bin"):
                    member = f"{key}/{name}"
                    data = bundle.read(member)
                    if not data or sha256(data).hexdigest() != manifest[member]:
                        raise ValueError(f"invalid native cache payload {member}")
                    (entry / name).write_bytes(data)
                if rename(-100, os.fsencode(entry), -100, os.fsencode(target), 1) == 0:
                    installed += 1
                else:
                    code = ctypes.get_errno()
                    if code != EEXIST:
                        raise OSError(code, os.strerror(code), str(target))
                    present += 1
    return {"sdk_match": True, "installed": installed, "present": present, "partial": partial}


def hydrate(aot):
    from furiosa.torch import config

    bundle = Path(aot) / "attention-cache.zip"
    if not bundle.is_file():
        return
    cfg = config.get_cache_config()
    root = cfg.root_dir
    if not root:
        return
    from importlib.metadata import PackageNotFoundError
    try:
        versions = {pkg: version(pkg) for pkg in COMPONENTS}
    except PackageNotFoundError as missing:
        result = {"sdk_match": False, "missing": missing.name}
    else:
        result = restore(bundle, root, versions)
    print("INKLING native_cache=" + json.dumps(result, sort_keys=True), flush=True)
