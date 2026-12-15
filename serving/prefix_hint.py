from hashlib import sha256
from pathlib import Path
from struct import pack
import os

def has_snapshot(ids,namespace,seedfile,budget=256):
    if not seedfile or len(ids)<=budget:return False
    try:
        directory=Path(seedfile).read_text().strip()
        path=Path(directory)
        abi=path.name
        if not path.is_absolute() or len(abi)!=64:return False
        base=sha256(abi.encode())
        if namespace is not None:
            base=sha256(b"inkling/salted/v1\0"+base.digest()+bytes.fromhex(namespace))
        for i in range(0,len(ids)-256,256):
            base.update(pack("<256I",*ids[i:i+256]))
            if len(ids)-(i+256)<=budget:
                key=sha256(f'inkling:{base.hexdigest()}:checkpoint'.encode()).hexdigest()
                if (path/key).is_file():return True
    except (OSError,ValueError,TypeError):return False
    return False
