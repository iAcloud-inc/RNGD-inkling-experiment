"""Bind the variant used by each vISA-backed TCL specialization."""
from functools import cache
from pathlib import Path
import sys

from furiosa.tcl.visa import from_rust

rust_kernel = cache(from_rust)
modules = {p.stem for p in Path(__file__).parent.glob('*.py')} - {'visa_inputs'}


def configure(options):
    global tag, keep
    tag = options['tag']
    keep = options.get('dm', False)
    # TCL captures the selected Rust functions when a module is imported.
    for name in modules:
        sys.modules.pop(name, None)

