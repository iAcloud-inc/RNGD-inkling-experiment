import os
from importlib.metadata import version
from pathlib import Path
from furiosa.torch._C import ir
from furiosa.torch._module.runnable import Runnable

NATIVE_B5 = (version('furiosa-torch'),version('furiosa-tcc'))==('2026.4.0','2026.5.0b5')

def emit_page_program(cap, fallback, cache, kernel, args, axes, rows, **constants):
    key=('aged_pages_image',axes['N'],rows)
    if key not in cache:
        cache[key]=None
        directory=os.environ.get('INKLING_AGED_AOT_DIR')
        if directory is None and os.environ.get('INKLING_AOT_DIR'):
            directory=Path(os.environ['INKLING_AOT_DIR'])/'aged_pages'
        if directory and axes['C']==(32 if rows==0 else rows) and NATIVE_B5:
            path=Path(directory)/f"page-{axes['N']}-{rows}.runnable"
            if path.is_file():
                image=ir.Runnable.deserialize(path.read_bytes())
                if image.expected_num_fusion!=8:raise ValueError(f'unexpected fusion level in {path}')
                cache[key]=Runnable(image).to(cap.device)
    image=cache[key]
    if image is None:return fallback(kernel,args,axes,**constants)
    return cap.emit_runnable(image,args,kernel.__name__)
