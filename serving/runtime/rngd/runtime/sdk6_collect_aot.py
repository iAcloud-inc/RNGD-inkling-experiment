from contextlib import suppress
from hashlib import sha256
import json,os,tempfile,time
from pathlib import Path
from furiosa.torch import compiler
from furiosa.torch.export.exported_program import preprocess_exported_program
from sdk6_prebuilt import key,signature

def capture(kernel,axes,params,ops,config,definition,graph,module,elapsed):
    directory=os.getenv("INKLING_SDK6_COLLECT_NATIVE")
    if not directory:return
    target=Path(directory)
    target.mkdir(exist_ok=True,parents=True)
    exported,_=preprocess_exported_program(graph,None)
    dfg=compiler.import_dfg(exported)
    graph_signature=signature(graph,definition,dfg,config)
    stem=key(kernel,axes,params,ops,config).stem
    fingerprint=sha256(json.dumps(graph_signature,sort_keys=True).encode()).hexdigest()
    dest=target/(stem+"-"+fingerprint)
    if dest.exists():return
    data=module.runnable._inner.serialize()
    if module.runnable._inner.expected_num_fusion!=8:raise ValueError(kernel)
    def meta(v):
        if isinstance(v,(bool,int,float,str)) or v is None:return v
        return str(v)
    row=dict(name=kernel.__name__,module=kernel.__module__,key=stem,graph=graph_signature,
             binary=sha256(data).hexdigest(),seconds=elapsed,
             axes={k:meta(v) for k,v in axes.items()},params={k:meta(v) for k,v in (params or {}).items()},
             ops=[(list(v.shape),list(v.stride()),str(v.dtype)) for v in ops])
    with tempfile.TemporaryDirectory(dir=target,prefix=".capture-") as tmp:
        staging=Path(tmp)/"image";staging.mkdir()
        (staging/(stem+".runnable")).write_bytes(data)
        (staging/(stem+".sha256")).write_text(row["binary"]+"\n")
        (staging/"record.json").write_text(json.dumps(row,sort_keys=True)+"\n")
        try:staging.rename(dest)
        except FileExistsError:pass
    print("INKLING native6_capture="+json.dumps(dict(kernel=row["name"],key=stem,seconds=elapsed,bytes=len(data))),flush=True)
