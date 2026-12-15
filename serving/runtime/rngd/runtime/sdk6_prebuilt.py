import hashlib
import json
from pathlib import Path

from furiosa.torch import compiler
from furiosa.torch._C import ir
from furiosa.torch._module.runnable import CompileModule, Runnable
from furiosa.torch.export import ExportedProgramWeight
from furiosa.torch.export.exported_program import preprocess_exported_program

r = Path(__file__).resolve().parents[2] / "native-build/sdk6-contracts"

def config_digest(config):
    return hashlib.sha256(("default" if config is None else str(config)).encode()).hexdigest()

def key(kernel, axes, params, ops, config):
    record = [kernel.__module__, kernel.__name__,
              sorted((k, str(v)) for k, v in axes.items()),
              sorted((k, str(v)) for k, v in (params or {}).items()),
              [(list(o.shape), list(o.stride()), str(o.dtype)) for o in ops], config is not None]
    return r / (hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest() + ".runnable")

def signature(graph, definition, dfg, config):
    return {
        "dsl": hashlib.sha256(definition.dsl.encode()).hexdigest(),
        "printable_graph": hashlib.sha256(dfg.pprint().encode()).hexdigest(),
        "mutation": list(dfg.mutated_input_indices),
        "output_spec": str(graph.call_spec.out_spec),
        "compiler_policy": config_digest(config),
    }

def load(path, graph, definition=None, config=None):
    cached=load_local(path,graph,definition,config)
    if cached is not None:return cached
    manifest=path.with_suffix(".sha256")
    if not path.is_file() or not manifest.is_file():
        return None
    prepared,reconstruct=preprocess_exported_program(graph,None)
    dfg=compiler.import_dfg(prepared)
    require=path.parent/"require-contract"
    if require.is_file():
        stamp=path.with_suffix(".contract.json")
        if definition is None or not stamp.is_file():
            return None
        expected=json.loads(stamp.read_text())
        if expected["graph"]!=signature(graph,definition,dfg,config):
            return None
        if expected["binary"]!=manifest.read_text().strip():
            raise ValueError(f"native6 binary and graph manifests disagree: {path}")
    elif (path.parent/"require-source").exists():
        stamp=path.with_suffix(".source")
        if definition is None or not stamp.is_file():
            return None
        if hashlib.sha256(definition.dsl.encode()).hexdigest()!=stamp.read_text().strip():
            return None
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=manifest.read_text().strip():
        raise ValueError(path)
    image=ir.Runnable.deserialize(data)
    if image.expected_num_fusion!=8:
        raise ValueError(path)
    return CompileModule(Runnable(image,dfg.mutated_input_indices),ExportedProgramWeight(prepared),reconstruct)


def load_local(path,graph,definition,config):
    import os
    store=os.getenv('INKLING_SDK6_COLLECT_NATIVE')
    if not store:return None
    choices=list(Path(store).glob(path.stem+"-*/record.json"))
    if not choices:return None
    prepared,reconstruct=preprocess_exported_program(graph,None)
    dfg=compiler.import_dfg(prepared)
    current=signature(graph,definition,dfg,config)
    for choice in choices:
        record=json.loads(choice.read_text())
        if record['graph']!=current or record['key']!=path.stem:continue
        binary=choice.parent/path.name
        payload=binary.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=record['binary']:raise ValueError(binary)
        image=ir.Runnable.deserialize(payload)
        assert image.expected_num_fusion==8
        print("reused",record["name"],path.stem[:10],flush=True)
        return CompileModule(Runnable(image,dfg.mutated_input_indices),ExportedProgramWeight(prepared),reconstruct)
    return None
