from __future__ import annotations
import furiosa.tcl as tcl
from visa_inputs import tag, keep, rust_kernel
import furiosa.tcl.visa,os,cbor2
from dataclasses import replace
from pathlib import Path
from furiosa.torch._C import ir
def both(op):
    source=op._dfg_path.read_bytes()
    n=int.from_bytes(source[:8],'little')
    data=cbor2.loads(source[8:8+n])
    graph=data['CommandGraph']
    operators=graph['operators']['operators']
    assert len(graph['outputs'])==2
    for index,result in enumerate(graph['outputs']):
        for kind in ('ClusterSync','DmaCommand'):
            key=graph['producer_map'].pop(result)
            node=operators.pop(key)['option'][kind]
            assert node['output']==result and node.get('shared_input') is None
            result=node['input']
        assert graph['tensors']['inner'][result]['buffer_type']=='Sram'
        graph['outputs'][index]=result
    payload=cbor2.dumps(data)
    image=len(payload).to_bytes(8,'little')+payload+source[n+8:]
    ir.Dfg.from_visa(image)
    obj=replace(op,_device_function=op._device_function+'::pairdm')
    obj._dfg_path.write_bytes(image)
    return obj
base=Path(__file__).resolve().parent
os.environ['FURIOSA_VISA_DFG_DIR']=str((base/'dfg23').resolve())
early=both(rust_kernel(crate_root=base/'tcp23',device_function='early::project'))
@tcl.kernel
def read(gate:bf16[Z,X],mat:bf16[X,H,G,D])->(bf16[Z,X],bf16[X,H,G,D]):
    router,proj=tcl.visa.call(early,gate,mat,output_types=[tcl.Tensor[tcl.bf16,[Z,X]],tcl.Tensor[tcl.bf16,[X,H,G,D]]],
        lowered_inputs=[tcl.visa.DramShape(1,[Z,X]),tcl.visa.DramShape(1,[X,H,G,D])],
        lowered_outputs=[tcl.visa.SramShape(1,X/1152,[Z/2,X%1152/576,Z%2],X%576),tcl.visa.SramShape(1,X/1152,[X%1152/36,H],[X%36,G,D])])
    return router,proj
