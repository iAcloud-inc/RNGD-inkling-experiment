from dataclasses import replace
from pathlib import Path
import cbor2
from furiosa.torch._C import ir
def internal(op):
    source=op._dfg_path.read_bytes()
    n=int.from_bytes(source[:8],'little')
    data=cbor2.loads(source[8:8+n])
    graph=data['CommandGraph']
    operators=graph['operators']['operators']
    result,=graph['outputs']
    for kind in ('ClusterSync','DmaCommand'):
        key=graph['producer_map'].pop(result)
        node=operators.pop(key)['option'][kind]
        assert node['output']==result and node.get('shared_input') is None
        result=node['input']
    assert graph['tensors']['inner'][result]['buffer_type']=='Sram'
    graph['outputs']=[result]
    payload=cbor2.dumps(data)
    image=len(payload).to_bytes(8,'little')+payload+source[n+8:]
    ir.Dfg.from_visa(image)
    obj=replace(op,_device_function=op._device_function+'::local')
    obj._dfg_path.write_bytes(image)
    return obj
