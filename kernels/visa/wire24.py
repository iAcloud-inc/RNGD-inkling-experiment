from dataclasses import replace
import cbor2
from sram23 import internal
from furiosa.torch._C import ir
def internalize(op,axes):
    op=internal(op)
    buf=op._dfg_path.read_bytes()
    n=int.from_bytes(buf[:8],'little')
    desc=cbor2.loads(buf[8:8+n])
    graph=desc['CommandGraph']
    ops=graph['operators']['operators']
    for j in axes:
        old=graph['inputs'][j]
        candidates=[(i,item['option']['DmaCommand']) for i,item in ops.items() if item['option'].get('DmaCommand',{}).get('input')==old]
        (k,node),=candidates
        new=node['output']
        assert graph['tensors']['inner'][new]['buffer_type']=='Sram'
        assert node.get('shared_input') is None
        assert graph['producer_map'].pop(new)==k
        del ops[k]
        graph['inputs'][j]=new
    payload=cbor2.dumps(desc)
    data=len(payload).to_bytes(8,'little')+payload+buf[n+8:]
    ir.Dfg.from_visa(data)
    name=replace(op,_device_function=op._device_function+'::sr'+''.join(map(str,axes)))
    name._dfg_path.write_bytes(data)
    return name
