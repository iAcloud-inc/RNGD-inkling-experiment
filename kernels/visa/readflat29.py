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
    assert len(graph['outputs'])in (2,3)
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
opstartqplain=both(rust_kernel(crate_root=base/'tcp23',device_function='startqplain::project'))
@tcl.kernel
def readstartqplain(gate:bf16[Z,X],packed:f8_e4[All,X])->(bf16[Z,X],f8_e4[All,X]):
    newgate,newpacked=tcl.visa.call(opstartqplain,gate,packed,output_types=[tcl.Tensor[tcl.bf16,[Z,X]],tcl.Tensor[tcl.f8_e4,[All,X]]],
        lowered_inputs=[tcl.visa.DramShape(1,[Z,X]),tcl.visa.DramShape(1,[All,X])],
        lowered_outputs=[tcl.visa.SramShape(1,X/1152,[Z/2,X%1152/576,Z%2],X%576),tcl.visa.SramShape(1,All/4352,[All%4352/17],[All%17,X])])
    return newgate,newpacked
oppulloplain=both(rust_kernel(crate_root=base/'tcp23',device_function='pulloplain::project'))
@tcl.kernel
def readpulloplain(gate:bf16[Z,X],out:f8_e4[X,Fout])->(bf16[Z,X],f8_e4[X,Fout]):
    newgate,newout=tcl.visa.call(oppulloplain,gate,out,output_types=[tcl.Tensor[tcl.bf16,[Z,X]],tcl.Tensor[tcl.f8_e4,[X,Fout]]],
        lowered_inputs=[tcl.visa.DramShape(1,[Z,X]),tcl.visa.DramShape(1,[X,Fout])],
        lowered_outputs=[tcl.visa.SramShape(1,X/1152,[Z/2,X%1152/576,Z%2],X%576),tcl.visa.SramShape(1,X/1152,[X%1152/36,Fout/384],[X%36,Fout%384])])
    return newgate,newout
oppullqoplain=both(rust_kernel(crate_root=base/'tcp23',device_function='pullqoplain::project'))
@tcl.kernel
def readpullqoplain(gate:bf16[Z,X],packed:f8_e4[All,X],out:f8_e4[X,Fout])->(bf16[Z,X],f8_e4[All,X],f8_e4[X,Fout]):
    newgate,newpacked,newout=tcl.visa.call(oppullqoplain,gate,packed,out,output_types=[tcl.Tensor[tcl.bf16,[Z,X]],tcl.Tensor[tcl.f8_e4,[All,X]],tcl.Tensor[tcl.f8_e4,[X,Fout]]],
        lowered_inputs=[tcl.visa.DramShape(1,[Z,X]),tcl.visa.DramShape(1,[All,X]),tcl.visa.DramShape(1,[X,Fout])],
        lowered_outputs=[tcl.visa.SramShape(1,X/1152,[Z/2,X%1152/576,Z%2],X%576),tcl.visa.SramShape(1,All/4352,[All%4352/17],[All%17,X]),tcl.visa.SramShape(1,X/1152,[X%1152/36,Fout/384],[X%36,Fout%384])])
    return newgate,newpacked,newout
oppulloqplain=both(rust_kernel(crate_root=base/'tcp23',device_function='pulloqplain::project'))
@tcl.kernel
def readpulloqplain(gate:bf16[Z,X],out:f8_e4[X,Fout],packed:f8_e4[All,X])->(bf16[Z,X],f8_e4[X,Fout],f8_e4[All,X]):
    newgate,newout,newpacked=tcl.visa.call(oppulloqplain,gate,out,packed,output_types=[tcl.Tensor[tcl.bf16,[Z,X]],tcl.Tensor[tcl.f8_e4,[X,Fout]],tcl.Tensor[tcl.f8_e4,[All,X]]],
        lowered_inputs=[tcl.visa.DramShape(1,[Z,X]),tcl.visa.DramShape(1,[X,Fout]),tcl.visa.DramShape(1,[All,X])],
        lowered_outputs=[tcl.visa.SramShape(1,X/1152,[Z/2,X%1152/576,Z%2],X%576),tcl.visa.SramShape(1,X/1152,[X%1152/36,Fout/384],[X%36,Fout%384]),tcl.visa.SramShape(1,All/4352,[All%4352/17],[All%17,X])])
    return newgate,newout,newpacked
opstartqrecur=both(rust_kernel(crate_root=base/'tcp23',device_function='startqrecur::project'))
@tcl.kernel
def readstartqrecur(gate:bf16[Z,X],packed:f8_e4[P,X])->(bf16[Z,X],f8_e4[P,X]):
    newgate,newpacked=tcl.visa.call(opstartqrecur,gate,packed,output_types=[tcl.Tensor[tcl.bf16,[Z,X]],tcl.Tensor[tcl.f8_e4,[P,X]]],
        lowered_inputs=[tcl.visa.DramShape(1,[Z,X]),tcl.visa.DramShape(1,[P,X])],
        lowered_outputs=[tcl.visa.SramShape(1,X/1152,[Z/2,X%1152/576,Z%2],X%576),tcl.visa.SramShape(1,P/3328,[P%3328/13],[P%13,X])])
    return newgate,newpacked
oppullorecur=both(rust_kernel(crate_root=base/'tcp23',device_function='pullorecur::project'))
@tcl.kernel
def readpullorecur(gate:bf16[Z,X],out:f8_e4[X,Fout])->(bf16[Z,X],f8_e4[X,Fout]):
    newgate,newout=tcl.visa.call(oppullorecur,gate,out,output_types=[tcl.Tensor[tcl.bf16,[Z,X]],tcl.Tensor[tcl.f8_e4,[X,Fout]]],
        lowered_inputs=[tcl.visa.DramShape(1,[Z,X]),tcl.visa.DramShape(1,[X,Fout])],
        lowered_outputs=[tcl.visa.SramShape(1,X/1152,[Z/2,X%1152/576,Z%2],X%576),tcl.visa.SramShape(1,X/1152,[X%1152/36,Fout/384],[X%36,Fout%384])])
    return newgate,newout
oppullqorecur=both(rust_kernel(crate_root=base/'tcp23',device_function='pullqorecur::project'))
@tcl.kernel
def readpullqorecur(gate:bf16[Z,X],packed:f8_e4[P,X],out:f8_e4[X,Fout])->(bf16[Z,X],f8_e4[P,X],f8_e4[X,Fout]):
    newgate,newpacked,newout=tcl.visa.call(oppullqorecur,gate,packed,out,output_types=[tcl.Tensor[tcl.bf16,[Z,X]],tcl.Tensor[tcl.f8_e4,[P,X]],tcl.Tensor[tcl.f8_e4,[X,Fout]]],
        lowered_inputs=[tcl.visa.DramShape(1,[Z,X]),tcl.visa.DramShape(1,[P,X]),tcl.visa.DramShape(1,[X,Fout])],
        lowered_outputs=[tcl.visa.SramShape(1,X/1152,[Z/2,X%1152/576,Z%2],X%576),tcl.visa.SramShape(1,P/3328,[P%3328/13],[P%13,X]),tcl.visa.SramShape(1,X/1152,[X%1152/36,Fout/384],[X%36,Fout%384])])
    return newgate,newpacked,newout
oppulloqrecur=both(rust_kernel(crate_root=base/'tcp23',device_function='pulloqrecur::project'))
@tcl.kernel
def readpulloqrecur(gate:bf16[Z,X],out:f8_e4[X,Fout],packed:f8_e4[P,X])->(bf16[Z,X],f8_e4[X,Fout],f8_e4[P,X]):
    newgate,newout,newpacked=tcl.visa.call(oppulloqrecur,gate,out,packed,output_types=[tcl.Tensor[tcl.bf16,[Z,X]],tcl.Tensor[tcl.f8_e4,[X,Fout]],tcl.Tensor[tcl.f8_e4,[P,X]]],
        lowered_inputs=[tcl.visa.DramShape(1,[Z,X]),tcl.visa.DramShape(1,[X,Fout]),tcl.visa.DramShape(1,[P,X])],
        lowered_outputs=[tcl.visa.SramShape(1,X/1152,[Z/2,X%1152/576,Z%2],X%576),tcl.visa.SramShape(1,X/1152,[X%1152/36,Fout/384],[X%36,Fout%384]),tcl.visa.SramShape(1,P/3328,[P%3328/13],[P%13,X])])
    return newgate,newout,newpacked
