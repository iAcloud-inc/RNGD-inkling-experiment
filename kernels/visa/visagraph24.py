from __future__ import annotations
import furiosa.tcl as tcl
from visa_inputs import tag, keep, rust_kernel
import furiosa.tcl.visa
import os
from pathlib import Path
base=Path(__file__).resolve().parent
os.environ['FURIOSA_VISA_DFG_DIR']=str((base/'dfg23').resolve())
flavor=tag
from sram23 import internal
op=rust_kernel(crate_root=base/'tcp23',device_function=flavor+'::project')

if keep:op=internal(op)
@tcl.kernel
def projection(act:f8_e4[K],ids:i32[J],w:u8[E,S,G,M,P],s:f8_e4[E,S,G,M,B])->f32[J,S,G,M]:
    mat:f4_e2[E,S,G,M,K]=tcl.transmute(w,element_type=tcl.f4_e2,output_axis=K)
    raw:f32[J,S,G,M]=tcl.visa.call(op,act,ids,mat,s,
        lowered_inputs=[tcl.visa.DramShape(1,K),tcl.visa.DramShape(1,J),tcl.visa.DramShape(1,[E,S,G,M,K]),tcl.visa.DramShape(1,[E,S,G,M,B])],
        lowered_outputs=[tcl.visa.SramShape(1,J/4,[J%4,S],[G,M,'1 @ 2']) if keep else tcl.visa.DramShape(1,[J,S,G,M])])
    return raw
@tcl.kernel
def downproj(act:f8_e4[J,K],ids:i32[J],w:u8[E,S,G,M,P],s:f8_e4[E,S,G,M,B])->f32[J,S,G,M]:
    mat:f4_e2[E,S,G,M,K]=tcl.transmute(w,element_type=tcl.f4_e2,output_axis=K)
    raw:f32[J,S,G,M]=tcl.visa.call(op,act,ids,mat,s,
        lowered_inputs=[tcl.visa.DramShape(1,[J,K]),tcl.visa.DramShape(1,J),tcl.visa.DramShape(1,[E,S,G,M,K]),tcl.visa.DramShape(1,[E,S,G,M,B])],
        lowered_outputs=[tcl.visa.SramShape(1,J/4,[J%4,S],[G,M,'1 @ 2']) if keep else tcl.visa.DramShape(1,[J,S,G,M])])
    return raw
