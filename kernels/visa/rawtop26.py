from __future__ import annotations
import furiosa.tcl as tcl
from visa_inputs import tag, keep, rust_kernel
import furiosa.tcl.visa,os
from pathlib import Path
from wire24 import internalize
policy=tag.split('_')[0][3:]
aid=False
activation=True
binding=tuple(k for k,need in enumerate((activation,aid)) if need)
def internal(op):
    return internalize(op,binding)

from speedgate import typecast,binary_mul,batch_middle,reduce_sum,fixed_post_mlp
from gate25 import rgunit as gateit
from fastm import table_lookup,upstore,dnstore
from furiosa.kernels.common.tensor import broadcast_to
base=Path(__file__).resolve().parent
os.environ['FURIOSA_VISA_DFG_DIR']=str((base/'dfg23').resolve())
up=internal(rust_kernel(crate_root=base/'tcp23',device_function=('stream' if aid else 'up3')+'::project'))
down=internal(rust_kernel(crate_root=base/'tcp23',device_function=('downid' if aid else 'down2')+'::project'))
@tcl.kernel
def native(skip:f32[B,X],x:bf16[B,X],gate:bf16[E,X],bias:f32[E],
           wu:u8[E,Y,H,P],su:f8_e4[E,Y,H],gu:f32[E],wd:f8_e4[E,Y,I,V],gd:f32[E],
           hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],K:tcl.Axis,F:tcl.Axis,V:tcl.Axis,
           style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    S=tcl.Axis(64)
    U=tcl.Axis(3)
    M=tcl.Axis(12)
    J=tcl.Axis(2)
    A=tcl.Axis(18)
    Half=tcl.Axis(1152)
    Quarter=tcl.Axis(576)
    weights,ids=gateit(x,gate,bias,K,style,bcast)
    ix:i32[K]=tcl.reshape(ids)
    it:i16[B,K]=typecast(ids,tcl.i16)
    top:f32[B,K]=table_lookup(it,gu)
    packed:u8[E,S,U,M,Half]=tcl.reshape(wu)
    mat:f4_e2[E,S,U,M,X]=tcl.transmute(packed,element_type=tcl.f4_e2,output_axis=X)
    scales:f8_e4[E,S,U,M,H]=tcl.reshape(su)
    xx:bf16[X]=tcl.reshape(x)
    act:f8_e4[X]=typecast(xx,tcl.f8_e4)
    distributed:f8_e4[K,S,X]=broadcast_to(act,[K,S,X])
    raw:f32[K,S,U,M]=tcl.visa.call(up,distributed,ix,mat,scales,
        lowered_inputs=[tcl.visa.SramShape(1,K/4,[K%4,S],X) if activation else tcl.visa.DramShape(1,X),tcl.visa.SramShape(1,K/4,'1 @ 256',K%4) if aid else tcl.visa.DramShape(1,K),tcl.visa.DramShape(1,[E,S,U,M,X]),tcl.visa.DramShape(1,[E,S,U,M,H])],
        lowered_outputs=[tcl.visa.SramShape(1,K/4,[K%4,S],[U,M,'1 @ 2'])])
    upper:f32[B,K,Y]=tcl.reshape(raw)
    high:bf16[B,K,Y]=binary_mul(upper,top)
    mid:bf16[B,K,F]=batch_middle(high,weights,F)
    incoming:bf16[B,K,I,V]=tcl.reshape(mid)
    low:bf16[B,K,Y]=dnstore(incoming,ids,wd,gd,1)
    cast:f32[B,K,Y]=typecast(low,tcl.f32)
    total:f32[B,Y]=reduce_sum(cast,[K],output_type=tcl.f32)
    row:bf16[B,X]=tcl.reshape(typecast(total,tcl.bf16))
    return fixed_post_mlp(skip,row,hm,wc)
