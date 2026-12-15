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

from speedgate import typecast,binary_mul,gateit,batch_middle,reduce_sum,fixed_post_mlp
from fastm import table_lookup
from furiosa.kernels.common.tensor import broadcast_to
base=Path(__file__).resolve().parent
os.environ['FURIOSA_VISA_DFG_DIR']=str((base/'dfg23').resolve())
up=internal(rust_kernel(crate_root=base/'tcp23',device_function='upburst'+'::project'))
down=internal(rust_kernel(crate_root=base/'tcp23',device_function='downburst'+'::project'))
@tcl.kernel
def native(skip:f32[B,X],x:bf16[B,X],gate:bf16[E,X],bias:f32[E],
           wu0:u8[E,S,M,Half],wu1:u8[E,S,M,Half],wu2:u8[E,S,M,Half],su:f8_e4[E,Y,H],gu:f32[E],wd0:u8[E,S,A,Quarter],wd1:u8[E,S,A,Quarter],sd:f8_e4[E,Y,I],gd:f32[E],
           hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],K:tcl.Axis,F:tcl.Axis,
           style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    U=tcl.Axis(3)
    J=tcl.Axis(2)
    weights,ids=gateit(x,gate,bias,K,style,bcast)
    ix:i32[K]=tcl.reshape(ids)
    it:i16[B,K]=typecast(ids,tcl.i16)
    top:f32[B,K]=table_lookup(it,gu)
    bot:f32[B,K]=table_lookup(it,gd)
    mat0:f4_e2[E,S,M,X]=tcl.transmute(wu0,element_type=tcl.f4_e2,output_axis=X)
    mat1:f4_e2[E,S,M,X]=tcl.transmute(wu1,element_type=tcl.f4_e2,output_axis=X)
    mat2:f4_e2[E,S,M,X]=tcl.transmute(wu2,element_type=tcl.f4_e2,output_axis=X)
    scales:f8_e4[E,S,U,M,H]=tcl.reshape(su)
    xx:bf16[X]=tcl.reshape(x)
    act:f8_e4[X]=typecast(xx,tcl.f8_e4)
    distributed:f8_e4[K,S,X]=broadcast_to(act,[K,S,X])
    raw:f32[K,S,U,M]=tcl.visa.call(up,distributed,ix,mat0,mat1,mat2,scales,
        lowered_inputs=[tcl.visa.SramShape(1,K/4,[K%4,S],X) if activation else tcl.visa.DramShape(1,X),tcl.visa.SramShape(1,K/4,'1 @ 256',K%4) if aid else tcl.visa.DramShape(1,K),tcl.visa.DramShape(1,[E,S,M,X]),tcl.visa.DramShape(1,[E,S,M,X]),tcl.visa.DramShape(1,[E,S,M,X]),tcl.visa.DramShape(1,[E,S,U,M,H])],
        lowered_outputs=[tcl.visa.SramShape(1,K/4,[K%4,S],[U,M,'1 @ 2'])])
    upper:f32[B,K,Y]=tcl.reshape(raw)
    high:bf16[B,K,Y]=binary_mul(upper,top)
    mid:bf16[B,K,F]=batch_middle(high,weights,F)
    m:bf16[K,F]=tcl.reshape(mid)
    inp:f8_e4[K,F]=typecast(m,tcl.f8_e4)
    mat_d0:f4_e2[E,S,A,F]=tcl.transmute(wd0,element_type=tcl.f4_e2,output_axis=F)
    mat_d1:f4_e2[E,S,A,F]=tcl.transmute(wd1,element_type=tcl.f4_e2,output_axis=F)
    scales_d:f8_e4[E,S,J,A,I]=tcl.reshape(sd)
    distributed_d:f8_e4[K,S,F]=broadcast_to(inp,[K,S,F])
    raw_d:f32[K,S,J,A]=tcl.visa.call(down,distributed_d,ix,mat_d0,mat_d1,scales_d,
        lowered_inputs=[tcl.visa.SramShape(1,K/4,[K%4,S],F) if activation else tcl.visa.DramShape(1,[K,F]),tcl.visa.SramShape(1,K/4,'1 @ 256',K%4) if aid else tcl.visa.DramShape(1,K),tcl.visa.DramShape(1,[E,S,A,F]),tcl.visa.DramShape(1,[E,S,A,F]),tcl.visa.DramShape(1,[E,S,J,A,I])],
        lowered_outputs=[tcl.visa.SramShape(1,K/4,[K%4,S],[J,A,'1 @ 2'])])
    lower:f32[B,K,Y]=tcl.reshape(raw_d)
    low:bf16[B,K,Y]=binary_mul(lower,bot)
    cast:f32[B,K,Y]=typecast(low,tcl.f32)
    total:f32[B,Y]=reduce_sum(cast,[K],output_type=tcl.f32)
    row:bf16[B,X]=tcl.reshape(typecast(total,tcl.bf16))
    return fixed_post_mlp(skip,row,hm,wc)
