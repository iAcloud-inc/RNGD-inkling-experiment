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
if tag.startswith('foldrg'):from gate25 import rgunit as gateit
else:from speedgate import gateit
from fastm import table_lookup
from furiosa.kernels.common.tensor import broadcast_to
base=Path(__file__).resolve().parent
os.environ['FURIOSA_VISA_DFG_DIR']=str((base/'dfg23').resolve())
up=internal(rust_kernel(crate_root=base/'tcp23',device_function='foldup28'+'::project'))
down=internal(rust_kernel(crate_root=base/'tcp23',device_function='folddown32'+'::project'))
@tcl.tensor_operation
def reorder(x,axes):
    return tcl.commit.permute(tcl.fetch(x),axes)

@tcl.kernel
def native(skip:f32[B,X],x:bf16[B,X],gate:bf16[E,X],bias:f32[E],
           wu:f8_e4[E,S,Up,M,H],gu:f32[E],wd:f8_e4[E,S,Dn,A,I],gd:f32[E],
           hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],K:tcl.Axis,F:tcl.Axis,Y:tcl.Axis,
           style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    U=tcl.Axis(3)
    J=tcl.Axis(3)
    Half=tcl.Axis(1152)
    Quarter=tcl.Axis(576)
    weights,ids=gateit(x,gate,bias,K,style,bcast)
    ix:i32[K]=tcl.reshape(ids)
    it:i16[B,K]=typecast(ids,tcl.i16)
    top:f32[B,K]=table_lookup(it,gu)
    bot:f32[B,K]=table_lookup(it,gd)
    xx:bf16[X]=tcl.reshape(x)
    Col=tcl.Axis(8)
    Pair=tcl.Axis(2)
    Elem=tcl.Axis(8)
    Wide=tcl.Axis(X.size.div_exact(128))
    Thin=tcl.Axis(F.size.div_exact(128))
    xraw:f8_e4[X]=typecast(xx,tcl.f8_e4)
    xsh:f8_e4[Wide,Col,Pair,Elem]=tcl.reshape(xraw)
    xtr:f8_e4[Wide,Pair,Col,Elem]=reorder(xsh,[Wide,Pair,Col,Elem])
    act:f8_e4[X]=tcl.reshape(xtr)
    distributed:f8_e4[K,S,X]=broadcast_to(act,[K,S,X])
    raw:f32[K,S,U,M]=tcl.visa.call(up,distributed,ix,wu,
        lowered_inputs=[tcl.visa.SramShape(1,K/4,[K%4,S],X) if activation else tcl.visa.DramShape(1,X),tcl.visa.SramShape(1,K/4,'1 @ 256',K%4) if aid else tcl.visa.DramShape(1,K),tcl.visa.DramShape(1,[E,S,Up,M,H])],
        lowered_outputs=[tcl.visa.SramShape(1,K/4,[K%4,S],[U,M,'1 @ 2'])])
    upper:f32[B,K,Y]=tcl.reshape(raw)
    high:bf16[B,K,Y]=binary_mul(upper,top)
    mid:bf16[B,K,F]=batch_middle(high,weights,F)
    m:bf16[K,F]=tcl.reshape(mid)
    mraw:f8_e4[K,F]=typecast(m,tcl.f8_e4)
    msh:f8_e4[K,Thin,Col,Pair,Elem]=tcl.reshape(mraw)
    mtr:f8_e4[K,Thin,Pair,Col,Elem]=reorder(msh,[K,Thin,Pair,Col,Elem])
    inp:f8_e4[K,F]=tcl.reshape(mtr)
    distributed_d:f8_e4[K,S,F]=broadcast_to(inp,[K,S,F])
    raw_d:f32[K,S,J,A]=tcl.visa.call(down,distributed_d,ix,wd,
        lowered_inputs=[tcl.visa.SramShape(1,K/4,[K%4,S],F) if activation else tcl.visa.DramShape(1,[K,F]),tcl.visa.SramShape(1,K/4,'1 @ 256',K%4) if aid else tcl.visa.DramShape(1,K),tcl.visa.DramShape(1,[E,S,Dn,A,I])],
        lowered_outputs=[tcl.visa.SramShape(1,K/4,[K%4,S],[J,A,'1 @ 2'])])
    lower:f32[B,K,Y]=tcl.reshape(raw_d)
    low:bf16[B,K,Y]=binary_mul(lower,bot)
    cast:f32[B,K,Y]=typecast(low,tcl.f32)
    total:f32[B,Y]=reduce_sum(cast,[K],output_type=tcl.f32)
    row:bf16[B,X]=tcl.reshape(typecast(total,tcl.bf16))
    return fixed_post_mlp(skip,row,hm,wc)

from pitch29 import orderxflatplainfront,orderxpitchrecurfront
@tcl.kernel
def dotoldplain(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Strip,Up,Rows,M],gu:f32[Z],
          w2:f8_e4[Z,Strip,Dn,Rows,I],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[All,X],pg:bf16[All],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,Y:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=native(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,F,Y,3,True)
    result,act2=orderxflatplainfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,N)
    return result,act2




@tcl.kernel
def dotoldrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Strip,Up,Rows,M],gu:f32[Z],
          w2:f8_e4[Z,Strip,Dn,Rows,I],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:f8_e4[P,X],pg:bf16[P],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:f8_e4[X,H,G,D],og:bf16[X],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,Y:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=native(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,F,Y,2,False)
    result,act2=orderxpitchrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,pg,qg,rg,bank,out,og,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2
