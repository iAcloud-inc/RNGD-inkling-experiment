from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.kernels.common.tensor import table_lookup,typecast
from batch_grid_wide import _transpose
from inkling_tile import repack_independent
from inkling_experts import join_expert_blocks
from device_head import compile_tcl

@tcl.kernel
def job_inputs(x:f8_e4[I,G,B],sc:f8_e4[I,G],m:f32[I],reverse:i32[N,P],C:tcl.Axis,J:tcl.Axis)->(f8_e4[C,P,J,G,B],f8_e4[C,P,J,G],f32[C,P,J]):
    rr:i32[C,J,P]=tcl.reshape(reverse)
    pos:i32[C,P,J]=_transpose(rr,[C,P,J])
    act:f8_e4[C,P,J,G,B]=tcl.gather(x,pos,I)
    scales:f8_e4[C,P,J,G]=tcl.gather(sc,pos,I)
    ix:i16[C,P,J]=typecast(pos,tcl.i16)
    maxima:f32[C,P,J]=table_lookup(ix,m)
    return act,scales,maxima

@tcl.kernel
def restore_job_slots(products:bf16[C,P,J,R],forward:i32[T,K],Total:tcl.Axis)->bf16[T,K,R]:
    ordered:bf16[C,J,P,R]=_transpose(products,[C,J,P,R])
    flat:bf16[Total,R]=tcl.reshape(ordered)
    result:bf16[T,K,R]=tcl.gather(flat,forward,Total)
    return result

def emit_rows(owner,cap,label,operands,axes):
    x,sc,m,order,_,forward,reverse,w,s,wmax,rcp=operands
    n,p,t=axes['N'],axes['Pair'],axes['T']
    chunks=n//8
    def run(kernel,dims,args):
        key=kernel,tuple(sorted(dims.items()))
        if key not in owner.compiled:
            owner.compiled[key]=compile_tcl(kernel,dims,*args,device=owner.device)
        return cap.emit(owner.compiled[key],args,label=kernel.__name__)
    a,ss,mm=run(job_inputs,dict(I=t*8,G=72,B=16,N=n,P=p,C=chunks,J=8),(x,sc,m,reverse))
    ids=order.reshape(chunks,8)
    raw=w.reshape(128,36,72,16,32)
    es=s.reshape(128,36,72,64)
    dims=dict(T=p,J=8,G=72,B=16,E=128,H=36,A=32,L=64,R=2304)
    rows=[]
    width=p*8*2304
    for i in range(chunks):
        y,=run(repack_independent,dims,(a[i],ss[i],mm[i],ids[i],raw,es,wmax,rcp))
        rows.append(y.reshape(1,width))
    while len(rows)>1:
        next_rows=[]
        for k in range(0,len(rows)-1,2):
            lo,hi=rows[k:k+2]
            a,b=lo.shape[0],hi.shape[0]
            merged,=run(join_expert_blocks,dict(L=a,R=b,D=width,Total=a+b),(lo,hi))
            next_rows.append(merged)
        if len(rows)%2:next_rows.append(rows[-1])
        rows=next_rows
    return run(restore_job_slots,dict(C=chunks,P=p,J=8,R=2304,T=t,K=8,Total=n*p),(rows[0].reshape(chunks,p,8,2304),forward))
