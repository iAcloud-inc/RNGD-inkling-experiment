from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.tcl import core,i32

from fastm import reduce_sum,typecast,table_lookup,binary_mul,batch_middle,ordered_expert_sum,einsum_dpe_typed

from route import original

from batch_experts import _paired_plan_core

@core.imperative
def grid_count(count: Tensor[i32, []]) -> Tensor[i32, []]:
    limit: Tensor[i32, []] = core.scratchpad()
    n: i32 = count[()]
    width: i32 = J
    tail: i32 = width - 1
    wide: i32 = n + tail
    limit[()] = wide // width
    return limit

@tcl.tensor_operation
def token_id(j):
    return tcl.operation.shr_logical(j,3)

@tcl.kernel
def mm(act:bf16[J,P,X],ids:i32[J],weights:f8_e4[E,R,G,V],scale:f32[E],mode:tcl.constexpr[int])->bf16[J,P,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Chip=tcl.Axis(1)
    index:i32[Chip,C,Q]=tcl.reshape(ids)
    packed:f8_e4[Chip,C,Q,R,G,V]=tcl.gather(weights,index,E)
    bank:f8_e4[C,Q,R,X]=tcl.reshape(packed)
    a:bf16[C,Q,P,X]=tcl.reshape(act)
    x:f8_e4[C,Q,P,X]=typecast(a,tcl.f8_e4)
    if mode==0:
        h=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    else:
        h=tcl.compiler_hints(layout={tcl.Cluster:C})
    dots:f32[C,Q,P,R]=einsum_dpe_typed(bank,x,[C,Q,P,R],tcl.f32,compiler_hints=h)
    raw:f32[J,P,R]=tcl.reshape(dots)
    idx:i16[J]=typecast(ids,tcl.i16)
    scalars:f32[J]=table_lookup(idx,scale)
    result:bf16[J,P,R]=binary_mul(raw,scalars)
    return result

from correctop import small,merge

@tcl.kernel
def bfmatrix(act:bf16[J,P,X],ids:i32[J],weights:f8_e4[E,R,G,V],scale:f32[E],mode:tcl.constexpr[int])->bf16[J,P,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Chip=tcl.Axis(1)
    index:i32[Chip,C,Q]=tcl.reshape(ids)
    packed:f8_e4[Chip,C,Q,R,G,V]=tcl.gather(weights,index,E)
    bank:f8_e4[C,Q,R,X]=tcl.reshape(packed)
    a:bf16[C,Q,P,X]=tcl.reshape(act)
    x:f8_e4[C,Q,P,X]=typecast(a,tcl.f8_e4)
    if mode==0:
        h=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    else:
        h=tcl.compiler_hints(layout={tcl.Cluster:C})
    bf:bf16[C,Q,R,X]=typecast(bank,tcl.bf16)
    dots:f32[C,Q,P,R]=einsum_dpe_typed(bf,a,[C,Q,P,R],tcl.f32,compiler_hints=h)
    raw:f32[J,P,R]=tcl.reshape(dots)
    idx:i16[J]=typecast(ids,tcl.i16)
    scalars:f32[J]=table_lookup(idx,scale)
    result:bf16[J,P,R]=binary_mul(raw,scalars)
    return result

@tcl.kernel
def precisematrix(act:bf16[J,P,X],ids:i32[J],weights:f8_e4[E,R,G,V],scale:f32[E],mode:tcl.constexpr[int])->bf16[J,P,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Chip=tcl.Axis(1)
    index:i32[Chip,C,Q]=tcl.reshape(ids)
    packed:f8_e4[Chip,C,Q,R,G,V]=tcl.gather(weights,index,E)
    bank:f8_e4[C,Q,R,X]=tcl.reshape(packed)
    a:bf16[C,Q,P,X]=tcl.reshape(act)
    x:f8_e4[C,Q,P,X]=typecast(a,tcl.f8_e4)
    if mode==0:
        h=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    else:
        h=tcl.compiler_hints(layout={tcl.Cluster:C})
    Tiny=tcl.Axis(2)
    rem:f8_e4[C,Q,P,X]=small(a,x)
    pair:f8_e4[Tiny,C,Q,P,X]=tcl.concat([x,rem],output_axis_at=(Tiny,0))
    partial:f32[Tiny,C,Q,P,R]=einsum_dpe_typed(bank,pair,[Tiny,C,Q,P,R],tcl.f32,compiler_hints=h)
    hi:f32[C,Q,P,R]=tcl.slice(partial,Tiny,0)
    lo:f32[C,Q,P,R]=tcl.slice(partial,Tiny,1)
    dots:f32[C,Q,P,R]=merge(hi,lo)
    raw:f32[J,P,R]=tcl.reshape(dots)
    idx:i16[J]=typecast(ids,tcl.i16)
    scalars:f32[J]=table_lookup(idx,scale)
    result:bf16[J,P,R]=binary_mul(raw,scalars)
    return result

from block42 import zipprod,twinprod

@tcl.kernel
def hoistbase(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,mode:tcl.constexpr[int])->bf16[T,R]:
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    address:i16[Block,J,P]=typecast(slots,tcl.i16)
    factors:f32[Block,J,P]=table_lookup(address,gain)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,R]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.index_read(factors,n,axis=Block)
        upper:bf16[J,P,R]=precisematrix(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=precisematrix(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

@tcl.kernel
def earlybase(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,mode:tcl.constexpr[int])->bf16[T,R]:
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    scatter:i16[N,P]=typecast(cells,tcl.i16)
    factors:f32[N,P]=table_lookup(scatter,gain)
    scaled:f32[Block,J,P]=tcl.reshape(factors)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,R]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.index_read(scaled,n,axis=Block)
        upper:bf16[J,P,R]=precisematrix(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=precisematrix(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

@tcl.kernel
def localbase(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,mode:tcl.constexpr[int])->bf16[T,R]:
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,R]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.gather(gain,cols,Slot)
        upper:bf16[J,P,R]=precisematrix(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=precisematrix(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

@tcl.kernel
def hoistzip(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,mode:tcl.constexpr[int])->bf16[T,R]:
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    address:i16[Block,J,P]=typecast(slots,tcl.i16)
    factors:f32[Block,J,P]=table_lookup(address,gain)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,R]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.index_read(factors,n,axis=Block)
        upper:bf16[J,P,R]=zipprod(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=zipprod(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

@tcl.kernel
def earlyzip(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,mode:tcl.constexpr[int])->bf16[T,R]:
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    scatter:i16[N,P]=typecast(cells,tcl.i16)
    factors:f32[N,P]=table_lookup(scatter,gain)
    scaled:f32[Block,J,P]=tcl.reshape(factors)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,R]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.index_read(scaled,n,axis=Block)
        upper:bf16[J,P,R]=zipprod(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=zipprod(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

@tcl.kernel
def localzip(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,mode:tcl.constexpr[int])->bf16[T,R]:
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,R]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.gather(gain,cols,Slot)
        upper:bf16[J,P,R]=zipprod(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=zipprod(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

@tcl.kernel
def hoistfirst(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,mode:tcl.constexpr[int])->bf16[T,R]:
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    address:i16[Block,J,P]=typecast(slots,tcl.i16)
    factors:f32[Block,J,P]=table_lookup(address,gain)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,R]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.index_read(factors,n,axis=Block)
        upper:bf16[J,P,R]=zipprod(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=precisematrix(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

@tcl.kernel
def earlyfirst(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,mode:tcl.constexpr[int])->bf16[T,R]:
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    scatter:i16[N,P]=typecast(cells,tcl.i16)
    factors:f32[N,P]=table_lookup(scatter,gain)
    scaled:f32[Block,J,P]=tcl.reshape(factors)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,R]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.index_read(scaled,n,axis=Block)
        upper:bf16[J,P,R]=zipprod(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=precisematrix(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

@tcl.kernel
def localfirst(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,mode:tcl.constexpr[int])->bf16[T,R]:
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,R]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.gather(gain,cols,Slot)
        upper:bf16[J,P,R]=zipprod(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=precisematrix(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

@tcl.kernel
def hoistlast(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,mode:tcl.constexpr[int])->bf16[T,R]:
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    address:i16[Block,J,P]=typecast(slots,tcl.i16)
    factors:f32[Block,J,P]=table_lookup(address,gain)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,R]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.index_read(factors,n,axis=Block)
        upper:bf16[J,P,R]=precisematrix(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=zipprod(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

@tcl.kernel
def earlylast(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,mode:tcl.constexpr[int])->bf16[T,R]:
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    scatter:i16[N,P]=typecast(cells,tcl.i16)
    factors:f32[N,P]=table_lookup(scatter,gain)
    scaled:f32[Block,J,P]=tcl.reshape(factors)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,R]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.index_read(scaled,n,axis=Block)
        upper:bf16[J,P,R]=precisematrix(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=zipprod(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

@tcl.kernel
def locallast(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,mode:tcl.constexpr[int])->bf16[T,R]:
    Block=tcl.Axis(N.size.div_exact(J.size))
    Flat=tcl.Axis(N.size*P.size)
    tiled:i32[Block,J]=tcl.reshape(order)
    slots:i32[Block,J,P]=tcl.reshape(cells)
    gain:f32[Slot]=tcl.reshape(scores)
    limit=core.call(grid_count,count,J=J.size)
    result:tcl.MutTensor[bf16,[Block,J,P,R]]=tcl.scratchpad()
    for n in tcl.range(0,limit):
        selected=tcl.index_read(tiled,n,axis=Block)
        cols=tcl.index_read(slots,n,axis=Block)
        which:i32[J,P]=token_id(cols)
        rows:bf16[J,P,D]=tcl.gather(x,which,T)
        factor:f32[J,P]=tcl.gather(gain,cols,Slot)
        upper:bf16[J,P,R]=precisematrix(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=zipprod(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

