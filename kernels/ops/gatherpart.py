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

@tcl.kernel
def plan(x:bf16[T,D],rg:bf16[A,E,U],bias:f32[E],K:tcl.Axis,N:tcl.Axis,P:tcl.Axis)->(f32[T,K],i32[N],tcl.Tensor[tcl.i32,[]],i32[T,K],i32[N,P]):
    scores,route=original(x,rg,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    order,count,forward,cells=core.call(_paired_plan_core,ids,T=T,K=K,N=N,E=E.size,Pair=P)
    return scores,order,count,forward,cells

@tcl.kernel
def process(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:f8_e4[E,R,G,V],gu:f32[E],wd:f8_e4[E,R,I,V],gd:f32[E],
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
        lookup:i16[J,P]=typecast(cols,tcl.i16)
        factor:f32[J,P]=table_lookup(lookup,gain)
        upper:bf16[J,P,R]=mm(rows,selected,wu,gu,mode)
        middle:bf16[J,P,F]=batch_middle(upper,factor,F)
        lower:bf16[J,P,R]=mm(middle,selected,wd,gd,mode)
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

from furiosa.kernels.common.contract import einsum_dpe_table_operation

from furiosa.kernels.common.tensor import fp4_to_fp8_lookup_table

@tcl.kernel
def vendor_independent(act:bf16[T,J,G,B],
               ids:i32[J],w:u8[E,R,G,P],s:f8_e4[E,R,G],w_max:f32[E],rcp:f32[E],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,C,Q]=tcl.reshape(ids)
    weight:f4_e2[E,R,G,B]=tcl.transmute(w,element_type=tcl.f4_e2,output_axis=B)
    packed:f4_e2[Chip,C,Q,R,G,B]=tcl.gather(weight,index,E)
    scale:f8_e4[Chip,C,Q,R,G]=tcl.gather(s,index,E)
    lut=fp4_to_fp8_lookup_table()
    adaptive=tcl.compiler_hints(layout={tcl.Chip:Chip},population_mode=['from_output','from_input(0)'])
    sw:bf16[Chip,C,Q,R,G,B]=einsum_dpe_table_operation(packed,scale,lut,[Chip,C,Q,R,G,B],compiler_hints=adaptive)
    sa:bf16[T,J,G,B]=act
    ww:bf16[C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,aa,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    idx:i16[J]=typecast(ids,tcl.i16)
    wm:f32[J]=table_lookup(idx,w_max)
    reciprocal:f32[J]=table_lookup(idx,rcp)
    product:f32[J]=binary_mul(wm,1536.0)
    outer:f32[J]=binary_mul(product,reciprocal)
    result:bf16[T,J,R]=binary_mul(row,outer)
    return result

@tcl.tensor_operation
def transpose(x,axes):
    return tcl.commit.permute(tcl.fetch(x),axes)

@tcl.kernel
def packed(x:bf16[T,D],scores:f32[T,K],order:i32[N],count:tcl.Tensor[tcl.i32,[]],forward:i32[T,K],cells:i32[N,P],wu:u8[E,R,G,U8],su:f8_e4[E,R,G],um:f32[E],ur:f32[E],wd:u8[E,R,I,U8],sd:f8_e4[E,R,I],dm:f32[E],dr:f32[E],
            K:tcl.Axis,N:tcl.Axis,Slot:tcl.Axis,P:tcl.Axis,J:tcl.Axis,F:tcl.Axis,V:tcl.Axis)->bf16[T,R]:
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
        lookup:i16[J,P]=typecast(cols,tcl.i16)
        factor:f32[J,P]=table_lookup(lookup,gain)
        rows2:bf16[J,P,G,V]=tcl.reshape(rows)
        a:bf16[P,J,G,V]=transpose(rows2,[P,J,G,V])
        dots:bf16[P,J,R]=vendor_independent(a,selected,wu,su,um,ur,1)
        gain_t:f32[P,J]=transpose(factor,[P,J])
        middle:bf16[P,J,F]=batch_middle(dots,gain_t,F)
        m:bf16[P,J,I,V]=tcl.reshape(middle)
        dot2:bf16[P,J,R]=vendor_independent(m,selected,wd,sd,dm,dr,1)
        lower:bf16[J,P,R]=transpose(dot2,[J,P,R])
        tcl.index_write(result,n,lower,axis=Block)
    flat:bf16[Flat,R]=tcl.reshape(result)
    chosen:bf16[T,K,R]=tcl.gather(flat,forward,Flat)
    return ordered_expert_sum(chosen)

