from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.tcl import core
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.logit_softcap import logit_softcap
from furiosa.kernels.common.math import binary_mul,binary_add,reduce_max
from furiosa.kernels.common.tensor import typecast
from furiosa.kernels.common.naive.argmax import _reduce_max_f,_subf,_select_index_where_max,_reduce_min_i
from lm_head_projection import head_shard

_GAMMA=2.**-23*2304/(1.-2.**-23*2304)


@tcl.tensor_operation
def _quant(x):
    bounded=tcl.operation.maxf(tcl.operation.minf(x,448.),-448.)
    return tcl.commit.typecast(bounded,tcl.f8_e4)


@tcl.tensor_operation
def _norm(x,axis):
    sq=tcl.operation.mulf(x,x)
    total=tcl.operation.reduce(sq,axes=[axis],op=tcl.Addf)
    return tcl.operation.sqrt(total)


@tcl.tensor_operation
def _sub(x,y):
    return tcl.operation.subf(x,y)


@tcl.tensor_operation
def _keep(d):

    return tcl.operation.where(d>=-1.e-4,1,0)


@tcl.tensor_operation
def _pack(ids,flag,axis,packed):
    return tcl.operation.filter_compaction(ids,condition=flag>0,axes=[axis],max_size=packed)


@tcl.tensor_operation
def _count(flag,axis):
    return tcl.operation.reduce(flag,axes=[axis],op=tcl.Addi)


@tcl.tensor_operation
def _valid(logits,indices,real):
    return tcl.operation.where(indices<real,logits,-3.4028234663852886e38)


@tcl.tensor_operation
def _ids(tiles,rows,stride):
    first=tcl.operation.muli(tiles,stride)
    return tcl.operation.addi_sat(first,rows)


@tcl.tensor_operation
def _least(a,b):
    return tcl.operation.mini(a,b)


@tcl.tensor_operation
def _pick_tie(d,low,old):
    return tcl.operation.where(d==0.,low,old)


@tcl.tensor_operation
def _pick_higher(d,new,otherwise):
    return tcl.operation.where(d>0.,new,otherwise)


@tcl.tensor_operation
def _max2(a,b):
    return tcl.operation.maxf(a,b)


@tcl.kernel
def screen_seed(
    hidden:bf16[T,D],weight:f8_e4[C,V,D],scale:bf16[C,V],
    residual_norm:bf16[Tile],weight_norm:bf16[Tile],
    Rows:tcl.Axis, Order:tcl.Axis, real:tcl.constexpr[int],
)->(f32[Order],i32[T]):
    tcl.static_assert(T.size==1)
    tcl.static_assert(Order.size==Tile.size)
    Total=tcl.Axis(C.size*V.size)
    layout=tcl.context(layout={tcl.Cluster:C})
    qx:f8_e4[T,D]=_quant(hidden)
    xfloat:f32[T,D]=typecast(qx,tcl.f32)
    delta:f32[T,D]=_sub(hidden,xfloat)
    xn:f32[T]=_norm(hidden,D)
    xe:f32[T]=_norm(delta,D)

    tcl.static_assert(D.size==2304)
    en:f32[T]=binary_mul(xn,1.+2.*_GAMMA+1.e-4)
    xn_term:f32[T]=binary_mul(xn,2.*_GAMMA+1.e-4)
    ex_term:f32[T]=binary_mul(xe,1.+_GAMMA+1.e-4)
    wn:f32[T]=binary_add(xn_term,ex_term)
    eb:f32[T,Tile]=binary_mul(en,residual_norm,target_axes=[T,Tile])
    wb:f32[T,Tile]=binary_mul(wn,weight_norm,target_axes=[T,Tile])
    err:f32[T,Tile]=binary_add(eb,wb)
    bound:f32[T,Tile]=binary_add(err,0.002)
    approx_raw:f32[T,C,V]=einsum_dpe_typed(qx,weight,[T,C,V],tcl.f32,compiler_hints=layout)
    approx:f32[T,C,V]=binary_mul(approx_raw,scale)
    logits:f32[Total]=tcl.reshape(approx)
    index:i32[Total]=tcl.arange(Total)
    mask:f32[Total]=_valid(logits,index,real)
    tile:f32[T,Tile,Rows]=tcl.reshape(mask)
    top:f32[T,Tile]=reduce_max(tile,[Rows],output_type=tcl.f32)
    hi:bf16[T,Tile]=binary_add(top,bound,output_type=tcl.bf16)
    hi32:f32[T,Tile]=typecast(hi,tcl.f32)
    u:f32[T,Tile]=logit_softcap(hi32,30.)
    upper:f32[Order]=tcl.reshape(u)
    best:f32[T]=_reduce_max_f(top,[Tile])
    diff:f32[T,Tile]=_subf(top,best)
    ids:i32[Tile]=tcl.arange(Tile)
    marked:i32[T,Tile]=_select_index_where_max(diff,ids,Tile.size)
    seed:i32[T]=_reduce_min_i(marked,[Tile])
    return upper,seed

@tcl.kernel
def _evaluate_tile(
    hidden:bf16[T,D],weight:bf16[Tile,Rows,D],selected:tcl.Tensor[tcl.i32,[]],Pair:tcl.Axis,real:tcl.constexpr[int],
)->(f32[T],i32[T]):
    One=tcl.Axis(1)
    Half=tcl.Axis(Rows.size.div_exact(Pair.size))
    ix1:i32[One]=tcl.reshape(selected)
    gathered:bf16[One,Rows,D]=tcl.gather(weight,ix1,Tile)
    block:bf16[Pair,Half,D]=tcl.reshape(gathered)
    raw_tile:bf16[T,Pair,Half]=head_shard(hidden,block)
    raw:bf16[T,Rows]=tcl.reshape(raw_tile)
    scores:f32[T,Rows]=logit_softcap(typecast(raw,tcl.f32),30.)
    rows:i32[Rows]=tcl.arange(Rows)
    ix:i32[Rows]=_ids(selected,rows,Rows.size)
    valid:f32[T,Rows]=_valid(scores,ix,real)
    best:f32[T]=_reduce_max_f(valid,[Rows])
    diff:f32[T,Rows]=_subf(valid,best)
    slot:i32[T,Rows]=_select_index_where_max(diff,ix,real)
    winner:i32[T]=_reduce_min_i(slot,[Rows])
    return best,winner

@tcl.tensor_operation
def _exclude_seed(flag,delta):
    return tcl.operation.where(delta==0,0,flag)


@tcl.tensor_operation
def _integer_sub(x,y):
    return tcl.operation.subi_sat(x,y)


@tcl.kernel
def refine_seed(
    hidden:bf16[T,D],weight:bf16[Tile,Rows,D],upper:f32[Tile],seed:i32[T],
    Pair:tcl.Axis,real:tcl.constexpr[int],
)->(i32[T],i32[T]):
    tcl.static_assert(T.size==1)
    initial:tcl.Tensor[tcl.i32,[]]=tcl.reshape(seed)
    seed_score,seed_id=_evaluate_tile(hidden,weight,initial,Pair,real)
    initial_score:tcl.Tensor[tcl.f32,[]]=tcl.reshape(seed_score)
    diff:f32[Tile]=_sub(upper,initial_score)
    candidates:i32[Tile]=_keep(diff)
    ids:i32[Tile]=tcl.arange(Tile)
    delta:i32[Tile]=_integer_sub(ids,initial)
    flag:i32[Tile]=_exclude_seed(candidates,delta)
    order:i32[Tile]=_pack(ids,flag,Tile,Tile)
    n:tcl.Tensor[tcl.i32,[]]=_count(flag,Tile)
    maximum:tcl.MutTensor[tcl.f32,[T]]=tcl.full(-3.4028234663852886e38)
    chosen:tcl.MutTensor[tcl.i32,[T]]=tcl.full(real)
    maximum.copy_(seed_score)
    chosen.copy_(seed_id)
    for i in tcl.range(0,n):
        selected:tcl.Tensor[tcl.i32,[]]=tcl.index_read(order,i,axis=Tile)
        best,winner=_evaluate_tile(hidden,weight,selected,Pair,real)
        change:f32[T]=_sub(best,maximum)
        low:i32[T]=_least(chosen,winner)
        tied:i32[T]=_pick_tie(change,low,chosen)
        picked:i32[T]=_pick_higher(change,winner,tied)
        merged:f32[T]=_max2(maximum,best)
        chosen.copy_(picked)
        maximum.copy_(merged)
    evaluated:tcl.Tensor[tcl.i32,[]]=core.eval_expr(n+1)
    count:i32[T]=tcl.reshape(evaluated)
    return chosen,count
