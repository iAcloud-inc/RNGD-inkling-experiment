from __future__ import annotations
import furiosa.tcl as tcl
from speedgate import gateit,integer_rank
from fastm import typecast,einsum_dpe_typed
from route import original
from device_attention import _ages

@tcl.tensor_operation
def earlier(i):
    value=tcl.operation.where(i>0,1.,0.)
    return tcl.commit.typecast(value,tcl.bf16)

@tcl.tensor_operation
def enabled(delta,k):
    b=tcl.operation.where(delta==0,1.,0.)
    occupied=tcl.operation.reduce(b,axes=[k],op=tcl.Addf)
    return tcl.commit.typecast(occupied,tcl.bf16)

@tcl.tensor_operation
def bincount(occupied,ax,add,shift):
    n=tcl.operation.reduce(occupied,axes=[ax],op=tcl.Addf)
    size=tcl.operation.to_int(n)
    rounded=tcl.operation.addi(size,add)
    return tcl.operation.shr_logical(tcl.operation.muli(rounded,shift),20)

@tcl.tensor_operation
def prefix(diff,jobs,axis):
    h=tcl.operation.where(diff>=0,jobs,0)
    return tcl.operation.reduce(h,axes=[axis],op=tcl.Addi)

@tcl.tensor_operation
def choose(diff,axis):
    signal=tcl.operation.where(diff>=0,1,0)
    cnt=tcl.operation.reduce(signal,axes=[axis],op=tcl.Addi)
    return tcl.operation.mini(cnt,127)

@tcl.tensor_operation
def base(offset,shift):
    return tcl.operation.muli(offset,shift)

@tcl.tensor_operation
def address(row,rank):
    return tcl.operation.addi(row,rank)

@tcl.tensor_operation
def position(diff,idx,axis):
    value=tcl.operation.where(diff==0,idx,0)
    return tcl.operation.reduce(value,axes=[axis],op=tcl.Addi)

@tcl.kernel
def sort(ids:i32[T,K],E:tcl.Axis,N:tcl.Axis,P:tcl.Axis,shift:tcl.constexpr[int])->(i32[N],tcl.Tensor[tcl.i32,[]],i32[T,K],i32[N,P]):
    Slot=tcl.Axis(T.size*K.size)
    Cell=tcl.Axis(N.size*P.size)
    Row=tcl.Axis(T.size)
    Prev=tcl.Axis(E.size)
    Pair=tcl.Axis(2)
    points:i32[T]=tcl.arange(T)
    past:i32[Row]=tcl.arange(Row)
    experts:i32[E]=tcl.arange(E)
    before:i32[Prev]=tcl.arange(Prev)
    chunks:i32[N]=tcl.arange(N)
    diff:i32[T,K,E]=_ages(ids,experts)
    active:bf16[T,E]=enabled(diff,K)
    mask:i32[T,Row]=_ages(points,past)
    history:bf16[T,Row]=earlier(mask)
    past_mask:bf16[Row,E]=tcl.reshape(active)
    ranks:f32[T,E]=einsum_dpe_typed(history,past_mask,[T,E],tcl.f32)
    bins:i32[E]=bincount(active,T,P.size-1,shift)
    jobcounts:i32[Prev]=tcl.reshape(bins)
    older:i32[E,Prev]=_ages(experts,before)
    ends:i32[E]=prefix(older,jobcounts,Prev)
    begin:i32[E]=_ages(ends,bins)
    delta:i32[N,E]=_ages(chunks,ends)
    order:i32[N]=choose(delta,E)
    count:tcl.Tensor[tcl.i32,[]]=tcl.slice(ends,E,E.size-1)
    start:i32[E]=base(begin,P.size)
    count_before:i32[T,E]=integer_rank(ranks)
    index:i32[T,E]=address(start,count_before)
    forward:i32[T,K]=position(diff,index,E)
    indices:i32[Slot]=tcl.reshape(forward)
    rows:i32[Slot]=tcl.arange(Slot)
    data:i32[Slot,Pair]=tcl.concat([rows,rows],output_axis_at=(Pair,1))
    blank:i32[Cell,Pair]=tcl.full(0)
    mapping:i32[Cell,Pair]=tcl.scatter(data,indices,Cell,init=blank)
    reverse:i32[Cell]=tcl.slice(mapping,Pair,0)
    entries:i32[N,P]=tcl.reshape(reverse)
    return order,count,forward,entries

@tcl.kernel
def ranked(x:bf16[T,D],rg:bf16[E,D],bias:f32[E],K:tcl.Axis,N:tcl.Axis,P:tcl.Axis,shift:tcl.constexpr[int])->(f32[T,K],i32[N],tcl.Tensor[tcl.i32,[]],i32[T,K],i32[N,P]):
    scores,ids=gateit(x,rg,bias,K,3,False)
    order,n,mapped,entries=sort(ids,E,N,P,shift)
    return scores,order,n,mapped,entries

@tcl.kernel
def exact(x:bf16[T,D],rg:bf16[A,E,U],bias:f32[E],K:tcl.Axis,N:tcl.Axis,P:tcl.Axis,shift:tcl.constexpr[int])->(f32[T,K],i32[N],tcl.Tensor[tcl.i32,[]],i32[T,K],i32[N,P]):
    scores,route=original(x,rg,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    order,n,mapped,entries=sort(ids,E,N,P,shift)
    return scores,order,n,mapped,entries
