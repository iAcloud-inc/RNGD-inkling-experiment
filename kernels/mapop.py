from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.tcl import core,i32
from fastm import typecast
from speedgate import gateit
from route import original

@core.imperative
def compact(ids:i32[Slot])->(i32[N],Tensor[i32,[]],i32[Slot],i32[Cell]):
    experts:i32[N]=core.scratchpad()
    count:Tensor[i32,[]]=core.scratchpad()
    forward:i32[Slot]=core.scratchpad()
    lookup:i32[Cell]=core.scratchpad()
    groups:i32[E]=core.scratchpad()
    lanes:i32[E]=core.scratchpad()
    zero:i32=0
    capacity:i32=N
    routes:i32=Slot
    pair:i32=P
    extent:i32=E
    cells:i32=Cell
    used:i32=0
    for k in range(zero,extent):
        lanes[k]=pair
        groups[k]=zero
    for k in range(zero,cells):
        lookup[k]=zero
    for k in range(zero,capacity):
        experts[k]=zero
    for t in range(zero,routes):
        e:i32=ids[t]
        g:i32=groups[e]
        idx:i32=lanes[e]
        if idx==pair:
            g=used
            used=used+1
            groups[e]=g
            idx=zero
            experts[g]=e
        flat:i32=g*pair
        dest:i32=flat+idx
        lanes[e]=idx+1
        forward[t]=dest
        lookup[dest]=t
    count[()]=used
    return experts,count,forward,lookup

@tcl.kernel
def assign(ids:i32[T,K],E:tcl.Axis,N:tcl.Axis,P:tcl.Axis)->(i32[N],tcl.Tensor[tcl.i32,[]],i32[T,K],i32[N,P]):
    Slot=tcl.Axis(T.size*K.size)
    Cell=tcl.Axis(N.size*P.size)
    ir:i32[Slot]=tcl.reshape(ids)
    order,n,forward,cells=core.call(compact,ir,Slot=Slot,Cell=Cell,N=N,P=P.size,E=E.size)
    mapped:i32[T,K]=tcl.reshape(forward)
    entries:i32[N,P]=tcl.reshape(cells)
    return order,n,mapped,entries

@tcl.kernel
def ranked(x:bf16[T,D],rg:bf16[E,D],bias:f32[E],K:tcl.Axis,N:tcl.Axis,P:tcl.Axis)->(f32[T,K],i32[N],tcl.Tensor[tcl.i32,[]],i32[T,K],i32[N,P]):
    scores,ids=gateit(x,rg,bias,K,3,False)
    order,n,mapped,entries=assign(ids,E,N,P)
    return scores,order,n,mapped,entries

@tcl.kernel
def exact(x:bf16[T,D],rg:bf16[A,E,U],bias:f32[E],K:tcl.Axis,N:tcl.Axis,P:tcl.Axis)->(f32[T,K],i32[N],tcl.Tensor[tcl.i32,[]],i32[T,K],i32[N,P]):
    scores,route=original(x,rg,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    order,n,mapped,entries=assign(ids,E,N,P)
    return scores,order,n,mapped,entries

