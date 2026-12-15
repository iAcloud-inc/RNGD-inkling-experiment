from __future__ import annotations

import furiosa.tcl as tcl

from route import compact,original

from fastm import einsum_dpe_typed,batch_middle,typecast,binary_mul,table_lookup

from furiosa.kernels.common.tensor import broadcast_to

@tcl.kernel
def gated(x:bf16[T,D],scores:f32[T,K],ids:i16[T,K],a:f8_e4[C,Q,U,D],b:f8_e4[C,Q,U,L],
          gain:f32[E],gain2:f32[E])->bf16[T,K,U]:
    layout=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    lhs:f8_e4[T,D]=typecast(x,tcl.f8_e4)
    a1:f32[T,C,Q,U]=einsum_dpe_typed(lhs,a,[T,C,Q,U],tcl.f32,compiler_hints=layout)
    aa:f32[T,K,U]=tcl.reshape(a1)
    sa:f32[T,K]=table_lookup(ids,gain)
    upper:bf16[T,K,U]=binary_mul(aa,sa)
    mid:bf16[T,K,L]=batch_middle(upper,scores,L)
    hidden:f8_e4[C,Q,L]=tcl.reshape(typecast(mid,tcl.f8_e4))
    b1:f32[C,Q,U]=einsum_dpe_typed(hidden,b,[C,Q,U],tcl.f32,compiler_hints=layout)
    bb:f32[T,K,U]=tcl.reshape(b1)
    sb:f32[T,K]=table_lookup(ids,gain2)
    out:bf16[T,K,U]=binary_mul(bb,sb)
    return out

@tcl.kernel
def folda(x:bf16[T,D],gate:bf16[E,D],bias:f32[E],w:f8_e4[E,Y,D],gain:f32[E],gain2:f32[E],
          K:tcl.Axis,U:tcl.Axis,L:tcl.Axis,pre:tcl.constexpr[bool])->bf16[T,K,U]:
    C=tcl.Axis(2)
    Q=tcl.Axis(K.size.div_exact(2))
    Chip=tcl.Axis(1)
    scores,routes=compact(x,gate,bias,K)
    indices:i32[Chip,C,Q]=tcl.reshape(typecast(routes,tcl.i32))
    if pre:
        with tcl.prefetch():
            selected:f8_e4[Chip,C,Q,Y,D]=tcl.gather(w,indices,E)
            both:f8_e4[C,Q,Y,D]=tcl.reshape(selected)
    else:
        selected0:f8_e4[Chip,C,Q,Y,D]=tcl.gather(w,indices,E)
        both:f8_e4[C,Q,Y,D]=tcl.reshape(selected0)
    a:f8_e4[C,Q,U,D]=tcl.slice(both,Y,0,output_axis=U)
    second:f8_e4[C,Q,L,D]=tcl.slice(both,Y,U.size,output_axis=L)
    b:f8_e4[C,Q,U,L]=tcl.reshape(second)
    return gated(x,scores,routes,a,b,gain,gain2)

@tcl.kernel
def splita(x:bf16[T,D],gate:bf16[E,D],bias:f32[E],w:f8_e4[E,U,D],gain:f32[E],w2:f8_e4[E,U,L],gain2:f32[E],
          K:tcl.Axis,pre:tcl.constexpr[bool])->bf16[T,K,U]:
    C=tcl.Axis(2)
    Q=tcl.Axis(K.size.div_exact(2))
    Chip=tcl.Axis(1)
    scores,routes=compact(x,gate,bias,K)
    indices:i32[Chip,C,Q]=tcl.reshape(typecast(routes,tcl.i32))
    if pre:
        with tcl.prefetch():
            wa:f8_e4[Chip,C,Q,U,D]=tcl.gather(w,indices,E)
            wb:f8_e4[Chip,C,Q,U,L]=tcl.gather(w2,indices,E)
            a:f8_e4[C,Q,U,D]=tcl.reshape(wa)
            b:f8_e4[C,Q,U,L]=tcl.reshape(wb)
    else:
        wa0:f8_e4[Chip,C,Q,U,D]=tcl.gather(w,indices,E)
        wb0:f8_e4[Chip,C,Q,U,L]=tcl.gather(w2,indices,E)
        a:f8_e4[C,Q,U,D]=tcl.reshape(wa0)
        b:f8_e4[C,Q,U,L]=tcl.reshape(wb0)
    return gated(x,scores,routes,a,b,gain,gain2)

@tcl.kernel
def streama(x:bf16[T,D],gate:bf16[E,D],bias:f32[E],w:f8_e4[E,U,D],gain:f32[E],w2:f8_e4[E,U,L],gain2:f32[E],
          K:tcl.Axis,Parts:tcl.Axis,pre:tcl.constexpr[bool])->bf16[T,K,U]:
    C=tcl.Axis(2)
    J=tcl.Axis(K.size.div_exact(Parts.size))
    Q=tcl.Axis(J.size.div_exact(2))
    Chip=tcl.Axis(1)
    scores,routes=compact(x,gate,bias,K)
    gates:f32[Parts,T,J]=tcl.reshape(scores)
    grouped:i16[Parts,T,J]=tcl.reshape(routes)
    order:i32[Parts,Chip,C,Q]=tcl.reshape(typecast(routes,tcl.i32))
    panels:tcl.MutTensor[tcl.bf16,[Parts,T,J,U]]=tcl.scratchpad()
    for part in tcl.range(0,Parts.size):
        if pre:
            with tcl.prefetch():
                ids=tcl.index_read(order,part,axis=Parts)
                wa:f8_e4[Chip,C,Q,U,D]=tcl.gather(w,ids,E)
                wb:f8_e4[Chip,C,Q,U,L]=tcl.gather(w2,ids,E)
                a:f8_e4[C,Q,U,D]=tcl.reshape(wa)
                b:f8_e4[C,Q,U,L]=tcl.reshape(wb)
        else:
            slots=tcl.index_read(order,part,axis=Parts)
            wa0:f8_e4[Chip,C,Q,U,D]=tcl.gather(w,slots,E)
            wb0:f8_e4[Chip,C,Q,U,L]=tcl.gather(w2,slots,E)
            a:f8_e4[C,Q,U,D]=tcl.reshape(wa0)
            b:f8_e4[C,Q,U,L]=tcl.reshape(wb0)
        route=tcl.index_read(grouped,part,axis=Parts)
        score=tcl.index_read(gates,part,axis=Parts)
        y=gated(x,score,route,a,b,gain,gain2)
        tcl.index_write(panels,part,y,axis=Parts)
    out:bf16[T,K,U]=tcl.reshape(panels)
    return out

