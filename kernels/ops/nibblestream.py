from __future__ import annotations

import furiosa.tcl as tcl

from nibbleop import (table_lookup,fp4_to_fp8_lookup_table,typecast,batch_middle,experimental,
                   binary_mul,reduce_sum,einsum_dpe_typed,einsum_dpe_table_operation)

@tcl.kernel
def upfront(x:bf16[T,Act,G,V],ids:i32[T,K],w:f8_e4[Z,Y,G,V],base:f32[Z])->bf16[T,K,Y]:
    C=tcl.Axis(2)
    Q=tcl.Axis(K.size.div_exact(2))
    D=tcl.Axis(G.size*V.size)
    Chip=tcl.Axis(1)
    ii:i32[Chip,T,C,Q]=tcl.reshape(ids)
    picked:f8_e4[Chip,T,C,Q,Y,G,V]=tcl.gather(w,ii,Z)
    mat:f8_e4[T,C,Q,Y,D]=tcl.reshape(picked)
    aa:bf16[T,D]=tcl.reshape(x)
    a:f8_e4[T,D]=typecast(aa,tcl.f8_e4)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    dots:f32[T,C,Q,Y]=einsum_dpe_typed(mat,a,[T,C,Q,Y],tcl.f32,compiler_hints=hint)
    val:f32[T,K,Y]=tcl.reshape(dots)
    short:i16[T,K]=typecast(ids,tcl.i16)
    gains:f32[T,K]=table_lookup(short,base)
    out:bf16[T,K,Y]=binary_mul(val,gains)
    return out

@tcl.kernel
def staged(x:bf16[T,Act,G,V],ids:i32[T,K],w:u8[Z,Y,G,P],scale:f8_e4[Z,Y,G],base:f32[Z],
                Round:tcl.Axis,Q:tcl.Axis,scheme:tcl.constexpr[int],place:tcl.constexpr[int])->bf16[T,K,Y]:
    C=tcl.Axis(2)
    D=tcl.Axis(G.size*V.size)
    Chip=tcl.Axis(1)
    rows:i32[Round,Chip,T,C,Q]=tcl.reshape(ids)
    raw:f4_e2[Z,Y,G,V]=tcl.transmute(w,element_type=tcl.f4_e2,output_axis=V)
    lut=fp4_to_fp8_lookup_table()
    xx:bf16[T,D]=tcl.reshape(x)
    a:f8_e4[T,D]=typecast(xx,tcl.f8_e4)
    output:tcl.MutTensor[tcl.f32,[Round,T,C,Q,Y]]=tcl.scratchpad()
    loc=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    if place==1:
        adaptive=tcl.compiler_hints(layout={tcl.Chip:Chip,tcl.Cluster:C,tcl.Partitioning:[Q]},population_mode=['from_output','from_input(0)'],heuristic_hint={'broadcast_missing_partitioning_slots':True})
    else:
        adaptive=tcl.compiler_hints(layout={tcl.Chip:Chip},population_mode=['from_output','from_input(0)'])
    for i in tcl.range(0,Round.size):
        with tcl.prefetch():
            index=tcl.index_read(rows,i,axis=Round)
            selected:f4_e2[Chip,T,C,Q,Y,G,V]=tcl.gather(raw,index,Z)
            coef:f8_e4[Chip,T,C,Q,Y,G]=tcl.gather(scale,index,Z)
            if scheme==2:
                decoded:f8_e4[Chip,T,C,Q,Y,G,V]=einsum_dpe_table_operation(selected,coef,lut,[Chip,T,C,Q,Y,G,V],compiler_hints=adaptive)
        if scheme!=2:
            decoded:f8_e4[Chip,T,C,Q,Y,G,V]=einsum_dpe_table_operation(selected,coef,lut,[Chip,T,C,Q,Y,G,V],compiler_hints=adaptive)
        plain:f8_e4[T,C,Q,Y,D]=tcl.reshape(decoded)
        if scheme==1:
            mat:f8_e4[T,C,Q,Y,D]=experimental.fuse(plain,strict=True)
        else:
            mat=plain
        dots:f32[T,C,Q,Y]=einsum_dpe_typed(mat,a,[T,C,Q,Y],tcl.f32,compiler_hints=loc)
        tcl.index_write(output,i,dots,axis=Round)
    val:f32[T,K,Y]=tcl.reshape(output)
    short:i16[T,K]=typecast(ids,tcl.i16)
    gains:f32[T,K]=table_lookup(short,base)
    out:bf16[T,K,Y]=binary_mul(val,gains)
    return out

