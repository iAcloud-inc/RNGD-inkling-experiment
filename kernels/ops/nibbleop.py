from __future__ import annotations

import furiosa.tcl as tcl

from fastm import (table_lookup,fp4_to_fp8_lookup_table,typecast,batch_middle,
                   binary_mul,reduce_sum,einsum_dpe_typed)

from speedgate import gateit,fixed_post_mlp

@tcl.tensor_operation
def contract_lut(w,x,lut,axes,typ):
    raw=tcl.fetch.table_lookup(w,lut)
    dots=tcl.operation.contract(raw,x,to=axes)
    cast=tcl.commit.typecast(dots,typ)
    return tcl.commit.permute(cast,axes)

@tcl.tensor_operation
def contract_scale(w,x,lut,axes,scale):
    raw=tcl.fetch.table_lookup(w,lut)
    dots=tcl.operation.contract(raw,x,to=axes)
    product=tcl.operation.mulf(dots,scale)
    return tcl.commit.typecast(product,tcl.bf16)

@tcl.tensor_operation
def fold(parts,scale,axis):
    dots=tcl.operation.mulf(parts,scale)
    return tcl.operation.reduce(dots,axes=[axis],op=tcl.Addf)

@tcl.kernel
def project(x:bf16[T,Act,G,V],ids:i32[T,K],w:u8[Z,Y,G,P],scale:f8_e4[Z,Y,G],base:f32[Z],
           shared:tcl.constexpr[bool],plan:tcl.constexpr[int],place:tcl.constexpr[int])->bf16[T,K,Y]:
    Chip=tcl.Axis(1)
    C=tcl.Axis(2)
    Q=tcl.Axis(K.size.div_exact(2))
    idx:i32[Chip,T,C,Q]=tcl.reshape(ids)
    raw:f4_e2[Z,Y,G,V]=tcl.transmute(w,element_type=tcl.f4_e2,output_axis=V)
    selected:f4_e2[Chip,T,C,Q,Y,G,V]=tcl.gather(raw,idx,Z)
    lut=fp4_to_fp8_lookup_table()
    if place==1:
        hint=tcl.compiler_hints(layout={tcl.Chip:Chip,tcl.Cluster:C,tcl.Partitioning:[Q]},population_mode=['from_output','from_input(0)'],heuristic_hint={'broadcast_missing_partitioning_slots':True})
    elif place==2:
        hint=tcl.compiler_hints(layout={tcl.Chip:Chip,tcl.Cluster:C},population_mode=['from_output','from_input(0)'])
    else:
        hint=tcl.compiler_hints(layout={tcl.Chip:Chip},population_mode=['from_output','from_input(0)'])
    if shared:
        xx:bf16[T,G,V]=tcl.reshape(x)
        a:f8_e4[T,G,V]=typecast(xx,tcl.f8_e4)
    else:
        xx:bf16[T,C,Q,G,V]=tcl.reshape(x)
        a:f8_e4[T,C,Q,G,V]=typecast(xx,tcl.f8_e4)
    if plan==4:
        allrows:f32[Chip,T,C,Q,Y]=contract_lut(selected,a,lut,[Chip,T,C,Q,Y],tcl.f32,compiler_hints=hint)
    else:
        coef:f8_e4[Chip,T,C,Q,Y,G]=tcl.gather(scale,idx,Z)
        if plan==1:
            prod:f32[Chip,T,C,Q,Y,G]=contract_lut(selected,a,lut,[Chip,T,C,Q,Y,G],tcl.f32,compiler_hints=hint)
            allrows:f32[Chip,T,C,Q,Y]=fold(prod,coef,G)
        elif plan==2:
            prod:bf16[Chip,T,C,Q,Y,G]=contract_lut(selected,a,lut,[Chip,T,C,Q,Y,G],tcl.bf16,compiler_hints=hint)
            allrows:f32[Chip,T,C,Q,Y]=fold(prod,coef,G)
        elif plan==3:
            val:bf16[Chip,T,C,Q,Y,G]=contract_scale(selected,a,lut,[Chip,T,C,Q,Y,G],coef,compiler_hints=hint)
            allrows:f32[Chip,T,C,Q,Y]=reduce_sum(val,[G],output_type=tcl.f32)
        else:
            active:f8_e4[Chip,T,C,Q,Y,G,V]=contract_lut(selected,coef,lut,[Chip,T,C,Q,Y,G,V],tcl.f8_e4,compiler_hints=hint)
            allrows:f32[Chip,T,C,Q,Y]=einsum_dpe_typed(active,a,[Chip,T,C,Q,Y],tcl.f32)
    valrow:f32[T,K,Y]=tcl.reshape(allrows)
    short:i16[T,K]=typecast(ids,tcl.i16)
    gains:f32[T,K]=table_lookup(short,base)
    out:bf16[T,K,Y]=binary_mul(valrow,gains)
    return out

@tcl.kernel
def nibble(skip:f32[B,X],x:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],
        wu:u8[Z,Y,M,P],su:f8_e4[Z,Y,M],gu:f32[Z],wd:u8[Z,Y,I,P],sd:f8_e4[Z,Y,I],gd:f32[Z],
        hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
        plan:tcl.constexpr[int],place:tcl.constexpr[int])->bf16[B,X]:
    weights,ids=gateit(x,gate,bias,K,2,True)
    One=tcl.Axis(1)
    input1:bf16[B,One,M,V]=tcl.reshape(x)
    high=project(input1,ids,wu,su,gu,True,plan,place)
    mid:bf16[B,K,F]=batch_middle(high,weights,F)
    input2:bf16[B,K,I,V]=tcl.reshape(mid)
    low=project(input2,ids,wd,sd,gd,False,plan,place)
    wide:f32[B,K,Y]=typecast(low,tcl.f32)
    final:f32[B,Y]=reduce_sum(wide,[K],output_type=tcl.f32)
    val:bf16[B,Y]=typecast(final,tcl.bf16)
    out:bf16[B,X]=tcl.reshape(val)
    return fixed_post_mlp(skip,out,hm,wc)

from furiosa.kernels.common.contract import einsum_dpe_table_operation

from furiosa.tcl import experimental

@tcl.kernel
def flatproj(x:bf16[T,Act,G,V],ids:i32[T,K],w:u8[Z,Y,G,P],scale:f8_e4[Z,Y,G],base:f32[Z],
           shared:tcl.constexpr[bool],plan:tcl.constexpr[int],place:tcl.constexpr[int])->bf16[T,K,Y]:
    Chip=tcl.Axis(1)
    C=tcl.Axis(2)
    Q=tcl.Axis(K.size.div_exact(2))
    D=tcl.Axis(G.size*V.size)
    idx:i32[Chip,T,C,Q]=tcl.reshape(ids)
    raw:f4_e2[Z,Y,G,V]=tcl.transmute(w,element_type=tcl.f4_e2,output_axis=V)
    selected:f4_e2[Chip,T,C,Q,Y,G,V]=tcl.gather(raw,idx,Z)
    lut=fp4_to_fp8_lookup_table()
    if place==1:
        hint=tcl.compiler_hints(layout={tcl.Chip:Chip,tcl.Cluster:C,tcl.Partitioning:[Q]},population_mode=['from_output','from_input(0)'],heuristic_hint={'broadcast_missing_partitioning_slots':True})
    elif place==2:
        hint=tcl.compiler_hints(layout={tcl.Chip:Chip,tcl.Cluster:C},population_mode=['from_output','from_input(1)'])
    else:
        hint=tcl.compiler_hints(layout={tcl.Chip:Chip},population_mode=['from_output','from_input(0)'])
    wh=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    if shared:
        xx:bf16[T,D]=tcl.reshape(x)
        a:f8_e4[T,D]=typecast(xx,tcl.f8_e4)
    else:
        xx:bf16[T,C,Q,D]=tcl.reshape(x)
        a:f8_e4[T,C,Q,D]=typecast(xx,tcl.f8_e4)
    if plan==1:
        mat:f4_e2[Chip,T,C,Q,Y,D]=tcl.reshape(selected)
        z:f32[Chip,T,C,Q,Y]=einsum_dpe_table_operation(mat,a,lut,[Chip,T,C,Q,Y],compiler_hints=hint)
        allrows:f32[T,C,Q,Y]=tcl.reshape(z)
    elif plan==2:
        mat:f4_e2[T,C,Q,Y,D]=tcl.reshape(selected)
        decode:f8_e4[T,C,Q,Y,D]=table_lookup(mat,lut)
        allrows:f32[T,C,Q,Y]=einsum_dpe_typed(decode,a,[T,C,Q,Y],tcl.f32,compiler_hints=wh)
    elif plan==3:
        coef:f8_e4[Chip,T,C,Q,Y,G]=tcl.gather(scale,idx,Z)
        if shared:
            xx1:f8_e4[T,G,V]=tcl.reshape(a)
        else:
            xx1:f8_e4[T,C,Q,G,V]=tcl.reshape(a)
        products:f32[Chip,T,C,Q,Y,G]=einsum_dpe_table_operation(selected,xx1,lut,[Chip,T,C,Q,Y,G],compiler_hints=hint)
        dots:f32[Chip,T,C,Q,Y]=fold(products,coef,G)
        allrows:f32[T,C,Q,Y]=tcl.reshape(dots)
    else:
        coef:f8_e4[Chip,T,C,Q,Y,G]=tcl.gather(scale,idx,Z)
        active:f8_e4[Chip,T,C,Q,Y,G,V]=einsum_dpe_table_operation(selected,coef,lut,[Chip,T,C,Q,Y,G,V],compiler_hints=hint)
        mat:f8_e4[T,C,Q,Y,D]=tcl.reshape(active)
        if plan==4:
            stream:f8_e4[T,C,Q,Y,D]=experimental.fuse(mat,strict=True)
        else:
            stream=mat
        allrows:f32[T,C,Q,Y]=einsum_dpe_typed(stream,a,[T,C,Q,Y],tcl.f32,compiler_hints=wh)
    valrow:f32[T,K,Y]=tcl.reshape(allrows)
    short:i16[T,K]=typecast(ids,tcl.i16)
    gains:f32[T,K]=table_lookup(short,base)
    out:bf16[T,K,Y]=binary_mul(valrow,gains)
    return out

