from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.kernels.common.topk import (compute_rank,subi_sat,topk_by_score_naive_f32,topk_by_score_naive,
    flip_for_ascending_sort_f32,filter_by_rank,pack_score_with_index,extract_topk_index,extract_topk_score)

from furiosa.kernels.common.contract import einsum_dpe_sigmoid

from backv import (sigmoid,binary_mul,binary_add,binary_div,reduce_sum,upstore,dnstore,batch_middle,einsum_dpe_typed,
    typecast,fixed_post_mlp,pick_f,at,_difference,_id_difference)

@tcl.tensor_operation
def integer_rank(x):
    return tcl.operation.to_int(x)

@tcl.tensor_operation
def earlier_i(order):
    return tcl.operation.where(order>0,1,0)

@tcl.tensor_operation
def earlier_f(order):
    return tcl.operation.where(order>0,1.,0.)

@tcl.tensor_operation
def choose(diff,equal,axis):
    tie=tcl.operation.where(diff==0,equal,0)
    outranks=tcl.operation.where(diff<0,1,tie)
    return tcl.operation.reduce(outranks,axes=[axis],op=tcl.Addi)

@tcl.tensor_operation
def choosef(diff,equal,axis):
    tie=tcl.operation.where(diff==0.,equal,0.)
    outranks=tcl.operation.where(diff<0.,1.,tie)
    return tcl.operation.reduce(outranks,axes=[axis],op=tcl.Addf)

@tcl.tensor_operation
def pick_i(diff,indices,axis):
    v=tcl.operation.where(diff==0,indices,128)
    return tcl.operation.reduce(v,axes=[axis],op=tcl.Mini)

@tcl.tensor_operation
def pick_prob(diff,probs,axis):
    v=tcl.operation.where(diff==0,probs,0.)
    return tcl.operation.reduce(v,axes=[axis],op=tcl.Maxf)

@tcl.tensor_operation
def inverse(indices):
    return tcl.operation.bit_xori(indices,127)

@tcl.tensor_operation
def packed_rank(keys,inv):
    body=tcl.operation.bit_andi(keys,0xffffff80)
    return tcl.operation.bit_ori(body,inv)

@tcl.tensor_operation
def flip(x):
    return tcl.operation.where(x>=0,tcl.operation.bit_xori(x,0),tcl.operation.bit_xori(x,0x7fffffff))

@tcl.tensor_operation
def with_bias(x,w,bias,axes):
    a=tcl.operation.contract(x,w,to=axes)
    probs=tcl.operation.sigmoid(a)
    return tcl.operation.addf(probs,bias)

@tcl.tensor_operation
def recover_ranked(ranked,bias,mask,depth):
    diff=tcl.operation.subf(ranked,bias)
    selected=tcl.operation.where(mask==0,diff,0.)
    return tcl.operation.reduce(selected,axes=[depth],op=tcl.Maxf)

@tcl.tensor_operation
def rescale(chosen,total):
    rel=tcl.operation.divf(chosen,total)
    return tcl.operation.mulf(rel,8.)

@tcl.kernel
def rgfast(x:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],K:tcl.Axis,
           style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->(f32[B,K],i32[B,K]):
    hint=tcl.compiler_hints(layout={tcl.Cluster:tcl.Broadcast,tcl.Chip:tcl.Broadcast}) if bcast else None
    probs:f32[B,Z]=einsum_dpe_sigmoid(x,gate,[B,Z],compiler_hints=hint)
    ranked:f32[B,Z]=binary_add(probs,bias,compiler_hints=hint)
    if style==1:
        values,short=topk_by_score_naive_f32(probs,ranked,K,bcast)
        ids:i32[B,K]=typecast(short,tcl.i32)
        chosen:f32[B,K]=typecast(values,tcl.f32)
    else:
        A=tcl.Axis(Z.size)
        idx:i32[Z]=tcl.arange(Z)
        others:i32[A]=tcl.arange(A)
        slots:i32[K]=tcl.arange(K)
        if style==2:
            peers:f32[B,A]=tcl.reshape(ranked)
            delta:f32[B,Z,A]=_difference(ranked,peers,compiler_hints=hint)
            order:i32[Z,A]=_id_difference(idx,others,compiler_hints=hint)
            equal:f32[Z,A]=earlier_f(order,compiler_hints=hint)
            value:f32[B,Z]=choosef(delta,equal,A,compiler_hints=hint)
            counts:i32[B,Z]=integer_rank(value,compiler_hints=hint)
        else:
            bits:i32[B,Z]=tcl.transmute(ranked)
            key:i32[B,Z]=flip(bits,compiler_hints=hint)
            if style==3:
                cmp:i32[B,A]=tcl.reshape(key)
                diff:i32[B,Z,A]=subi_sat(key,cmp,compiler_hints=hint)
                order:i32[Z,A]=_id_difference(idx,others,compiler_hints=hint)
                equal:i32[Z,A]=earlier_i(order,compiler_hints=hint)
                counts:i32[B,Z]=choose(diff,equal,A,compiler_hints=hint)
            else:
                inv:i32[Z]=inverse(idx,compiler_hints=hint)
                packed:i32[B,Z]=packed_rank(key,inv,compiler_hints=hint)
                cmp:i32[B,A]=tcl.reshape(packed)
                diff:i32[B,Z,A]=subi_sat(cmp,packed,compiler_hints=hint)
                counts:i32[B,Z]=compute_rank(diff,[A],compiler_hints=hint)
        if style==5:
            ix:i16[Z]=tcl.arange(Z)
            pairs:f32[B,Z]=pack_score_with_index(probs,ix,compiler_hints=hint)
            exact:f32[B,K]=filter_by_rank(pairs,counts,K,[Z],K,compiler_hints=hint)
            short:i16[B,K]=extract_topk_index(exact,compiler_hints=hint)
            ids:i32[B,K]=typecast(short,tcl.i32)
            values:bf16[B,K]=extract_topk_score(exact,compiler_hints=hint)
            chosen:f32[B,K]=typecast(values,tcl.f32)
        else:
            masked:i32[B,Z,K]=subi_sat(counts,slots,compiler_hints=hint)
            ids:i32[B,K]=pick_i(masked,idx,Z,compiler_hints=hint)
            chosen:f32[B,K]=pick_prob(masked,probs,Z,compiler_hints=hint)
    total:f32[B]=reduce_sum(chosen,[K],output_type=tcl.f32)
    norm:f32[B,K]=binary_div(chosen,total,output_type=tcl.f32)
    gains:f32[B,K]=binary_mul(norm,8.)
    return gains,ids

@tcl.kernel
def backrgfast(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=rgfast(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=upstore(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def rgunit(x:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],K:tcl.Axis,
           style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->(f32[B,K],i32[B,K]):
    hint=tcl.compiler_hints(layout={tcl.Cluster:tcl.Broadcast,tcl.Chip:tcl.Broadcast}) if bcast else None
    probs:f32[B,Z]=einsum_dpe_sigmoid(x,gate,[B,Z],compiler_hints=hint)
    ranked:f32[B,Z]=binary_add(probs,bias,compiler_hints=hint)
    if style==1:
        values,short=topk_by_score_naive_f32(probs,ranked,K,bcast)
        ids:i32[B,K]=typecast(short,tcl.i32)
        chosen:f32[B,K]=typecast(values,tcl.f32)
    else:
        A=tcl.Axis(Z.size)
        idx:i32[Z]=tcl.arange(Z)
        others:i32[A]=tcl.arange(A)
        slots:i32[K]=tcl.arange(K)
        if style==2:
            peers:f32[B,A]=tcl.reshape(ranked)
            delta:f32[B,Z,A]=_difference(ranked,peers,compiler_hints=hint)
            order:i32[Z,A]=_id_difference(idx,others,compiler_hints=hint)
            equal:f32[Z,A]=earlier_f(order,compiler_hints=hint)
            value:f32[B,Z]=choosef(delta,equal,A,compiler_hints=hint)
            counts:i32[B,Z]=integer_rank(value,compiler_hints=hint)
        else:
            bits:i32[B,Z]=tcl.transmute(ranked)
            key:i32[B,Z]=flip(bits,compiler_hints=hint)
            if style==3:
                cmp:i32[B,A]=tcl.reshape(key)
                diff:i32[B,Z,A]=subi_sat(key,cmp,compiler_hints=hint)
                order:i32[Z,A]=_id_difference(idx,others,compiler_hints=hint)
                equal:i32[Z,A]=earlier_i(order,compiler_hints=hint)
                counts:i32[B,Z]=choose(diff,equal,A,compiler_hints=hint)
            else:
                inv:i32[Z]=inverse(idx,compiler_hints=hint)
                packed:i32[B,Z]=packed_rank(key,inv,compiler_hints=hint)
                cmp:i32[B,A]=tcl.reshape(packed)
                diff:i32[B,Z,A]=subi_sat(cmp,packed,compiler_hints=hint)
                counts:i32[B,Z]=compute_rank(diff,[A],compiler_hints=hint)
        if style==5:
            ix:i16[Z]=tcl.arange(Z)
            pairs:f32[B,Z]=pack_score_with_index(probs,ix,compiler_hints=hint)
            exact:f32[B,K]=filter_by_rank(pairs,counts,K,[Z],K,compiler_hints=hint)
            short:i16[B,K]=extract_topk_index(exact,compiler_hints=hint)
            ids:i32[B,K]=typecast(short,tcl.i32)
            values:bf16[B,K]=extract_topk_score(exact,compiler_hints=hint)
            chosen:f32[B,K]=typecast(values,tcl.f32)
        else:
            masked:i32[B,Z,K]=subi_sat(counts,slots,compiler_hints=hint)
            ids:i32[B,K]=pick_i(masked,idx,Z,compiler_hints=hint)
            chosen:f32[B,K]=pick_prob(masked,probs,Z,compiler_hints=hint)
    total:f32[B]=reduce_sum(chosen,[K],output_type=tcl.f32)
    gains:f32[B,K]=rescale(chosen,total)
    return gains,ids

@tcl.kernel
def backrgunit(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=rgunit(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=upstore(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def rgbias(x:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],K:tcl.Axis,
           style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->(f32[B,K],i32[B,K]):
    hint=tcl.compiler_hints(layout={tcl.Cluster:tcl.Broadcast,tcl.Chip:tcl.Broadcast}) if bcast else None
    ranked:f32[B,Z]=with_bias(x,gate,bias,[B,Z],compiler_hints=hint)
    if style==1:
        values,short=topk_by_score_naive_f32(probs,ranked,K,bcast)
        ids:i32[B,K]=typecast(short,tcl.i32)
        chosen:f32[B,K]=typecast(values,tcl.f32)
    else:
        A=tcl.Axis(Z.size)
        idx:i32[Z]=tcl.arange(Z)
        others:i32[A]=tcl.arange(A)
        slots:i32[K]=tcl.arange(K)
        if style==2:
            peers:f32[B,A]=tcl.reshape(ranked)
            delta:f32[B,Z,A]=_difference(ranked,peers,compiler_hints=hint)
            order:i32[Z,A]=_id_difference(idx,others,compiler_hints=hint)
            equal:f32[Z,A]=earlier_f(order,compiler_hints=hint)
            value:f32[B,Z]=choosef(delta,equal,A,compiler_hints=hint)
            counts:i32[B,Z]=integer_rank(value,compiler_hints=hint)
        else:
            bits:i32[B,Z]=tcl.transmute(ranked)
            key:i32[B,Z]=flip(bits,compiler_hints=hint)
            if style==3:
                cmp:i32[B,A]=tcl.reshape(key)
                diff:i32[B,Z,A]=subi_sat(key,cmp,compiler_hints=hint)
                order:i32[Z,A]=_id_difference(idx,others,compiler_hints=hint)
                equal:i32[Z,A]=earlier_i(order,compiler_hints=hint)
                counts:i32[B,Z]=choose(diff,equal,A,compiler_hints=hint)
            else:
                inv:i32[Z]=inverse(idx,compiler_hints=hint)
                packed:i32[B,Z]=packed_rank(key,inv,compiler_hints=hint)
                cmp:i32[B,A]=tcl.reshape(packed)
                diff:i32[B,Z,A]=subi_sat(cmp,packed,compiler_hints=hint)
                counts:i32[B,Z]=compute_rank(diff,[A],compiler_hints=hint)
        if style==5:
            ix:i16[Z]=tcl.arange(Z)
            pairs:f32[B,Z]=pack_score_with_index(probs,ix,compiler_hints=hint)
            exact:f32[B,K]=filter_by_rank(pairs,counts,K,[Z],K,compiler_hints=hint)
            short:i16[B,K]=extract_topk_index(exact,compiler_hints=hint)
            ids:i32[B,K]=typecast(short,tcl.i32)
            values:bf16[B,K]=extract_topk_score(exact,compiler_hints=hint)
            chosen:f32[B,K]=typecast(values,tcl.f32)
        else:
            masked:i32[B,Z,K]=subi_sat(counts,slots,compiler_hints=hint)
            ids:i32[B,K]=pick_i(masked,idx,Z,compiler_hints=hint)
            chosen:f32[B,K]=recover_ranked(ranked,bias,masked,Z,compiler_hints=hint)
    total:f32[B]=reduce_sum(chosen,[K],output_type=tcl.f32)
    norm:f32[B,K]=binary_div(chosen,total,output_type=tcl.f32)
    gains:f32[B,K]=binary_mul(norm,8.)
    return gains,ids

@tcl.kernel
def backrgbias(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=rgbias(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=upstore(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def rgtiny(x:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],K:tcl.Axis,
           style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->(f32[B,K],i32[B,K]):
    hint=tcl.compiler_hints(layout={tcl.Cluster:tcl.Broadcast,tcl.Chip:tcl.Broadcast}) if bcast else None
    ranked:f32[B,Z]=with_bias(x,gate,bias,[B,Z],compiler_hints=hint)
    if style==1:
        values,short=topk_by_score_naive_f32(probs,ranked,K,bcast)
        ids:i32[B,K]=typecast(short,tcl.i32)
        chosen:f32[B,K]=typecast(values,tcl.f32)
    else:
        A=tcl.Axis(Z.size)
        idx:i32[Z]=tcl.arange(Z)
        others:i32[A]=tcl.arange(A)
        slots:i32[K]=tcl.arange(K)
        if style==2:
            peers:f32[B,A]=tcl.reshape(ranked)
            delta:f32[B,Z,A]=_difference(ranked,peers,compiler_hints=hint)
            order:i32[Z,A]=_id_difference(idx,others,compiler_hints=hint)
            equal:f32[Z,A]=earlier_f(order,compiler_hints=hint)
            value:f32[B,Z]=choosef(delta,equal,A,compiler_hints=hint)
            counts:i32[B,Z]=integer_rank(value,compiler_hints=hint)
        else:
            bits:i32[B,Z]=tcl.transmute(ranked)
            key:i32[B,Z]=flip(bits,compiler_hints=hint)
            if style==3:
                cmp:i32[B,A]=tcl.reshape(key)
                diff:i32[B,Z,A]=subi_sat(key,cmp,compiler_hints=hint)
                order:i32[Z,A]=_id_difference(idx,others,compiler_hints=hint)
                equal:i32[Z,A]=earlier_i(order,compiler_hints=hint)
                counts:i32[B,Z]=choose(diff,equal,A,compiler_hints=hint)
            else:
                inv:i32[Z]=inverse(idx,compiler_hints=hint)
                packed:i32[B,Z]=packed_rank(key,inv,compiler_hints=hint)
                cmp:i32[B,A]=tcl.reshape(packed)
                diff:i32[B,Z,A]=subi_sat(cmp,packed,compiler_hints=hint)
                counts:i32[B,Z]=compute_rank(diff,[A],compiler_hints=hint)
        if style==5:
            ix:i16[Z]=tcl.arange(Z)
            pairs:f32[B,Z]=pack_score_with_index(probs,ix,compiler_hints=hint)
            exact:f32[B,K]=filter_by_rank(pairs,counts,K,[Z],K,compiler_hints=hint)
            short:i16[B,K]=extract_topk_index(exact,compiler_hints=hint)
            ids:i32[B,K]=typecast(short,tcl.i32)
            values:bf16[B,K]=extract_topk_score(exact,compiler_hints=hint)
            chosen:f32[B,K]=typecast(values,tcl.f32)
        else:
            masked:i32[B,Z,K]=subi_sat(counts,slots,compiler_hints=hint)
            ids:i32[B,K]=pick_i(masked,idx,Z,compiler_hints=hint)
            chosen:f32[B,K]=recover_ranked(ranked,bias,masked,Z,compiler_hints=hint)
    total:f32[B]=reduce_sum(chosen,[K],output_type=tcl.f32)
    gains:f32[B,K]=rescale(chosen,total)
    return gains,ids

@tcl.kernel
def backrgtiny(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=rgtiny(act,gate,bias,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=upstore(data,ids,w,gu,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=dnstore(mid,ids,w2,gd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

