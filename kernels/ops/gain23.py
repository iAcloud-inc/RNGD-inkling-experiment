from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.kernels.common.topk import (compute_rank,subi_sat,topk_by_score_naive_f32,topk_by_score_naive,
    flip_for_ascending_sort_f32,filter_by_rank,pack_score_with_index,extract_topk_index,extract_topk_score)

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

@tcl.kernel
def select_gain(x:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],gu:f32[Z],gd:f32[Z],K:tcl.Axis,
           style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->(f32[B,K],i32[B,K],f32[B,K],f32[B,K]):
    hint=tcl.compiler_hints(layout={tcl.Cluster:tcl.Broadcast,tcl.Chip:tcl.Broadcast}) if bcast else None
    logits:f32[B,Z]=einsum_dpe_typed(x,gate,[B,Z],tcl.f32)
    probs:f32[B,Z]=sigmoid(logits,compiler_hints=hint)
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
    chosen_u:f32[B,K]=pick_prob(masked,gu,Z,compiler_hints=hint)
    chosen_d:f32[B,K]=pick_prob(masked,gd,Z,compiler_hints=hint)
    return gains,ids,chosen_u,chosen_d

from fastm import table_lookup

from speedgate import gateit

@tcl.tensor_operation
def scaled_contract(a,b,gain,axes):
    dot=tcl.operation.contract(a,b,to=axes)
    scaled=tcl.operation.mulf(dot,gain)
    return tcl.commit.typecast(scaled,tcl.bf16)

@tcl.kernel
def gainmaskup(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    result:bf16[T,J,R]=binary_mul(row,gain)
    return result

@tcl.kernel
def gainmaskdn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,J,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,C,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    result:bf16[T,J,R]=binary_mul(row,gain)
    return result

@tcl.kernel
def gainmask(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids,su,sd=select_gain(act,gate,bias,gu,gd,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=gainmaskup(data,ids,w,su,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=gainmaskdn(mid,ids,w2,sd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def gaintileup(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    scale:f32[T,C,Q]=tcl.reshape(gain)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    reduced:f32[T,C,Q,R]=tcl.reshape(dots)
    product:bf16[T,C,Q,R]=binary_mul(reduced,scale,compiler_hints=hint)
    result:bf16[T,J,R]=tcl.reshape(product)
    return result

@tcl.kernel
def gaintiledn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,J,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,C,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    scale:f32[T,C,Q]=tcl.reshape(gain)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    reduced:f32[T,C,Q,R]=tcl.reshape(dots)
    product:bf16[T,C,Q,R]=binary_mul(reduced,scale,compiler_hints=hint)
    result:bf16[T,J,R]=tcl.reshape(product)
    return result

@tcl.kernel
def gaintile(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids,su,sd=select_gain(act,gate,bias,gu,gd,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=gaintileup(data,ids,w,su,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=gaintiledn(mid,ids,w2,sd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def gainnativeup(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    scale:f32[T,C,Q]=tcl.reshape(gain)
    dots:bf16[T,C,Q,R,Outer]=scaled_contract(ww,inp,scale,[T,C,Q,R,Outer],compiler_hints=hint)
    result:bf16[T,J,R]=tcl.reshape(dots)
    return result

@tcl.kernel
def gainnativedn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,J,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,C,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    scale:f32[T,C,Q]=tcl.reshape(gain)
    dots:bf16[T,C,Q,R,Outer]=scaled_contract(ww,inp,scale,[T,C,Q,R,Outer],compiler_hints=hint)
    result:bf16[T,J,R]=tcl.reshape(dots)
    return result

@tcl.kernel
def gainnative(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids,su,sd=select_gain(act,gate,bias,gu,gd,K,style,bcast)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=gainnativeup(data,ids,w,su,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=gainnativedn(mid,ids,w2,sd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def gainloadsup(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    result:bf16[T,J,R]=binary_mul(row,gain)
    return result

@tcl.kernel
def gainloadsdn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,J,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,C,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    merged:f32[T,C,Q,R]=reduce_sum(dots,[Outer])
    row:f32[T,J,R]=tcl.reshape(merged)
    result:bf16[T,J,R]=binary_mul(row,gain)
    return result

@tcl.kernel
def gainloads(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    P=tcl.Axis(2)
    paired:f32[Z,P]=tcl.concat([gu,gd],output_axis_at=(P,1))
    gains_pair:f32[B,K,P]=tcl.gather(paired,ids,Z)
    su:f32[B,K]=tcl.slice(gains_pair,P,0)
    sd:f32[B,K]=tcl.slice(gains_pair,P,1)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=gainloadsup(data,ids,w,su,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=gainloadsdn(mid,ids,w2,sd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def gainfusedup(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    scale:f32[T,C,Q]=tcl.reshape(gain)
    dots:bf16[T,C,Q,R,Outer]=scaled_contract(ww,inp,scale,[T,C,Q,R,Outer],compiler_hints=hint)
    result:bf16[T,J,R]=tcl.reshape(dots)
    return result

@tcl.kernel
def gainfuseddn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,J,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,C,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    scale:f32[T,C,Q]=tcl.reshape(gain)
    dots:bf16[T,C,Q,R,Outer]=scaled_contract(ww,inp,scale,[T,C,Q,R,Outer],compiler_hints=hint)
    result:bf16[T,J,R]=tcl.reshape(dots)
    return result

@tcl.kernel
def gainfused(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    P=tcl.Axis(2)
    paired:f32[Z,P]=tcl.concat([gu,gd],output_axis_at=(P,1))
    gains_pair:f32[B,K,P]=tcl.gather(paired,ids,Z)
    su:f32[B,K]=tcl.slice(gains_pair,P,0)
    sd:f32[B,K]=tcl.slice(gains_pair,P,1)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=gainfusedup(data,ids,w,su,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=gainfuseddn(mid,ids,w2,sd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

@tcl.kernel
def gainpriorup(act:bf16[T,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,Outer,Inner]=typecast(aa,tcl.f8_e4)
    scale:f32[T,C,Q]=tcl.reshape(gain)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    reduced:f32[T,C,Q,R]=tcl.reshape(dots)
    product:bf16[T,C,Q,R]=binary_mul(reduced,scale,compiler_hints=hint)
    result:bf16[T,J,R]=tcl.reshape(product)
    return result

@tcl.kernel
def gainpriordn(act:bf16[T,J,G,B],
               ids:i32[T,J],w:f8_e4[E,R,G,B],gain:f32[T,J],
               tiles:tcl.constexpr[int])->bf16[T,J,R]:
    C=tcl.Axis(2)
    Q=tcl.Axis(J.size.div_exact(2))
    Outer=tcl.Axis(tiles)
    Inner=tcl.Axis((G.size*B.size).div_exact(tiles))
    Chip=tcl.Axis(1)
    index:i32[Chip,T,C,Q]=tcl.reshape(ids)
    sw:f8_e4[Chip,T,C,Q,R,G,B]=tcl.gather(w,index,E)
    sa:bf16[T,J,G,B]=act
    ww:f8_e4[T,C,Q,R,Outer,Inner]=tcl.reshape(sw)
    aa:bf16[T,C,Q,Outer,Inner]=tcl.reshape(sa)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Q]},
                     heuristic_hint={'broadcast_missing_partitioning_slots':True})
    inp:f8_e4[T,C,Q,Outer,Inner]=typecast(aa,tcl.f8_e4)
    scale:f32[T,C,Q]=tcl.reshape(gain)
    dots:f32[T,C,Q,R,Outer]=einsum_dpe_typed(ww,inp,[T,C,Q,R,Outer],tcl.f32,compiler_hints=hint)
    reduced:f32[T,C,Q,R]=tcl.reshape(dots)
    product:bf16[T,C,Q,R]=binary_mul(reduced,scale,compiler_hints=hint)
    result:bf16[T,J,R]=tcl.reshape(product)
    return result

@tcl.kernel
def gainprior(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],K:tcl.Axis,V:tcl.Axis,F:tcl.Axis,
          style:tcl.constexpr[int],bcast:tcl.constexpr[bool])->bf16[B,X]:
    gains,ids=gateit(act,gate,bias,K,style,bcast)
    P=tcl.Axis(2)
    paired:f32[Z,P]=tcl.concat([gu,gd],output_axis_at=(P,1))
    gains_pair:f32[B,K,P]=tcl.gather(paired,ids,Z)
    su:f32[B,K]=tcl.slice(gains_pair,P,0)
    sd:f32[B,K]=tcl.slice(gains_pair,P,1)
    data:bf16[B,M,V]=tcl.reshape(act)
    upper:bf16[B,K,Y]=gainpriorup(data,ids,w,su,1)
    m:bf16[B,K,F]=batch_middle(upper,gains,F)
    mid:bf16[B,K,I,V]=tcl.reshape(m)
    out:bf16[B,K,Y]=gainpriordn(mid,ids,w2,sd,1)
    values:f32[B,K,Y]=typecast(out,tcl.f32)
    subtotal:f32[B,Y]=reduce_sum(values,[K],output_type=tcl.f32)
    merged:bf16[B,Y]=typecast(subtotal,tcl.bf16)
    row:bf16[B,X]=tcl.reshape(merged)
    result=fixed_post_mlp(skip,row,hm,wc2)
    return result

