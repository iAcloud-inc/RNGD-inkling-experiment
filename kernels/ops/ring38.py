from __future__ import annotations

import furiosa.tcl as tcl

from causal_sliding import (mix,_ages,_tap_slots,_history_index,_ring_slot,_l2_clip,rms_norm_no_scale_bf16_naive,
                           _relative_indices,_attention_scores,softmax_with_sink_exp_sink,softmax_with_sink_normalize,
                           einsum_dpe_typed,_relative_slot,_valid_future)

from device_attention import _convolve

from paged_attention import _quantize

from furiosa.kernels.common.math import binary_add

from furiosa.kernels.common.tensor import broadcast_to

@tcl.tensor_operation
def masked_old(diff,ages):
    return tcl.operation.where(diff>0,ages,-1)

@tcl.tensor_operation
def oldband(dist):
    age=tcl.operation.addi(dist,1024)
    return tcl.operation.where(dist<0,age,-1)

@tcl.tensor_operation
def occupied(first,prior):
    return tcl.operation.where(first>=1024,prior,-1)

@tcl.tensor_operation
def held(diff,current):
    return tcl.operation.where(diff<0,-1,current)

@tcl.kernel
def scatter_rows(raw_k:bf16[B,H,D],raw_v:bf16[B,H,D],pos:i32[B],kt:bf16[P,H,D],vt:bf16[P,H,D],
                 kh:tcl.MutTensor[tcl.bf16,[P,H,D]],vh:tcl.MutTensor[tcl.bf16,[P,H,D]]
                 )->(bf16[B,H,D],bf16[B,H,D]):
    rows:i32[B]=tcl.arange(B)
    lags:i32[P]=tcl.arange(P)
    rel:i32[B,P]=_ages(rows,lags)
    old:i32[B,P]=_tap_slots(pos,lags)
    idx:i32[B,P]=_history_index(rel,old,4)
    km=mix(raw_k,kh,kt,idx)
    vm=mix(raw_v,vh,vt,idx)
    keys:bf16[B,H,D]=_l2_clip(km,D)
    values:bf16[B,H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    final_pos:i32[P]=tcl.slice(pos,B,B.size-P.size,output_axis=P)
    last:i32[P]=_ring_slot(final_pos,3)
    last_k:bf16[P,H,D]=tcl.slice(raw_k,B,B.size-P.size,output_axis=P)
    last_v:bf16[P,H,D]=tcl.slice(raw_v,B,B.size-P.size,output_axis=P)
    sh:bf16[P,H,D]=tcl.scatter(last_k,last,P,init=kh)
    sv:bf16[P,H,D]=tcl.scatter(last_v,last,P,init=vh)
    kh.copy_(sh)
    vh.copy_(sv)
    return keys,values

from phaseg import _quant

from pv35 import probability35

@tcl.tensor_operation
def restore38(x):
    return tcl.commit.typecast(tcl.operation.mulf(x,0.00390625),tcl.bf16)

@tcl.kernel
def ringq(q:bf16[B,H,G,D],r:bf16[B,H,G,R],sink:bf16[B,H,G],raw_k:bf16[B,H,D],raw_v:bf16[B,H,D],pos:i32[B],
           kt:bf16[P,H,D],vt:bf16[P,H,D],kh:tcl.MutTensor[tcl.bf16,[P,H,D]],vh:tcl.MutTensor[tcl.bf16,[P,H,D]],
           bank:bf16[E,W,R],kc:tcl.MutTensor[tcl.bf16,[S,H,D]],vc:tcl.MutTensor[tcl.bf16,[S,H,D]],
           reverse:tcl.constexpr[bool],partition:tcl.constexpr[bool])->bf16[B,H,G,D]:
    Aug=tcl.Axis(S.size+B.size)
    Groups=tcl.Axis(Aug.size.div_exact(W.size))
    Row=tcl.Axis(B.size)
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    tcl.static_assert(S.size==1024)
    tcl.static_assert(E.size==1024)
    keys,vals=scatter_rows(raw_k,raw_v,pos,kt,vt,kh,vh)
    slots:i32[B]=_ring_slot(pos,1023)
    scr:i32[S]=tcl.arange(S)
    rows:i32[B]=tcl.arange(B)
    oldage:i32[B,S]=_ages(pos,scr)
    oldstep:i32[B,S]=_relative_indices(oldage,True,1023)
    index:i32[Row]=tcl.arange(Row)
    delta:i32[B,Row]=_ages(rows,index)
    newstep:i32[B,Row]=_relative_indices(delta,True,1023)
    after_k:bf16[S,H,D]=tcl.scatter(keys,slots,S,init=kc)
    after_v:bf16[S,H,D]=tcl.scatter(vals,slots,S,init=vc)
    if reverse:
        first:tcl.Tensor[tcl.i32,[]]=tcl.slice(pos,B,0)
        covered:i32[S]=_relative_slot(scr,first,1023)
        future:i32[S]=_valid_future(covered,B.size)
        ahead:i32[B,S]=_ages(rows,future)
        use:i32[B,S]=held(ahead,oldage)
        live:i32[Row]=tcl.reshape(pos)
        prior:i32[B,Row]=oldband(delta)
        broadcast:i32[B,Row]=broadcast_to(live,[B,Row])
        more:i32[B,Row]=occupied(broadcast,prior)
        lost_k:bf16[B,H,D]=tcl.gather(kc,slots,S)
        lost_v:bf16[B,H,D]=tcl.gather(vc,slots,S)
        data_k:bf16[Aug,H,D]=tcl.concat([after_k,lost_k],output_axis_at=(Aug,0))
        data_v:bf16[Aug,H,D]=tcl.concat([after_v,lost_v],output_axis_at=(Aug,0))
    else:
        diff:i32[B,S]=_ages(oldstep,rows)
        use:i32[B,S]=masked_old(diff,oldage)
        more:i32[B,Row]=delta
        data_k:bf16[Aug,H,D]=tcl.concat([kc,keys],output_axis_at=(Aug,0))
        data_v:bf16[Aug,H,D]=tcl.concat([vc,vals],output_axis_at=(Aug,0))
    ages:i32[B,Aug]=tcl.concat([use,more],output_axis_at=(Aug,1))
    dist:i32[B,Aug]=tcl.concat([oldstep,newstep],output_axis_at=(Aug,1))
    spans:i32[B,Groups,W]=tcl.reshape(dist)
    ids:i32[B,Groups]=tcl.slice(spans,W,0)
    chunk:bf16[B,Groups,W,R]=tcl.gather(bank,ids,E)
    profile:bf16[B,Aug,R]=tcl.reshape(chunk)
    bias:bf16[B,H,G,Aug]=einsum_dpe_typed(r,profile,[B,H,G,Aug],tcl.bf16)
    if partition:
        qs:f8_e4[B,Cluster,Head,G,D]=tcl.reshape(_quant(q))
        kx:f8_e4[Aug,Cluster,Head,D]=tcl.reshape(_quant(data_k))
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        dot:f32[B,Cluster,Head,G,Aug]=einsum_dpe_typed(qs,kx,[B,Cluster,Head,G,Aug],tcl.f32,compiler_hints=layout)
        qk:f32[B,H,G,Aug]=tcl.reshape(dot)
    else:
        qk:f32[B,H,G,Aug]=einsum_dpe_typed(q,data_k,[B,H,G,Aug],tcl.f32)
    masked:f32[B,H,G,Aug]=_attention_scores(qk,bias,ages)
    extra:f32[B,H,G]=softmax_with_sink_exp_sink(masked,sink,[Aug])
    probs:bf16[B,H,G,Aug]=softmax_with_sink_normalize(masked,sink,extra,[Aug])
    if partition:
        vx:bf16[Aug,Cluster,Head,D]=tcl.reshape(data_v)
        px:bf16[B,Cluster,Head,G,Aug]=tcl.reshape(probs)
        ranked:bf16[B,Cluster,Head,G,D]=einsum_dpe_typed(px,vx,[B,Cluster,Head,G,D],tcl.bf16,compiler_hints=layout)
        result:bf16[B,H,G,D]=tcl.reshape(ranked)
    else:
        result:bf16[B,H,G,D]=einsum_dpe_typed(probs,data_v,[B,H,G,D],tcl.bf16)
    kc.copy_(after_k)
    vc.copy_(after_v)
    return result

@tcl.kernel
def ringp(q:bf16[B,H,G,D],r:bf16[B,H,G,R],sink:bf16[B,H,G],raw_k:bf16[B,H,D],raw_v:bf16[B,H,D],pos:i32[B],
           kt:bf16[P,H,D],vt:bf16[P,H,D],kh:tcl.MutTensor[tcl.bf16,[P,H,D]],vh:tcl.MutTensor[tcl.bf16,[P,H,D]],
           bank:bf16[E,W,R],kc:tcl.MutTensor[tcl.bf16,[S,H,D]],vc:tcl.MutTensor[tcl.bf16,[S,H,D]],
           reverse:tcl.constexpr[bool],partition:tcl.constexpr[bool])->bf16[B,H,G,D]:
    Aug=tcl.Axis(S.size+B.size)
    Groups=tcl.Axis(Aug.size.div_exact(W.size))
    Row=tcl.Axis(B.size)
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    tcl.static_assert(S.size==1024)
    tcl.static_assert(E.size==1024)
    keys,vals=scatter_rows(raw_k,raw_v,pos,kt,vt,kh,vh)
    slots:i32[B]=_ring_slot(pos,1023)
    scr:i32[S]=tcl.arange(S)
    rows:i32[B]=tcl.arange(B)
    oldage:i32[B,S]=_ages(pos,scr)
    oldstep:i32[B,S]=_relative_indices(oldage,True,1023)
    index:i32[Row]=tcl.arange(Row)
    delta:i32[B,Row]=_ages(rows,index)
    newstep:i32[B,Row]=_relative_indices(delta,True,1023)
    after_k:bf16[S,H,D]=tcl.scatter(keys,slots,S,init=kc)
    after_v:bf16[S,H,D]=tcl.scatter(vals,slots,S,init=vc)
    if reverse:
        first:tcl.Tensor[tcl.i32,[]]=tcl.slice(pos,B,0)
        covered:i32[S]=_relative_slot(scr,first,1023)
        future:i32[S]=_valid_future(covered,B.size)
        ahead:i32[B,S]=_ages(rows,future)
        use:i32[B,S]=held(ahead,oldage)
        live:i32[Row]=tcl.reshape(pos)
        prior:i32[B,Row]=oldband(delta)
        broadcast:i32[B,Row]=broadcast_to(live,[B,Row])
        more:i32[B,Row]=occupied(broadcast,prior)
        lost_k:bf16[B,H,D]=tcl.gather(kc,slots,S)
        lost_v:bf16[B,H,D]=tcl.gather(vc,slots,S)
        data_k:bf16[Aug,H,D]=tcl.concat([after_k,lost_k],output_axis_at=(Aug,0))
        data_v:bf16[Aug,H,D]=tcl.concat([after_v,lost_v],output_axis_at=(Aug,0))
    else:
        diff:i32[B,S]=_ages(oldstep,rows)
        use:i32[B,S]=masked_old(diff,oldage)
        more:i32[B,Row]=delta
        data_k:bf16[Aug,H,D]=tcl.concat([kc,keys],output_axis_at=(Aug,0))
        data_v:bf16[Aug,H,D]=tcl.concat([vc,vals],output_axis_at=(Aug,0))
    ages:i32[B,Aug]=tcl.concat([use,more],output_axis_at=(Aug,1))
    dist:i32[B,Aug]=tcl.concat([oldstep,newstep],output_axis_at=(Aug,1))
    spans:i32[B,Groups,W]=tcl.reshape(dist)
    ids:i32[B,Groups]=tcl.slice(spans,W,0)
    chunk:bf16[B,Groups,W,R]=tcl.gather(bank,ids,E)
    profile:bf16[B,Aug,R]=tcl.reshape(chunk)
    bias:bf16[B,H,G,Aug]=einsum_dpe_typed(r,profile,[B,H,G,Aug],tcl.bf16)
    if partition:
        qs:bf16[B,Cluster,Head,G,D]=tcl.reshape(q)
        kx:bf16[Aug,Cluster,Head,D]=tcl.reshape(data_k)
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        dot:f32[B,Cluster,Head,G,Aug]=einsum_dpe_typed(qs,kx,[B,Cluster,Head,G,Aug],tcl.f32,compiler_hints=layout)
        qk:f32[B,H,G,Aug]=tcl.reshape(dot)
    else:
        qk:f32[B,H,G,Aug]=einsum_dpe_typed(q,data_k,[B,H,G,Aug],tcl.f32)
    masked:f32[B,H,G,Aug]=_attention_scores(qk,bias,ages)
    extra:f32[B,H,G]=softmax_with_sink_exp_sink(masked,sink,[Aug])
    probs:bf16[B,H,G,Aug]=softmax_with_sink_normalize(masked,sink,extra,[Aug])
    if partition:
        vx:f8_e4[Aug,Cluster,Head,D]=tcl.reshape(_quant(data_v))
        px:f8_e4[B,Cluster,Head,G,Aug]=tcl.reshape(probability35(probs))
        ranked:f32[B,Cluster,Head,G,D]=einsum_dpe_typed(px,vx,[B,Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
        result:bf16[B,H,G,D]=tcl.reshape(restore38(ranked))
    else:
        result:bf16[B,H,G,D]=einsum_dpe_typed(probs,data_v,[B,H,G,D],tcl.bf16)
    kc.copy_(after_k)
    vc.copy_(after_v)
    return result

@tcl.kernel
def ringboth(q:bf16[B,H,G,D],r:bf16[B,H,G,R],sink:bf16[B,H,G],raw_k:bf16[B,H,D],raw_v:bf16[B,H,D],pos:i32[B],
           kt:bf16[P,H,D],vt:bf16[P,H,D],kh:tcl.MutTensor[tcl.bf16,[P,H,D]],vh:tcl.MutTensor[tcl.bf16,[P,H,D]],
           bank:bf16[E,W,R],kc:tcl.MutTensor[tcl.bf16,[S,H,D]],vc:tcl.MutTensor[tcl.bf16,[S,H,D]],
           reverse:tcl.constexpr[bool],partition:tcl.constexpr[bool])->bf16[B,H,G,D]:
    Aug=tcl.Axis(S.size+B.size)
    Groups=tcl.Axis(Aug.size.div_exact(W.size))
    Row=tcl.Axis(B.size)
    Cluster=tcl.Axis(2)
    Head=tcl.Axis(H.size.div_exact(2))
    tcl.static_assert(S.size==1024)
    tcl.static_assert(E.size==1024)
    keys,vals=scatter_rows(raw_k,raw_v,pos,kt,vt,kh,vh)
    slots:i32[B]=_ring_slot(pos,1023)
    scr:i32[S]=tcl.arange(S)
    rows:i32[B]=tcl.arange(B)
    oldage:i32[B,S]=_ages(pos,scr)
    oldstep:i32[B,S]=_relative_indices(oldage,True,1023)
    index:i32[Row]=tcl.arange(Row)
    delta:i32[B,Row]=_ages(rows,index)
    newstep:i32[B,Row]=_relative_indices(delta,True,1023)
    after_k:bf16[S,H,D]=tcl.scatter(keys,slots,S,init=kc)
    after_v:bf16[S,H,D]=tcl.scatter(vals,slots,S,init=vc)
    if reverse:
        first:tcl.Tensor[tcl.i32,[]]=tcl.slice(pos,B,0)
        covered:i32[S]=_relative_slot(scr,first,1023)
        future:i32[S]=_valid_future(covered,B.size)
        ahead:i32[B,S]=_ages(rows,future)
        use:i32[B,S]=held(ahead,oldage)
        live:i32[Row]=tcl.reshape(pos)
        prior:i32[B,Row]=oldband(delta)
        broadcast:i32[B,Row]=broadcast_to(live,[B,Row])
        more:i32[B,Row]=occupied(broadcast,prior)
        lost_k:bf16[B,H,D]=tcl.gather(kc,slots,S)
        lost_v:bf16[B,H,D]=tcl.gather(vc,slots,S)
        data_k:bf16[Aug,H,D]=tcl.concat([after_k,lost_k],output_axis_at=(Aug,0))
        data_v:bf16[Aug,H,D]=tcl.concat([after_v,lost_v],output_axis_at=(Aug,0))
    else:
        diff:i32[B,S]=_ages(oldstep,rows)
        use:i32[B,S]=masked_old(diff,oldage)
        more:i32[B,Row]=delta
        data_k:bf16[Aug,H,D]=tcl.concat([kc,keys],output_axis_at=(Aug,0))
        data_v:bf16[Aug,H,D]=tcl.concat([vc,vals],output_axis_at=(Aug,0))
    ages:i32[B,Aug]=tcl.concat([use,more],output_axis_at=(Aug,1))
    dist:i32[B,Aug]=tcl.concat([oldstep,newstep],output_axis_at=(Aug,1))
    spans:i32[B,Groups,W]=tcl.reshape(dist)
    ids:i32[B,Groups]=tcl.slice(spans,W,0)
    chunk:bf16[B,Groups,W,R]=tcl.gather(bank,ids,E)
    profile:bf16[B,Aug,R]=tcl.reshape(chunk)
    bias:bf16[B,H,G,Aug]=einsum_dpe_typed(r,profile,[B,H,G,Aug],tcl.bf16)
    if partition:
        qs:f8_e4[B,Cluster,Head,G,D]=tcl.reshape(_quant(q))
        kx:f8_e4[Aug,Cluster,Head,D]=tcl.reshape(_quant(data_k))
        layout=tcl.context(layout={tcl.Cluster:Cluster})
        dot:f32[B,Cluster,Head,G,Aug]=einsum_dpe_typed(qs,kx,[B,Cluster,Head,G,Aug],tcl.f32,compiler_hints=layout)
        qk:f32[B,H,G,Aug]=tcl.reshape(dot)
    else:
        qk:f32[B,H,G,Aug]=einsum_dpe_typed(q,data_k,[B,H,G,Aug],tcl.f32)
    masked:f32[B,H,G,Aug]=_attention_scores(qk,bias,ages)
    extra:f32[B,H,G]=softmax_with_sink_exp_sink(masked,sink,[Aug])
    probs:bf16[B,H,G,Aug]=softmax_with_sink_normalize(masked,sink,extra,[Aug])
    if partition:
        vx:f8_e4[Aug,Cluster,Head,D]=tcl.reshape(_quant(data_v))
        px:f8_e4[B,Cluster,Head,G,Aug]=tcl.reshape(probability35(probs))
        ranked:f32[B,Cluster,Head,G,D]=einsum_dpe_typed(px,vx,[B,Cluster,Head,G,D],tcl.f32,compiler_hints=layout)
        result:bf16[B,H,G,D]=tcl.reshape(restore38(ranked))
    else:
        result:bf16[B,H,G,D]=einsum_dpe_typed(probs,data_v,[B,H,G,D],tcl.bf16)
    kc.copy_(after_k)
    vc.copy_(after_v)
    return result

