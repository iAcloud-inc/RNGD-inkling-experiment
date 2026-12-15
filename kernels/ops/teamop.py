from __future__ import annotations

import furiosa.tcl as tcl

from device_attention import (_tap_slots,_ring_slot,_ages,_relative_indices,_scaled_l2_clip,
     QK_THRESHOLD,REL_THRESHOLD,_attention_scores,_gate_output,_l2_clip,rms_norm_no_scale_bf16_naive,
     softmax_with_sink_exp_sink,softmax_with_sink_normalize,einsum_dpe_typed)

from batched_attention import _flattened_slot

from resident_projections import _resident_conv

from decoder_state import normalize_completed, fixed_sliding_qkv, pair_qkv, fixed_post_attention, packed_post_attention_gate

@tcl.kernel
def teamplan(pos:i32[B],lanes:i32[B],L:tcl.Axis,T:tcl.Axis,S:tcl.Axis,Ux:tcl.Axis,W:tcl.Axis)->(i32[B,L],i32[B],i32[B,S],i32[B,Ux]):
    lags:i32[L]=tcl.arange(L)
    taps:i32[B,L]=_tap_slots(pos,lags)
    ti:i32[B,L]=_flattened_slot(lanes,taps,4)
    rows:i32[B,T]=tcl.reshape(pos)
    slot:i32[B,T]=_ring_slot(rows,3)
    which:i32[B,T]=_flattened_slot(lanes,slot,4)
    write:i32[B]=tcl.reshape(which)
    slots:i32[S]=tcl.arange(S)
    ages:i32[B,S]=_ages(pos,slots)
    grid:i32[B,Ux,W]=tcl.reshape(ages)
    starts:i32[B,Ux]=tcl.slice(grid,W,0)
    bit:i32[B,Ux]=_relative_indices(starts,True,1023)
    return ti,write,ages,bit

@tcl.kernel
def residentbody(q:bf16[B,X],k:bf16[B,X],v:bf16[B,X],tap:i32[B,L],slot:i32[B],ages:i32[B,S],bit:i32[B,Ux],
        lanes:i32[B],row:i32[B],kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
        kh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],vh:tcl.MutTensor[tcl.bf16,[Z,L,H,D]],
        packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
        keys:tcl.MutTensor[tcl.bf16,[F,H,D]],values:tcl.MutTensor[tcl.bf16,[F,H,D]],
        shared:tcl.constexpr[bool],pin:tcl.constexpr[bool])->bf16[B,X]:
    tcl.static_assert(F.size==S.size*Z.size)
    Q=tcl.Axis(H.size*G.size*D.size)
    Rel=tcl.Axis(H.size*G.size*R.size)
    Heads=tcl.Axis(H.size*G.size)
    Side=tcl.Axis(1024)
    if shared:
        tcl.static_assert(P.size==8608)
        projected=einsum_dpe_typed(q,packed,[B,P],tcl.bf16)
        k1:bf16[B,Side]=tcl.slice(projected,P,6560,output_axis=Side)
        v1:bf16[B,Side]=tcl.slice(projected,P,7584,output_axis=Side)
        rawk:bf16[B,H,D]=tcl.reshape(k1)
        rawv:bf16[B,H,D]=tcl.reshape(v1)
    else:
        tcl.static_assert(P.size==6560)
        pair:bf16[B,A,X]=tcl.concat([k,v],output_axis_at=(A,1))
        dots:bf16[B,A,H,D]=einsum_dpe_typed(pair,kp,[B,A,H,D],tcl.bf16)
        rawk:bf16[B,H,D]=tcl.slice(dots,A,0)
        rawv:bf16[B,H,D]=tcl.slice(dots,A,1)
        projected=einsum_dpe_typed(q,packed,[B,P],tcl.bf16)
    km,hk=_resident_conv(k,rawk,kt,kd,tap,slot,kh,False)
    vm,hv=_resident_conv(v,rawv,vt,vd,tap,slot,vh,False)
    kh.copy_(hk)
    vh.copy_(hv)
    kr:bf16[B,H,D]=_l2_clip(km,D)
    vr:bf16[B,H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
    key:bf16[F,H,D]=tcl.scatter(kr,row,F,init=keys)
    val:bf16[F,H,D]=tcl.scatter(vr,row,F,init=values)
    keys.copy_(key)
    values.copy_(val)
    ringk:bf16[Z,S,H,D]=tcl.reshape(key)
    ringv:bf16[Z,S,H,D]=tcl.reshape(val)
    ka:bf16[B,S,H,D]=tcl.gather(ringk,lanes,Z)
    va:bf16[B,S,H,D]=tcl.gather(ringv,lanes,Z)
    q0:bf16[B,Q]=tcl.slice(projected,P,0,output_axis=Q)
    r0:bf16[B,Rel]=tcl.slice(projected,P,Q.size,output_axis=Rel)
    s0:bf16[B,Heads]=tcl.slice(projected,P,Q.size+Rel.size,output_axis=Heads)
    g0:bf16[B,Q]=tcl.slice(projected,P,Q.size+Rel.size+32,output_axis=Q)
    q_raw:bf16[B,H,G,D]=tcl.reshape(q0)
    r_raw:bf16[B,H,G,R]=tcl.reshape(r0)
    sink:bf16[B,H,G]=tcl.reshape(s0)
    gate:bf16[B,H,G,D]=tcl.reshape(g0)
    query:bf16[B,H,G,D]=_scaled_l2_clip(q_raw,qg,D,QK_THRESHOLD)
    relative:bf16[B,H,G,R]=_scaled_l2_clip(r_raw,rg,R,REL_THRESHOLD)
    chunk:bf16[B,Ux,W,R]=tcl.gather(bank,bit,E)
    profile:bf16[B,S,R]=tcl.reshape(chunk)
    bias:bf16[B,H,G,S]=einsum_dpe_typed(relative,profile,[B,H,G,S],tcl.bf16)
    if pin:
        Cluster=tcl.Axis(2)
        Head=tcl.Axis(H.size.div_exact(2))
        hp=tcl.compiler_hints(layout={tcl.Cluster:Cluster,tcl.Partitioning:[Head]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
        qx:bf16[B,Cluster,Head,G,D]=tcl.reshape(query)
        kx:bf16[B,S,Cluster,Head,D]=tcl.reshape(ka)
        dot:f32[B,Cluster,Head,G,S]=einsum_dpe_typed(qx,kx,[B,Cluster,Head,G,S],tcl.f32,compiler_hints=hp)
        qk:f32[B,H,G,S]=tcl.reshape(dot)
    else:
        qk:f32[B,H,G,S]=einsum_dpe_typed(query,ka,[B,H,G,S],tcl.f32)
    masked:f32[B,H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[B,H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    probs:bf16[B,H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    if pin:
        vx:bf16[B,S,Cluster,Head,D]=tcl.reshape(va)
        px:bf16[B,Cluster,Head,G,S]=tcl.reshape(probs)
        act:bf16[B,Cluster,Head,G,D]=einsum_dpe_typed(px,vx,[B,Cluster,Head,G,D],tcl.bf16,compiler_hints=hp)
        att:bf16[B,H,G,D]=tcl.reshape(act)
    else:
        att:bf16[B,H,G,D]=einsum_dpe_typed(probs,va,[B,H,G,D],tcl.bf16)
    gated:bf16[B,H,G,D]=_gate_output(att,gate)
    return einsum_dpe_typed(gated,out,[B,X],tcl.bf16)

