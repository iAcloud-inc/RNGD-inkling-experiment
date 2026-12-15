from __future__ import annotations

from decoder_state import *

from aligned23 import order23paired,rapidback

@tcl.tensor_operation
def fcombine(f,p,extra):
    keep=tcl.operation.subf(1.0,f)
    value=tcl.operation.mulf(p,keep)
    return tcl.operation.addf(value,extra)

@tcl.tensor_operation
def round_both(p,q):
    return tcl.commit.typecast(tcl.operation.addf(p,q),tcl.bf16)

@tcl.kernel
def same_pair_qkv(s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    tcl.static_assert(Q.size==1)
    shared:f32[B,D]=read_fixed_one(states,query)
    target:f32[B,A,D]=broadcast_to(shared,[B,A,D])
    norm:bf16[B,D]=unweighted_rms(shared,D,tcl.bf16)
    source:f32[B,A,D]=tcl.slice(messages,M,0,output_axis=A)
    m_norm:bf16[B,A,D]=unweighted_rms(source,D,tcl.bf16)
    h_norm:bf16[B,A,D]=broadcast_to(norm,[B,A,D])
    paired:bf16[B,A,PairD]=tcl.concat([h_norm,m_norm],output_axis_at=(PairD,2))
    reduced:bf16[B,A,R]=einsum_dpe(paired,down,[B,A,R],tcl.bf16)
    gates: f32[B,A,Z,D] = project_tanh(reduced, up, [B,A,Z,D])
    forget_gate: f32[B,A,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,A,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, A, D] = one_minus(forget_gate)
    kept: f32[B, A, D] = binary_mul(target, keep)
    incoming: f32[B, A, D] = binary_mul(source, message_gate)
    mixed: f32[B, A, D] = binary_add(kept, incoming)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def same_packed_recurrent_gate(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    h_m: bf16[B, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 1))
    reduced: bf16[B, R] = einsum_dpe(h_m, down, [B, R], tcl.bf16)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, D] = one_minus(forget_gate)
    kept: f32[B, D] = binary_mul(hidden, keep)
    incoming: f32[B, D] = binary_mul(message, message_gate)
    result: f32[B, D] = binary_add(kept, incoming)
    return result

@tcl.kernel
def same_packed_recurrent_gate_norm(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = same_packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def same_packed_post_attention_gate(block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = same_packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def ordersamerecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=same_pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=order23paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=same_packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def ordersamerecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=ordersamerecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def fold_pair_qkv(s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    tcl.static_assert(Q.size==1)
    shared:f32[B,D]=read_fixed_one(states,query)
    target:f32[B,A,D]=broadcast_to(shared,[B,A,D])
    norm:bf16[B,D]=unweighted_rms(shared,D,tcl.bf16)
    source:f32[B,A,D]=tcl.slice(messages,M,0,output_axis=A)
    m_norm:bf16[B,A,D]=unweighted_rms(source,D,tcl.bf16)
    h_norm:bf16[B,A,D]=broadcast_to(norm,[B,A,D])
    paired:bf16[B,A,PairD]=tcl.concat([h_norm,m_norm],output_axis_at=(PairD,2))
    reduced:bf16[B,A,R]=einsum_dpe(paired,down,[B,A,R],tcl.bf16)
    gates: f32[B,A,Z,D] = project_tanh(reduced, up, [B,A,Z,D])
    forget_gate: f32[B,A,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,A,D] = tcl.slice(gates, Z, 1)
    extra:f32[B,A,D]=binary_mul(source,message_gate)
    mixed:f32[B,A,D]=fcombine(forget_gate,target,extra)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def fold_packed_recurrent_gate(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    h_m: bf16[B, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 1))
    reduced: bf16[B, R] = einsum_dpe(h_m, down, [B, R], tcl.bf16)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    extra:f32[B,D]=binary_mul(message,message_gate)
    result:f32[B,D]=fcombine(forget_gate,hidden,extra)
    return result

@tcl.kernel
def fold_packed_recurrent_gate_norm(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = fold_packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def fold_packed_post_attention_gate(block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = fold_packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def orderfoldrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=fold_pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=order23paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=fold_packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def orderfoldrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderfoldrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def epoch_pair_qkv(s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    tcl.static_assert(Q.size==1)
    shared:f32[B,D]=read_fixed_one(states,query)
    target:f32[B,A,D]=broadcast_to(shared,[B,A,D])
    norm:bf16[B,D]=unweighted_rms(shared,D,tcl.bf16)
    source:f32[B,A,D]=tcl.slice(messages,M,0,output_axis=A)
    m_norm:bf16[B,A,D]=unweighted_rms(source,D,tcl.bf16)
    Both=tcl.Axis(2)
    halves:bf16[A,R,Both,D]=tcl.reshape(down)
    wd:bf16[A,R,D]=tcl.slice(halves,Both,0)
    wm:bf16[A,R,D]=tcl.slice(halves,Both,1)
    d0:f32[B,A,R]=einsum_dpe(norm,wd,[B,A,R],tcl.f32)
    d1:f32[B,A,R]=einsum_dpe(m_norm,wm,[B,A,R],tcl.f32)
    reduced:bf16[B,A,R]=round_both(d0,d1)
    gates: f32[B,A,Z,D] = project_tanh(reduced, up, [B,A,Z,D])
    forget_gate: f32[B,A,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,A,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, A, D] = one_minus(forget_gate)
    kept: f32[B, A, D] = binary_mul(target, keep)
    incoming: f32[B, A, D] = binary_mul(source, message_gate)
    mixed: f32[B, A, D] = binary_add(kept, incoming)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def epoch_packed_recurrent_gate(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    h_m: bf16[B, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 1))
    reduced: bf16[B, R] = einsum_dpe(h_m, down, [B, R], tcl.bf16)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, D] = one_minus(forget_gate)
    kept: f32[B, D] = binary_mul(hidden, keep)
    incoming: f32[B, D] = binary_mul(message, message_gate)
    result: f32[B, D] = binary_add(kept, incoming)
    return result

@tcl.kernel
def epoch_packed_recurrent_gate_norm(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = epoch_packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def epoch_packed_post_attention_gate(block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = epoch_packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def orderepochrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=epoch_pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=order23paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=epoch_packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def orderepochrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderepochrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def boost_pair_qkv(s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    tcl.static_assert(Q.size==1)
    shared:f32[B,D]=read_fixed_one(states,query)
    target:f32[B,A,D]=broadcast_to(shared,[B,A,D])
    norm:bf16[B,D]=unweighted_rms(shared,D,tcl.bf16)
    source:f32[B,A,D]=tcl.slice(messages,M,0,output_axis=A)
    m_norm:bf16[B,A,D]=unweighted_rms(source,D,tcl.bf16)
    Both=tcl.Axis(2)
    halves:bf16[A,R,Both,D]=tcl.reshape(down)
    wd:bf16[A,R,D]=tcl.slice(halves,Both,0)
    wm:bf16[A,R,D]=tcl.slice(halves,Both,1)
    d0:f32[B,A,R]=einsum_dpe(norm,wd,[B,A,R],tcl.f32)
    d1:f32[B,A,R]=einsum_dpe(m_norm,wm,[B,A,R],tcl.f32)
    reduced:bf16[B,A,R]=round_both(d0,d1)
    gates: f32[B,A,Z,D] = project_tanh(reduced, up, [B,A,Z,D])
    forget_gate: f32[B,A,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,A,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, A, D] = one_minus(forget_gate)
    kept: f32[B, A, D] = binary_mul(target, keep)
    incoming: f32[B, A, D] = binary_mul(source, message_gate)
    mixed: f32[B, A, D] = binary_add(kept, incoming)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def boost_packed_recurrent_gate(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    Both=tcl.Axis(2)
    halves:bf16[R,Both,D]=tcl.reshape(down)
    wd:bf16[R,D]=tcl.slice(halves,Both,0)
    wm:bf16[R,D]=tcl.slice(halves,Both,1)
    d0:f32[B,R]=einsum_dpe(h_norm,wd,[B,R],tcl.f32)
    d1:f32[B,R]=einsum_dpe(m_norm,wm,[B,R],tcl.f32)
    reduced:bf16[B,R]=round_both(d0,d1)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    keep: f32[B, D] = one_minus(forget_gate)
    kept: f32[B, D] = binary_mul(hidden, keep)
    incoming: f32[B, D] = binary_mul(message, message_gate)
    result: f32[B, D] = binary_add(kept, incoming)
    return result

@tcl.kernel
def boost_packed_recurrent_gate_norm(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = boost_packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def boost_packed_post_attention_gate(block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = boost_packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def orderboostrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=boost_pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=order23paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=boost_packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def orderboostrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderboostrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def split_pair_qkv(s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    tcl.static_assert(Q.size==1)
    shared:f32[B,D]=read_fixed_one(states,query)
    target:f32[B,A,D]=broadcast_to(shared,[B,A,D])
    norm:bf16[B,D]=unweighted_rms(shared,D,tcl.bf16)
    source:f32[B,A,D]=tcl.slice(messages,M,0,output_axis=A)
    m_norm:bf16[B,A,D]=unweighted_rms(source,D,tcl.bf16)
    Both=tcl.Axis(2)
    halves:bf16[A,R,Both,D]=tcl.reshape(down)
    wd:bf16[A,R,D]=tcl.slice(halves,Both,0)
    wm:bf16[A,R,D]=tcl.slice(halves,Both,1)
    d0:f32[B,A,R]=einsum_dpe(norm,wd,[B,A,R],tcl.f32)
    d1:f32[B,A,R]=einsum_dpe(m_norm,wm,[B,A,R],tcl.f32)
    reduced:bf16[B,A,R]=round_both(d0,d1)
    gates: f32[B,A,Z,D] = project_tanh(reduced, up, [B,A,Z,D])
    forget_gate: f32[B,A,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,A,D] = tcl.slice(gates, Z, 1)
    extra:f32[B,A,D]=binary_mul(source,message_gate)
    mixed:f32[B,A,D]=fcombine(forget_gate,target,extra)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def split_packed_recurrent_gate(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    h_m: bf16[B, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 1))
    reduced: bf16[B, R] = einsum_dpe(h_m, down, [B, R], tcl.bf16)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    extra:f32[B,D]=binary_mul(message,message_gate)
    result:f32[B,D]=fcombine(forget_gate,hidden,extra)
    return result

@tcl.kernel
def split_packed_recurrent_gate_norm(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = split_packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def split_packed_post_attention_gate(block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = split_packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def ordersplitrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=split_pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=order23paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=split_packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def ordersplitrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=ordersplitrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def together_pair_qkv(s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    tcl.static_assert(Q.size==1)
    shared:f32[B,D]=read_fixed_one(states,query)
    target:f32[B,A,D]=broadcast_to(shared,[B,A,D])
    norm:bf16[B,D]=unweighted_rms(shared,D,tcl.bf16)
    source:f32[B,A,D]=tcl.slice(messages,M,0,output_axis=A)
    m_norm:bf16[B,A,D]=unweighted_rms(source,D,tcl.bf16)
    Both=tcl.Axis(2)
    halves:bf16[A,R,Both,D]=tcl.reshape(down)
    wd:bf16[A,R,D]=tcl.slice(halves,Both,0)
    wm:bf16[A,R,D]=tcl.slice(halves,Both,1)
    d0:f32[B,A,R]=einsum_dpe(norm,wd,[B,A,R],tcl.f32)
    d1:f32[B,A,R]=einsum_dpe(m_norm,wm,[B,A,R],tcl.f32)
    reduced:bf16[B,A,R]=round_both(d0,d1)
    gates: f32[B,A,Z,D] = project_tanh(reduced, up, [B,A,Z,D])
    forget_gate: f32[B,A,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,A,D] = tcl.slice(gates, Z, 1)
    extra:f32[B,A,D]=binary_mul(source,message_gate)
    mixed:f32[B,A,D]=fcombine(forget_gate,target,extra)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def together_packed_recurrent_gate(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    Both=tcl.Axis(2)
    halves:bf16[R,Both,D]=tcl.reshape(down)
    wd:bf16[R,D]=tcl.slice(halves,Both,0)
    wm:bf16[R,D]=tcl.slice(halves,Both,1)
    d0:f32[B,R]=einsum_dpe(h_norm,wd,[B,R],tcl.f32)
    d1:f32[B,R]=einsum_dpe(m_norm,wm,[B,R],tcl.f32)
    reduced:bf16[B,R]=round_both(d0,d1)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    extra:f32[B,D]=binary_mul(message,message_gate)
    result:f32[B,D]=fcombine(forget_gate,hidden,extra)
    return result

@tcl.kernel
def together_packed_recurrent_gate_norm(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = together_packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def together_packed_post_attention_gate(block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = together_packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def ordertogetherrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=together_pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=order23paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=together_packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def ordertogetherrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=ordertogetherrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def ctrlgate_pair_qkv(s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    tcl.static_assert(Q.size==1)
    shared:f32[B,D]=read_fixed_one(states,query)
    target:f32[B,A,D]=broadcast_to(shared,[B,A,D])
    norm:bf16[B,D]=unweighted_rms(shared,D,tcl.bf16)
    source:f32[B,A,D]=tcl.slice(messages,M,0,output_axis=A)
    m_norm:bf16[B,A,D]=unweighted_rms(source,D,tcl.bf16)
    Both=tcl.Axis(2)
    halves:bf16[A,R,Both,D]=tcl.reshape(down)
    wd:bf16[A,R,D]=tcl.slice(halves,Both,0)
    wm:bf16[A,R,D]=tcl.slice(halves,Both,1)
    d0:f32[B,A,R]=einsum_dpe(norm,wd,[B,A,R],tcl.f32)
    d1:f32[B,A,R]=einsum_dpe(m_norm,wm,[B,A,R],tcl.f32)
    reduced:bf16[B,A,R]=round_both(d0,d1)
    fu:bf16[A,D,R]=tcl.slice(up,Z,0)
    mu:bf16[A,D,R]=tcl.slice(up,Z,1)
    forget_gate:f32[B,A,D]=project_tanh(reduced,fu,[B,A,D])
    message_gate:f32[B,A,D]=project_tanh(reduced,mu,[B,A,D])
    extra:f32[B,A,D]=binary_mul(source,message_gate)
    mixed:f32[B,A,D]=fcombine(forget_gate,target,extra)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def ctrlgate_packed_recurrent_gate(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    h_m: bf16[B, PairD] = tcl.concat([h_norm, m_norm], output_axis_at=(PairD, 1))
    reduced: bf16[B, R] = einsum_dpe(h_m, down, [B, R], tcl.bf16)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    extra:f32[B,D]=binary_mul(message,message_gate)
    result:f32[B,D]=fcombine(forget_gate,hidden,extra)
    return result

@tcl.kernel
def ctrlgate_packed_recurrent_gate_norm(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = ctrlgate_packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def ctrlgate_packed_post_attention_gate(block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = ctrlgate_packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def orderctrlgaterecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=ctrlgate_pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=order23paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=ctrlgate_packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def orderctrlgaterecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderctrlgaterecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

@tcl.kernel
def ctlsplit_pair_qkv(s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], hidden: bf16[B, D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[A, R, PairD], up: bf16[A, Z, D, R], norm_gain: bf16[A, D], N: tcl.Axis,
) -> (bf16[B, D], bf16[B, D], bf16[B, D]):
    tcl.static_assert(A.size == 3)
    tcl.static_assert(M.size == 4)
    partial: f32[B,D] = normalize_completed(hidden)
    states: f32[B, N, D] = active_states(s0, s1, s2, s3, partial, N)
    tcl.static_assert(Q.size==1)
    shared:f32[B,D]=read_fixed_one(states,query)
    target:f32[B,A,D]=broadcast_to(shared,[B,A,D])
    norm:bf16[B,D]=unweighted_rms(shared,D,tcl.bf16)
    source:f32[B,A,D]=tcl.slice(messages,M,0,output_axis=A)
    m_norm:bf16[B,A,D]=unweighted_rms(source,D,tcl.bf16)
    Both=tcl.Axis(2)
    halves:bf16[A,R,Both,D]=tcl.reshape(down)
    wd:bf16[A,R,D]=tcl.slice(halves,Both,0)
    wm:bf16[A,R,D]=tcl.slice(halves,Both,1)
    d0:f32[B,A,R]=einsum_dpe(norm,wd,[B,A,R],tcl.f32)
    d1:f32[B,A,R]=einsum_dpe(m_norm,wm,[B,A,R],tcl.f32)
    reduced:bf16[B,A,R]=round_both(d0,d1)
    fu:bf16[A,D,R]=tcl.slice(up,Z,0)
    mu:bf16[A,D,R]=tcl.slice(up,Z,1)
    forget_gate:f32[B,A,D]=project_tanh(reduced,fu,[B,A,D])
    message_gate:f32[B,A,D]=project_tanh(reduced,mu,[B,A,D])
    extra:f32[B,A,D]=binary_mul(source,message_gate)
    mixed:f32[B,A,D]=fcombine(forget_gate,target,extra)
    normalized: bf16[B, A, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    q: bf16[B, D] = tcl.slice(normalized, A, 0)
    k: bf16[B, D] = tcl.slice(normalized, A, 1)
    v: bf16[B, D] = tcl.slice(normalized, A, 2)
    return q, k, v

@tcl.kernel
def ctlsplit_packed_recurrent_gate(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R],
) -> f32[B, D]:
    h_norm: bf16[B, D] = unweighted_rms(hidden, D, tcl.bf16)
    m_norm: bf16[B, D] = unweighted_rms(message, D, tcl.bf16)
    Both=tcl.Axis(2)
    halves:bf16[R,Both,D]=tcl.reshape(down)
    wd:bf16[R,D]=tcl.slice(halves,Both,0)
    wm:bf16[R,D]=tcl.slice(halves,Both,1)
    d0:f32[B,R]=einsum_dpe(h_norm,wd,[B,R],tcl.f32)
    d1:f32[B,R]=einsum_dpe(m_norm,wm,[B,R],tcl.f32)
    reduced:bf16[B,R]=round_both(d0,d1)
    gates: f32[B,Z,D] = project_tanh(reduced, up, [B,Z,D])
    forget_gate: f32[B,D] = tcl.slice(gates, Z, 0)
    message_gate: f32[B,D] = tcl.slice(gates, Z, 1)
    extra:f32[B,D]=binary_mul(message,message_gate)
    result:f32[B,D]=fcombine(forget_gate,hidden,extra)
    return result

@tcl.kernel
def ctlsplit_packed_recurrent_gate_norm(hidden: f32[B, D], message: f32[B, D],
    down: bf16[R, PairD], up: bf16[Z, D, R], norm_gain: bf16[D],
) -> bf16[B, D]:
    mixed: f32[B, D] = ctlsplit_packed_recurrent_gate(hidden, message, down, up)
    result: bf16[B, D] = rms_norm_bf16_naive(mixed, norm_gain, [D], NORM_EPS, float(D.size))
    return result

@tcl.kernel
def ctlsplit_packed_post_attention_gate(block_residual: bf16[B, D], attention: bf16[B, D], history: tcl.MutTensor[tcl.bf16, [B,H,D]],
    w: f32[D, K], keep_previous: f32[B], s0: f32[B,D], s1: f32[B,D], s2: f32[B,D], s3: f32[B,D], query: f32[Q, D],
    messages: f32[B, M, D], down: bf16[R, PairD], up: bf16[Z, D, R],
    norm_gain: bf16[D], N: tcl.Axis,
) -> (f32[B,D], bf16[B,D]):
    output: bf16[B,D] = post_conv_bf16_history(attention, history, w)
    previous: f32[B, D] = binary_mul(block_residual, keep_previous)
    residual: f32[B, D] = binary_add(output, previous)
    partial: f32[B,D] = unweighted_rms(residual, D, tcl.f32)
    states: f32[B,N,D] = active_states(s0, s1, s2, s3, partial, N)
    pulled: f32[B, D] = read_fixed_one(states, query)
    message: f32[B, D] = tcl.slice(messages, M, 3)
    normalized: bf16[B, D] = ctlsplit_packed_recurrent_gate_norm(pulled, message, down, up, norm_gain)
    return residual, normalized

@tcl.kernel
def orderctlsplitrecurfront(x:bf16[B,X],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis)->(f32[B,X],bf16[B,X]):
    yq,yk,yv=ctlsplit_pair_qkv(s0,s1,s2,s3,x,aq,msg,qd,qu,norm,N)
    q:bf16[X]=tcl.reshape(yq)
    k:bf16[X]=tcl.reshape(yk)
    v:bf16[X]=tcl.reshape(yv)
    att=order23paired(q,k,v,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,False,True,True)
    ar:bf16[B,X]=tcl.reshape(att)
    skip,act=ctlsplit_packed_post_attention_gate(x,ar,hc,wc,keep,s0,s1,s2,s3,mq,msg,md,mu,mn,N)
    return skip,act

@tcl.kernel
def orderctlsplitrecur(skip:f32[B,X],act:bf16[B,X],gate:bf16[Z,X],bias:f32[Z],w:f8_e4[Z,Y,M,V],gu:f32[Z],
          w2:f8_e4[Z,Y,I,V],gd:f32[Z],
          hm:tcl.MutTensor[tcl.bf16,[B,C,X]],wc2:f32[X,L],s0:f32[B,X],s1:f32[B,X],s2:f32[B,X],s3:f32[B,X],aq:f32[Q,X],norm:bf16[Three,X],tap:i32[L],slot:i32[T],row:i32[T],ages:i32[S],bit:i32[Ux],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],bank:bf16[E,W,R],out:bf16[X,H,G,D],
          keys:tcl.MutTensor[tcl.bf16,[S,H,D]],values:tcl.MutTensor[tcl.bf16,[S,H,D]],
          hc:tcl.MutTensor[tcl.bf16,[B,C,X]],wc:f32[X,L],keep:f32[B],mq:f32[Q,X],mn:bf16[X],
          msg:f32[B,Four,X],qd:bf16[Three,Rank,XX],qu:bf16[Three,A,X,Rank],md:bf16[Rank,XX],mu:bf16[A,X,Rank],N:tcl.Axis,K:tcl.Axis,V:tcl.Axis,F:tcl.Axis)->(f32[B,X],bf16[B,X]):
    hidden=rapidback(skip,act,gate,bias,w,gu,w2,gd,hm,wc2,K,V,F,2,False)
    result,act2=orderctlsplitrecurfront(hidden,s0,s1,s2,s3,aq,norm,tap,slot,row,ages,bit,kp,kt,vt,kd,vd,kh,vh,packed,qg,rg,bank,out,keys,values,hc,wc,keep,mq,mn,msg,qd,qu,md,mu,N)
    return result,act2

