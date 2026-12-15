from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.tensor import broadcast_to
from furiosa.kernels.common.rms_norm import rms_norm_no_scale_bf16_naive
from furiosa.kernels.common.softmax import softmax_with_sink_exp_sink,softmax_with_sink_normalize
from device_attention import _ages,_tap_slots,_ring_slot,_convolve,_l2_clip,_relative_indices,_attention_scores


@tcl.tensor_operation
def _offset(x,base):
    return tcl.operation.addi(x,base)


@tcl.tensor_operation
def _history_index(offset,past,base):
    future=tcl.operation.addi(offset,base)
    return tcl.operation.where(offset>=0,future,past)


@tcl.tensor_operation
def _relative_slot(slot,first,mask):
    delta=tcl.operation.subi(slot,first)
    return tcl.operation.bit_andi(delta,mask)


@tcl.tensor_operation
def _valid_future(rel,rows):
    return tcl.operation.where(rel<rows,rel,-1)


@tcl.tensor_operation
def _pick_index(delta,replacement,original):
    return tcl.operation.where(delta>0,replacement,original)


@tcl.kernel
def mix(raw:bf16[B,H,D],prior:bf16[P,H,D],taps:bf16[P,H,D],indices:i32[B,P])->bf16[B,H,D]:
    Aug=tcl.Axis(P.size+B.size)
    source:bf16[Aug,H,D]=tcl.concat([prior,raw],output_axis_at=(Aug,0))
    windows:bf16[B,P,H,D]=tcl.gather(source,indices,Aug)
    result:bf16[B,H,D]=_convolve(windows,taps,raw,P,5.0**-0.5)
    return result


@tcl.kernel
def append_tile(raw_k:bf16[B,H,D],raw_v:bf16[B,H,D],pos:i32[B],kt:bf16[P,H,D],vt:bf16[P,H,D],
                kh:tcl.MutTensor[tcl.bf16,[P,H,D]],vh:tcl.MutTensor[tcl.bf16,[P,H,D]],
                kc:tcl.MutTensor[tcl.bf16,[S,H,D]],vc:tcl.MutTensor[tcl.bf16,[S,H,D]],mask:tcl.constexpr[int]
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
    slots:i32[B]=_ring_slot(pos,mask)
    old_k:bf16[B,H,D]=tcl.gather(kc,slots,S)
    old_v:bf16[B,H,D]=tcl.gather(vc,slots,S)
    final_pos:i32[P]=tcl.slice(pos,B,B.size-P.size,output_axis=P)
    last:i32[P]=_ring_slot(final_pos,3)
    last_k:bf16[P,H,D]=tcl.slice(raw_k,B,B.size-P.size,output_axis=P)
    last_v:bf16[P,H,D]=tcl.slice(raw_v,B,B.size-P.size,output_axis=P)
    sh:bf16[P,H,D]=tcl.scatter(last_k,last,P,init=kh)
    sv:bf16[P,H,D]=tcl.scatter(last_v,last,P,init=vh)
    after_k:bf16[S,H,D]=tcl.scatter(keys,slots,S,init=kc)
    after_v:bf16[S,H,D]=tcl.scatter(values,slots,S,init=vc)
    kh.copy_(sh)
    vh.copy_(sv)
    kc.copy_(after_k)
    vc.copy_(after_v)
    return old_k,old_v


@tcl.kernel
def causal_attention(q:bf16[B,H,G,D],r:bf16[B,H,G,R],sink:bf16[B,H,G],pos:i32[B],bank:bf16[E,R],
                     kc:bf16[S,H,D],vc:bf16[S,H,D],old_k:bf16[B,H,D],old_v:bf16[B,H,D],
                     mask:tcl.constexpr[int],wrapped:tcl.constexpr[bool])->bf16[B,H,G,D]:
    slots:i32[S]=tcl.arange(S)
    ages:i32[B,S]=_ages(pos,slots)
    dist:i32[B,S]=_relative_indices(ages,True,mask)
    profiles:bf16[B,S,R]=tcl.gather(bank,dist,E)
    if wrapped:
        Aug=tcl.Axis(S.size+B.size)
        first:tcl.Tensor[tcl.i32,[]]=tcl.slice(pos,B,0)
        rel:i32[S]=_relative_slot(slots,first,mask)
        offsets:i32[B]=_ages(pos,first)
        future:i32[S]=_valid_future(rel,B.size)
        past:i32[S]=_offset(rel,S.size)
        past_rows:i32[B,S]=broadcast_to(past,[B,S])
        current_rows:i32[B,S]=broadcast_to(slots,[B,S])
        offset_rows:i32[B,S]=broadcast_to(offsets,[B,S])
        future_rows:i32[B,S]=broadcast_to(future,[B,S])
        delta:i32[B,S]=_ages(future_rows,offset_rows)
        ix:i32[B,S]=_pick_index(delta,past_rows,current_rows)
        src_k:bf16[Aug,H,D]=tcl.concat([kc,old_k],output_axis_at=(Aug,0))
        src_v:bf16[Aug,H,D]=tcl.concat([vc,old_v],output_axis_at=(Aug,0))
        keys:bf16[B,S,H,D]=tcl.gather(src_k,ix,Aug)
        vals:bf16[B,S,H,D]=tcl.gather(src_v,ix,Aug)
        qk=einsum_dpe_typed(q,keys,[B,H,G,S],tcl.f32)
    else:
        qk=einsum_dpe_typed(q,kc,[B,H,G,S],tcl.f32)
    bias=einsum_dpe_typed(r,profiles,[B,H,G,S],tcl.bf16)
    scores:f32[B,H,G,S]=_attention_scores(qk,bias,ages)
    es:f32[B,H,G]=softmax_with_sink_exp_sink(scores,sink,[S])
    prob:bf16[B,H,G,S]=softmax_with_sink_normalize(scores,sink,es,[S])
    if wrapped:
        return einsum_dpe_typed(prob,vals,[B,H,G,D],tcl.bf16)
    return einsum_dpe_typed(prob,vc,[B,H,G,D],tcl.bf16)


def prefill_sliding_mode(policy, width, end, capacity, window):
    """Choose the tested physical shape and preserve scalar attention across ring replacement."""
    if width not in (4, 8) or capacity < window:
        return None
    wrapped = end > window
    if policy in ("1", "tile"):
        return None if wrapped else "tile"
    if policy == "auto":
        if wrapped:
            return None
        return "tile" if width == 4 else "scalar"
    if policy == "exact":
        return "scalar_wrap" if wrapped else "scalar"
    return None
