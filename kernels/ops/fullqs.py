from __future__ import annotations

import furiosa.tcl as tcl

from paged_serving import _quantize,_make_query_parts,_project_append_kv

from device_attention import (_ring_slot,_tap_slots,_update_conv,_l2_clip,
                               rms_norm_no_scale_bf16_naive,einsum_dpe_typed)

@tcl.kernel
def front(q:bf16[X],k:bf16[X],v:bf16[X],pos:i32[T],
          kp:bf16[A,H,D,X],kt:bf16[L,H,D],vt:bf16[L,H,D],kd:bf16[L,H,X],vd:bf16[L,H,X],
          kh:tcl.MutTensor[tcl.bf16,[L,H,D]],vh:tcl.MutTensor[tcl.bf16,[L,H,D]],
          packed:bf16[P,X],qg:bf16[H,G,D],rg:bf16[H,G,R],
          keys:tcl.MutTensor[tcl.f8_e4,[T,H,D]],values:tcl.MutTensor[tcl.f8_e4,[T,H,D]],
          split:tcl.constexpr[bool])->(bf16[H,G,D],bf16[H,G,R],bf16[H,G],bf16[H,G,D]):
    if split:
        scalar:tcl.Tensor[tcl.i32,[]]=tcl.reshape(pos)
        pair:bf16[A,X]=tcl.concat([k,v],output_axis_at=(A,0))
        dots:bf16[A,H,D]=einsum_dpe_typed(pair,kp,[A,H,D],tcl.bf16)
        rawk:bf16[H,D]=tcl.slice(dots,A,0)
        rawv:bf16[H,D]=tcl.slice(dots,A,1)
        lags:i32[L]=tcl.arange(L)
        tap:i32[L]=_tap_slots(scalar,lags)
        slot:i32[T]=_ring_slot(pos,3)
        km=_update_conv(k,rawk,kt,kd,tap,slot,kh,True)
        vm=_update_conv(v,rawv,vt,vd,tap,slot,vh,True)
        kr:bf16[H,D]=_l2_clip(km,D)
        vr:bf16[H,D]=rms_norm_no_scale_bf16_naive(vm,[D],1.e-6,128.0)
        tk:bf16[T,H,D]=tcl.reshape(kr)
        tv:bf16[T,H,D]=tcl.reshape(vr)
        keys.copy_(_quantize(tk))
        values.copy_(_quantize(tv))
    else:
        tmp=_project_append_kv(k,v,pos,kp,kt,vt,kd,vd,kh,vh,keys,values,tcl.f8_e4)
    a,b,c,d=_make_query_parts(q,pos,packed,qg,rg)
    return a,b,c,d

