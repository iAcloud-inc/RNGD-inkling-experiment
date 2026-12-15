from __future__ import annotations
import furiosa.tcl as tcl
from device_attention import _ages,_relative_indices,_attention_scores
from furiosa.kernels.common.tensor import typecast,broadcast_to
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.math import binary_div,binary_add,elementwise_exp_diff,elementwise_max,reduce_sum,reduce_max

@tcl.kernel
def compact_gqa(q:bf16[B,H,G,D],rel:bf16[B,H,G,R],sink:bf16[B,H,G],bank:bf16[E,R],pos:i32[B],
                ids:i32[B,P],keys:KVType[N,A,H,D],values:KVType[N,A,H,D],KVType:tcl.ElementType)->bf16[B,H,G,D]:
    S=tcl.Axis(P.size*A.size)
    selected_k:KVType[B,P,A,H,D]=tcl.gather(keys,ids,N)
    selected_v:KVType[B,P,A,H,D]=tcl.gather(values,ids,N)
    k:bf16[B,S,H,D]=tcl.reshape(typecast(selected_k,tcl.bf16))
    v:bf16[B,S,H,D]=tcl.reshape(typecast(selected_v,tcl.bf16))
    indices:i32[S]=tcl.arange(S)
    ages:i32[B,S]=_ages(pos,indices)
    bias_ids:i32[B,S]=_relative_indices(ages,False,0)
    profiles:bf16[B,S,R]=tcl.gather(bank,bias_ids,E)
    scores:f32[B,H,G,S]=einsum_dpe_typed(q,k,[B,H,G,S],tcl.f32)
    bias:bf16[B,H,G,S]=einsum_dpe_typed(rel,profiles,[B,H,G,S],tcl.bf16)
    masked:f32[B,H,G,S]=_attention_scores(scores,bias,ages)
    mx:f32[B,H,G]=reduce_max(masked,[S],output_type=tcl.f32)
    sink32:f32[B,H,G]=typecast(sink,tcl.f32)
    best:f32[B,H,G]=elementwise_max(mx,sink32,output_type=tcl.f32)
    decay:f32[B,H,G]=elementwise_exp_diff(sink32,best,output_type=tcl.f32)
    exp:f32[B,H,G,S]=elementwise_exp_diff(masked,best,output_type=tcl.f32)
    z:f32[B,H,G]=reduce_sum(exp,[S],output_type=tcl.f32)
    total:f32[B,H,G]=binary_add(z,decay)
    p:bf16[B,H,G,S]=typecast(exp,tcl.bf16)
    num:f32[B,H,G,D]=einsum_dpe_typed(p,v,[B,H,G,D],tcl.f32)
    den:f32[B,H,G,D]=broadcast_to(total,[B,H,G,D])
    return binary_div(num,den,output_type=tcl.bf16)
