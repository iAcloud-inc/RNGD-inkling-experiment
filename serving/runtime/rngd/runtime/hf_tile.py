from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.kernels.common.contract import einsum_dpe_typed
from furiosa.kernels.common.softmax import softmax_with_sink_exp_sink,softmax_with_sink_normalize
from furiosa.kernels.common.tensor import broadcast_to,typecast
from device_attention import _ages,_relative_indices,_scale_logits,_mask_logits

@tcl.kernel
def hf_tile(q:bf16[B,H,G,D],rel:bf16[B,H,G,R],sink:bf16[B,H,G],bank:bf16[E,R],
            positions:i32[B],ids:i32[P],keys:KVType[N,A,H,D],values:KVType[N,A,H,D],
            KVType:tcl.ElementType,single:tcl.constexpr[bool])->bf16[B,H,G,D]:
    S=tcl.Axis(P.size*A.size)
    k_bytes:KVType[P,A,H,D]=tcl.gather(keys,ids,N)
    v_bytes:KVType[P,A,H,D]=tcl.gather(values,ids,N)
    k:bf16[S,H,D]=tcl.reshape(typecast(k_bytes,tcl.bf16))
    v:bf16[S,H,D]=tcl.reshape(typecast(v_bytes,tcl.bf16))
    scores:bf16[B,H,G,S]=einsum_dpe_typed(q,k,[B,H,G,S],tcl.bf16)
    offsets:i32[S]=tcl.arange(S)
    if single:
        pos:tcl.Tensor[tcl.i32,[]]=tcl.reshape(positions)
        ages:i32[S]=_ages(pos,offsets)
        indices:i32[S]=_relative_indices(ages,False,0)
        rrows:bf16[S,R]=tcl.gather(bank,indices,E)
        bias=einsum_dpe_typed(rel,rrows,[B,H,G,S],tcl.bf16)
    else:
        ages:i32[B,S]=_ages(positions,offsets)
        indices:i32[B,S]=_relative_indices(ages,False,0)
        rrows:bf16[B,S,R]=tcl.gather(bank,indices,E)
        bias=einsum_dpe_typed(rel,rrows,[B,H,G,S],tcl.bf16)
    scaled:bf16[B,H,G,S]=_scale_logits(scores)
    with_bias:bf16[B,H,G,S]=_mask_logits(scaled,bias,ages)
    masked:f32[B,H,G,S]=typecast(with_bias,tcl.f32)
    es:f32[B,H,G]=softmax_with_sink_exp_sink(masked,sink,[S])
    prob:bf16[B,H,G,S]=softmax_with_sink_normalize(masked,sink,es,[S])
    return einsum_dpe_typed(prob,v,[B,H,G,D],tcl.bf16)
