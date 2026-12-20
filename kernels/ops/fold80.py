"""B2/B4 store-path MoE fused with the post-MLP fold: one task per visit instead of two (expert, then fixed_mlp_output).

fixbfpfold (B2): fixbfp already returns the ordered expert sum [T,R]; fixed_post_mlp follows in the same kernel.
fixbpfoldr (B4): fixbp body, ordered_expert_sum and fixed_post_mlp. The router scores and ids are extra outputs.
Without them the compiler lowers the router normalization differently inside the larger kernel, and about 9% of
calls differ from fixbp_4_std + folded_post in a few summed elements. With them the output and the history are
bit-identical to the two-task path. Callers use output 0.
"""
from __future__ import annotations
import furiosa.tcl as tcl
from correctop import fixbfp,upreduce,dnreduce
from fastm import batch_middle,typecast
from route import original
from decoder_state import fixed_post_mlp
from inkling_kernels.inkling_router import ordered_expert_sum


@tcl.kernel
def fixbfpfold(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         residual:f32[T,R],history:tcl.MutTensor[tcl.bf16,[T,H,R]],weight:f32[R,C],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->bf16[T,R]:
    out:bf16[T,R]=fixbfp(x,gate,bias,w,gain,w2,gain2,K,B,F)
    return fixed_post_mlp(residual,out,history,weight)


@tcl.kernel
def fixbpfoldr(x:bf16[T,D],gate:bf16[Chunks,E,U],bias:f32[E],
         w:f8_e4[E,R,G,B],gain:f32[E],w2:f8_e4[E,R,L,B],gain2:f32[E],
         residual:f32[T,R],history:tcl.MutTensor[tcl.bf16,[T,H,R]],weight:f32[R,C],
         K:tcl.Axis,B:tcl.Axis,F:tcl.Axis)->(bf16[T,R],f32[T,K],i16[T,K]):
    scores,route=original(x,gate,bias,K)
    ids:i32[T,K]=typecast(route,tcl.i32)
    act:bf16[T,G,B]=tcl.reshape(x)
    upper:bf16[T,K,R]=upreduce(act,ids,w,gain,1)
    m:bf16[T,K,F]=batch_middle(upper,scores,F)
    mid:bf16[T,K,L,B]=tcl.reshape(m)
    out:bf16[T,K,R]=dnreduce(mid,ids,w2,gain2,1)
    summed:bf16[T,R]=ordered_expert_sum(out)
    return fixed_post_mlp(residual,summed,history,weight),scores,route
