from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.kernels.common.tensor import broadcast_to,typecast

from furiosa.kernels.common.math import binary_div

from furiosa.kernels.common.contract import einsum_dpe_typed

from fastg import aligned_packed_with_ages,_limit,_attention_scores

from paged_attention import _aged_scores,_merge_attention_tile

@tcl.kernel
def terminal(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[E,W,R],rows:i32[T],ids:i32[Pages],ages:i32[S],
        k:KVType[N,A,H,D],v:KVType[N,A,H,D],m:f32[H,G],z:f32[H,G],num:f32[H,G,D],
        KVType:tcl.ElementType)->bf16[H,G,D]:
    key0:KVType[Pages,A,H,D]=tcl.gather(k,ids,N)
    value0:KVType[Pages,A,H,D]=tcl.gather(v,ids,N)
    key:KVType[S,H,D]=tcl.reshape(key0)
    value:KVType[S,H,D]=tcl.reshape(value0)
    mx,total,weighted=aligned_packed_with_ages(q,r,bank,ages,key,value,m,z,num,KVType,True)
    denom:f32[H,G,D]=broadcast_to(total,[H,G,D])
    return binary_div(weighted,denom,output_type=tcl.bf16)

@tcl.kernel
def joined(q:bf16[H,G,D],r:bf16[H,G,R],bank:bf16[E,W,R],rows:i32[T],ids:i32[Pages],ages:i32[U],
        k:KVType[N,A,H,D],v:KVType[N,A,H,D],m:f32[H,G],z:f32[H,G],num:f32[H,G,D],
        KVType:tcl.ElementType,mask:tcl.constexpr[bool])->bf16[H,G,D]:
    S=tcl.Axis(Pages.size*A.size)
    Old=tcl.Axis(S.size-U.size)
    Lines=tcl.Axis(U.size.div_exact(W.size))
    C=tcl.Axis(2)
    J=tcl.Axis(H.size.div_exact(2))
    key0:KVType[Pages,A,H,D]=tcl.gather(k,ids,N)
    value0:KVType[Pages,A,H,D]=tcl.gather(v,ids,N)
    key:KVType[S,C,J,D]=tcl.reshape(key0)
    value:KVType[S,H,D]=tcl.reshape(value0)
    wide:bf16[S,C,J,D]=typecast(key,tcl.bf16)
    val:bf16[S,H,D]=typecast(value,tcl.bf16)
    splitq:bf16[C,J,G,D]=tcl.reshape(q)
    hint=tcl.context(layout={tcl.Cluster:C})
    split:f32[C,J,G,S]=einsum_dpe_typed(splitq,wide,[C,J,G,S],tcl.f32,compiler_hints=hint)
    dots:f32[H,G,S]=tcl.reshape(split)
    mat:i32[Lines,W]=tcl.reshape(ages)
    lead:i32[Lines]=tcl.slice(mat,W,0)
    index:i32[Lines]=_limit(lead,E.size-1)
    tmp:bf16[Lines,W,R]=tcl.gather(bank,index,E)
    profile:bf16[U,R]=tcl.reshape(tmp)
    bias=einsum_dpe_typed(r,profile,[H,G,U],tcl.bf16)
    if mask:
        blank:bf16[H,G,Old]=tcl.full(0.)
        first:i32[Old]=tcl.full(1024)
        offsets:i32[S]=tcl.concat([first,ages],output_axis_at=(S,0))
        rel:bf16[H,G,S]=tcl.concat([blank,bias],output_axis_at=(S,2))
        scores:f32[H,G,S]=_attention_scores(dots,rel,offsets)
    else:
        early:f32[H,G,Old]=tcl.slice(dots,S,0,output_axis=Old)
        late:f32[H,G,U]=tcl.slice(dots,S,Old.size,output_axis=U)
        pre:f32[H,G,Old]=_aged_scores(early)
        post:f32[H,G,U]=_attention_scores(late,bias,ages)
        scores:f32[H,G,S]=tcl.concat([pre,post],output_axis_at=(S,2))
    mx,total,weighted=_merge_attention_tile(scores,val,m,z,num,True)
    denom:f32[H,G,D]=broadcast_to(total,[H,G,D])
    return binary_div(weighted,denom,output_type=tcl.bf16)

