from __future__ import annotations

import furiosa.tcl as tcl

from decoder_state import binary_mul, reduce_sum, softmax, normalize_completed

@tcl.kernel
def manycross(completed:f32[B,D],last:f32[B,D],query:f32[Layers,Four,D])->f32[Layers,B,Four,D]:
    N=tcl.Axis(2)
    states:f32[B,N,D]=tcl.concat([completed,last],output_axis_at=(N,1))
    pairs:f32[Layers,B,Four,N,D]=binary_mul(states,query,target_axes=[Layers,B,Four,N,D])
    scores:f32[Layers,B,Four,N]=reduce_sum(pairs,[D])
    weights:f32[Layers,B,Four,N]=softmax(scores,[N])
    values:f32[Layers,B,Four,N,D]=binary_mul(states,weights,target_axes=[Layers,B,Four,N,D])
    result:f32[Layers,B,Four,D]=reduce_sum(values,[N])
    return result

@tcl.kernel
def normcross(completed:f32[B,D],last:bf16[B,D],query:f32[Layers,Four,D])->f32[Layers,B,Four,D]:
    norm=normalize_completed(last)
    return manycross(completed,norm,query)

