from __future__ import annotations
import furiosa.tcl as tcl
from furiosa.kernels.common.tensor import broadcast_to
from causal_sliding import _relative_slot, _valid_future, _offset, _pick_index
from device_attention import _ages

@tcl.kernel
def row_banks(
    positions:i32[B], keys:bf16[S,H,D], values:bf16[S,H,D],
    old_keys:bf16[B,H,D], old_values:bf16[B,H,D], mask:tcl.constexpr[int],
) -> (bf16[B,S,H,D],bf16[B,S,H,D]):
    Aug=tcl.Axis(S.size+B.size)
    slots:i32[S]=tcl.arange(S)
    first:tcl.Tensor[tcl.i32,[]]=tcl.slice(positions,B,0)
    relative:i32[S]=_relative_slot(slots,first,mask)
    offsets:i32[B]=_ages(positions,first)
    future:i32[S]=_valid_future(relative,B.size)
    replaced:i32[S]=_offset(relative,S.size)
    replacement:i32[B,S]=broadcast_to(replaced,[B,S])
    current:i32[B,S]=broadcast_to(slots,[B,S])
    row:i32[B,S]=broadcast_to(offsets,[B,S])
    offset:i32[B,S]=broadcast_to(future,[B,S])
    delta:i32[B,S]=_ages(offset,row)
    ids:i32[B,S]=_pick_index(delta,replacement,current)
    source_k:bf16[Aug,H,D]=tcl.concat([keys,old_keys],output_axis_at=(Aug,0))
    source_v:bf16[Aug,H,D]=tcl.concat([values,old_values],output_axis_at=(Aug,0))
    causal_k:bf16[B,S,H,D]=tcl.gather(source_k,ids,Aug)
    causal_v:bf16[B,S,H,D]=tcl.gather(source_v,ids,Aug)
    return causal_k,causal_v
