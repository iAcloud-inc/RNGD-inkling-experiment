from __future__ import annotations
import furiosa.tcl as tcl
from batch_grid_wide import grid_limit, _transpose, project_grid_independent, typecast, table_lookup, ordered_expert_sum
@tcl.kernel
def grid_w2_raw(
    activation: f8_e4[T,K,G,B], activation_scale: f8_e4[T,K,G], maximum: f32[T,K],
    order: i32[N], count: tcl.Tensor[tcl.i32, []], forward: i32[T,K], reverse: i32[N,T],
    packed: u8[E,R,G,P], scales: f8_e4[E,R,G], w_amax: f32[E], reciprocal: f32[E],
    J: tcl.Axis, paired_lut: tcl.constexpr[bool],
) -> bf16[T,R]:
    Chunks = tcl.Axis(N.size.div_exact(J.size))
    InputSlots = tcl.Axis(T.size * K.size)
    Gather = tcl.Axis(T.size * N.size)
    groups: i32[Chunks,J] = tcl.reshape(order)
    reverse_pairs: i32[Chunks,J,T] = tcl.reshape(reverse)
    selection: i32[Chunks,T,J] = _transpose(reverse_pairs, [Chunks,T,J])
    data: f8_e4[InputSlots,G,B] = tcl.reshape(activation)
    compact: f8_e4[InputSlots,G] = tcl.reshape(activation_scale)
    maxima: f32[InputSlots] = tcl.reshape(maximum)
    all_act: f8_e4[Chunks,T,J,G,B] = tcl.gather(data, selection, InputSlots)
    all_scale: f8_e4[Chunks,T,J,G] = tcl.gather(compact, selection, InputSlots)
    lookup: i16[Chunks,T,J] = typecast(selection, tcl.i16)
    all_amax: f32[Chunks,T,J] = table_lookup(lookup, maxima)
    result: tcl.MutTensor[bf16, [Chunks,J,T,R]] = tcl.scratchpad()
    limit = grid_limit(count, J)
    for index in tcl.range(0, limit):
        ids = tcl.index_read(groups, index, axis=Chunks)
        unit_act = tcl.index_read(all_act, index, axis=Chunks)
        unit_scale = tcl.index_read(all_scale, index, axis=Chunks)
        unit_amax = tcl.index_read(all_amax, index, axis=Chunks)
        pair = project_grid_independent(
            unit_act, unit_scale, unit_amax, ids, packed, scales, w_amax, reciprocal, paired_lut, False,False,
        )
        slotted: bf16[J,T,R] = _transpose(pair, [J,T,R])
        tcl.index_write(result, index, slotted, axis=Chunks)
    flat: bf16[Gather,R] = tcl.reshape(result)
    slots: bf16[T,K,R] = tcl.gather(flat, forward, Gather)
    return ordered_expert_sum(slots)


