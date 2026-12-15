from __future__ import annotations

import furiosa.tcl as tcl

from paged_attention import chunk_stop,broadcast_to,typecast,binary_div

from fastg import aligned_tile

@tcl.kernel
def matched(
    q: bf16[H, G, D], relative: bf16[H, G, R], sink: bf16[H, G], relative_bank: bf16[E, W, R],
    position: i32[T], page_table: i32[C, P], chunk_origins: i32[C],
    k_cache: KVType[N, A, H, D], v_cache: KVType[N, A, H, D], KVType: tcl.ElementType,
    chunk_size: tcl.constexpr[int], chunk_count: tcl.constexpr[int], split_heads: tcl.constexpr[bool] = False,
) -> bf16[H, G, D]:
    tcl.static_assert(T.size == 1)
    tcl.static_assert(C.size == chunk_count)
    tcl.static_assert(P.size * A.size == chunk_size)
    pos: tcl.Tensor[tcl.i32, []] = tcl.reshape(position)
    stop: tcl.Tensor[tcl.i32, []] = chunk_stop(pos,chunk_size)
    m: tcl.MutTensor[tcl.f32, [H, G]] = typecast(sink, tcl.f32)
    z: tcl.MutTensor[tcl.f32, [H, G]] = tcl.full(1.0)
    numerator: tcl.MutTensor[tcl.f32, [H, G, D]] = tcl.full(0.0)
    for i in tcl.range(0, stop):
        pages = tcl.index_read(page_table, i, axis=C)
        origin = tcl.index_read(chunk_origins, i, axis=C)
        new_max, new_z, updated = aligned_tile(q, relative, relative_bank, pos, origin, pages, k_cache, v_cache,
                                              m, z, numerator, KVType, split_heads)
        m.copy_(new_max)
        z.copy_(new_z)
        numerator.copy_(updated)
    denominator: f32[H, G, D] = broadcast_to(z, [H, G, D])
    return binary_div(numerator, denominator, output_type=tcl.bf16)

