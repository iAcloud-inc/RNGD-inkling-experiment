from __future__ import annotations

import furiosa.tcl as tcl

from quant_split import finish_quant, prepare_amax, prepare_exact_scale
from quant_table import prepare_table_quant


@tcl.kernel
def prepare_table_quant_tiled(x: bf16[T,D], G: tcl.Axis, B: tcl.Axis, Tile: tcl.Axis) -> (
    f32[T,G], f32[T,G], f32[T,G], f32[T,G], f32[T],
):
    Chunks = tcl.Axis(T.size.div_exact(Tile.size))
    inputs: bf16[Chunks,Tile,D] = tcl.reshape(x)
    scale4: tcl.MutTensor[tcl.f32, [Chunks,Tile,G]] = tcl.scratchpad()
    inverse4: tcl.MutTensor[tcl.f32, [Chunks,Tile,G]] = tcl.scratchpad()
    scale6: tcl.MutTensor[tcl.f32, [Chunks,Tile,G]] = tcl.scratchpad()
    inverse6: tcl.MutTensor[tcl.f32, [Chunks,Tile,G]] = tcl.scratchpad()
    maxima: tcl.MutTensor[tcl.f32, [Chunks,Tile]] = tcl.scratchpad()
    for chunk in tcl.range(0, Chunks.size):
        part = tcl.index_read(inputs, chunk, axis=Chunks)
        s4, i4, s6, i6, maximum = prepare_table_quant(part, G, B)
        tcl.index_write(scale4, chunk, s4, axis=Chunks)
        tcl.index_write(inverse4, chunk, i4, axis=Chunks)
        tcl.index_write(scale6, chunk, s6, axis=Chunks)
        tcl.index_write(inverse6, chunk, i6, axis=Chunks)
        tcl.index_write(maxima, chunk, maximum, axis=Chunks)
    flat_scale4: f32[T,G] = tcl.reshape(scale4)
    flat_inverse4: f32[T,G] = tcl.reshape(inverse4)
    flat_scale6: f32[T,G] = tcl.reshape(scale6)
    flat_inverse6: f32[T,G] = tcl.reshape(inverse6)
    flat_max: f32[T] = tcl.reshape(maxima)
    return flat_scale4, flat_inverse4, flat_scale6, flat_inverse6, flat_max


@tcl.kernel
def prepare_amax_tiled(x: bf16[T,D], G: tcl.Axis, B: tcl.Axis, Tile: tcl.Axis) -> (f32[T,G], f32[T], f32[T]):
    Chunks = tcl.Axis(T.size.div_exact(Tile.size))
    inputs: bf16[Chunks,Tile,D] = tcl.reshape(x)
    blocks: tcl.MutTensor[tcl.f32, [Chunks,Tile,G]] = tcl.scratchpad()
    maxima: tcl.MutTensor[tcl.f32, [Chunks,Tile]] = tcl.scratchpad()
    encoders: tcl.MutTensor[tcl.f32, [Chunks,Tile]] = tcl.scratchpad()
    for chunk in tcl.range(0, Chunks.size):
        part = tcl.index_read(inputs, chunk, axis=Chunks)
        block, maximum, encoder = prepare_amax(part, G, B)
        tcl.index_write(blocks, chunk, block, axis=Chunks)
        tcl.index_write(maxima, chunk, maximum, axis=Chunks)
        tcl.index_write(encoders, chunk, encoder, axis=Chunks)
    flat_block: f32[T,G] = tcl.reshape(blocks)
    flat_max: f32[T] = tcl.reshape(maxima)
    flat_encoder: f32[T] = tcl.reshape(encoders)
    return flat_block, flat_max, flat_encoder


@tcl.kernel
def prepare_exact_scale_tiled(
    block_max: f32[T,G], row_max: f32[T], encoder: f32[T], Tile: tcl.Axis, inv: tcl.constexpr[float],
) -> (f32[T,G], f32[T,G]):
    Chunks = tcl.Axis(T.size.div_exact(Tile.size))
    blocks: f32[Chunks,Tile,G] = tcl.reshape(block_max)
    maxima: f32[Chunks,Tile] = tcl.reshape(row_max)
    encoders: f32[Chunks,Tile] = tcl.reshape(encoder)
    scales: tcl.MutTensor[tcl.f32, [Chunks,Tile,G]] = tcl.scratchpad()
    inverses: tcl.MutTensor[tcl.f32, [Chunks,Tile,G]] = tcl.scratchpad()
    for chunk in tcl.range(0, Chunks.size):
        block = tcl.index_read(blocks, chunk, axis=Chunks)
        maximum = tcl.index_read(maxima, chunk, axis=Chunks)
        unit = tcl.index_read(encoders, chunk, axis=Chunks)
        scale, inverse = prepare_exact_scale(block, maximum, unit, inv)
        tcl.index_write(scales, chunk, scale, axis=Chunks)
        tcl.index_write(inverses, chunk, inverse, axis=Chunks)
    flat_scale: f32[T,G] = tcl.reshape(scales)
    flat_inverse: f32[T,G] = tcl.reshape(inverses)
    return flat_scale, flat_inverse


@tcl.kernel
def finish_quant_tiled(
    x: bf16[T,D], scale4: f32[T,G], inv4: f32[T,G], scale6: f32[T,G], inv6: f32[T,G],
    row_max: f32[T], B: tcl.Axis, Tile: tcl.Axis,
) -> (f8_e4[T,G,B], f8_e4[T,G]):
    Chunks = tcl.Axis(T.size.div_exact(Tile.size))
    inputs: bf16[Chunks,Tile,D] = tcl.reshape(x)
    scales4: f32[Chunks,Tile,G] = tcl.reshape(scale4)
    inverses4: f32[Chunks,Tile,G] = tcl.reshape(inv4)
    scales6: f32[Chunks,Tile,G] = tcl.reshape(scale6)
    inverses6: f32[Chunks,Tile,G] = tcl.reshape(inv6)
    maxima: f32[Chunks,Tile] = tcl.reshape(row_max)
    codes: tcl.MutTensor[tcl.f8_e4, [Chunks,Tile,G,B]] = tcl.scratchpad()
    scales: tcl.MutTensor[tcl.f8_e4, [Chunks,Tile,G]] = tcl.scratchpad()
    for chunk in tcl.range(0, Chunks.size):
        part = tcl.index_read(inputs, chunk, axis=Chunks)
        s4 = tcl.index_read(scales4, chunk, axis=Chunks)
        i4 = tcl.index_read(inverses4, chunk, axis=Chunks)
        s6 = tcl.index_read(scales6, chunk, axis=Chunks)
        i6 = tcl.index_read(inverses6, chunk, axis=Chunks)
        maximum = tcl.index_read(maxima, chunk, axis=Chunks)
        code, scale = finish_quant(part, s4, i4, s6, i6, maximum, B)
        tcl.index_write(codes, chunk, code, axis=Chunks)
        tcl.index_write(scales, chunk, scale, axis=Chunks)
    flat_codes: f8_e4[T,G,B] = tcl.reshape(codes)
    flat_scales: f8_e4[T,G] = tcl.reshape(scales)
    return flat_codes, flat_scales
