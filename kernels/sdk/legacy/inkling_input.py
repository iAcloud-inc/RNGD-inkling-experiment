"""Embedding and layer-0 input normalization for the Inkling text decoder."""

# ruff: noqa: F821
# TCL binds the axes declared in the kernel annotations.
from __future__ import annotations

import furiosa.tcl as tcl

HIDDEN_SIZE = 2304
EMBEDDING_ROWS = 201024
VOCAB_SIZE = 200058
RMS_NORM_EPS = 1e-6
_RMS_GROUP_WIDTH = 16


@tcl.tensor_operation
def _sum_group_squares(grouped, inner_axis):
    square = tcl.operation.mulf(grouped, grouped)
    return tcl.operation.reduce(square, axes=[inner_axis], op=tcl.Addf)


@tcl.tensor_operation
def _reciprocal_rms(group_sums, outer_axis):
    sum_squares = tcl.operation.reduce(group_sums, axes=[outer_axis], op=tcl.Addf)
    mean_square = tcl.operation.divf(sum_squares, float(HIDDEN_SIZE))
    stddev = tcl.operation.sqrt(tcl.operation.addf(mean_square, RMS_NORM_EPS))
    return tcl.operation.divf(1.0, stddev)


@tcl.tensor_operation
def _apply_rms_norm(row, weight, reciprocal_stddev):
    normalized = tcl.operation.mulf(row, reciprocal_stddev)
    weighted = tcl.operation.mulf(normalized, weight)
    return tcl.commit.typecast(weighted, tcl.bf16)


@tcl.kernel
def _row_inverse_rms(row: tcl.bf16[T, D]) -> tcl.f32[T]:
    Inner = tcl.Axis(_RMS_GROUP_WIDTH)
    Outer = tcl.Axis(D.size // Inner.size)
    grouped: tcl.bf16[T, Outer, Inner] = tcl.reshape(row)
    group_sums: tcl.f32[T, Outer] = _sum_group_squares(grouped, Inner)
    reciprocal_stddev: tcl.f32[T] = _reciprocal_rms(group_sums, Outer)
    return reciprocal_stddev


@tcl.kernel
def _grouped_rms_norm(row: tcl.bf16[T, D], weight: tcl.bf16[D]) -> tcl.bf16[T, D]:
    reciprocal_stddev: tcl.f32[T] = _row_inverse_rms(row)
    result: tcl.bf16[T, D] = _apply_rms_norm(row, weight, reciprocal_stddev)
    return result


@tcl.kernel
def prepare_inkling_input(
    rows: tcl.bf16[T, D], embed_norm_weight: tcl.bf16[D],
) -> (tcl.bf16[T, D], tcl.f32[T]):
    """Prepare a contiguous tile of the residual table and its layer-0 inverse RMS."""
    tcl.static_assert(D.size == HIDDEN_SIZE)
    residual: tcl.bf16[T, D] = _grouped_rms_norm(rows, embed_norm_weight)
    inverse: tcl.f32[T] = _row_inverse_rms(residual)
    return residual, inverse


@tcl.tensor_operation
def _page_number(ids):
    return tcl.operation.shr_arith(ids, 6)


@tcl.tensor_operation
def _lane_offset(ids):
    return tcl.operation.bit_andi(ids, 63)


@tcl.tensor_operation
def _lane_diff(offset, lanes):
    return tcl.operation.subi(offset, lanes)


@tcl.tensor_operation
def _select_inverse(diff, rows):
    return tcl.operation.where(diff == 0, rows, 0.0)


@tcl.tensor_operation
def _select_max(rows, axis):
    return tcl.operation.reduce(rows, axes=[axis], op=tcl.Maxf)


@tcl.kernel
def inkling_input_lookup(
    token_ids: tcl.i32[T],
    residual_table: tcl.bf16[V, D],
    inverse_table: tcl.f32[Page, Lane],
    attn_norm_weight: tcl.bf16[D],
) -> (tcl.bf16[T, D], tcl.bf16[T, D]):
    """Return the layer-0 residual and shared Q/K/V input for in-bounds token IDs."""
    tcl.static_assert(V.size == EMBEDDING_ROWS)
    tcl.static_assert(D.size == HIDDEN_SIZE)
    residual: tcl.bf16[T, D] = tcl.gather(residual_table, token_ids, V)
    tcl.static_assert(Lane.size == 64)
    tcl.static_assert(Page.size * Lane.size == V.size)
    page_ids: tcl.i32[T] = _page_number(token_ids)
    rows: tcl.f32[T, Lane] = tcl.gather(inverse_table, page_ids, Page)
    lanes: tcl.i32[Lane] = tcl.arange(Lane)
    offset: tcl.i32[T] = _lane_offset(token_ids)
    diff: tcl.i32[T, Lane] = _lane_diff(offset, lanes)
    masked: tcl.f32[T, Lane] = _select_inverse(diff, rows)
    inverse: tcl.f32[T] = _select_max(masked, Lane)
    qkv: tcl.bf16[T, D] = _apply_rms_norm(residual, attn_norm_weight, inverse)
    return residual, qkv
