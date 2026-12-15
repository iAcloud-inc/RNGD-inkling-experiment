from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.tcl import bf16, boolean, f32, i32

from furiosa.kernels.common.math import binary_div, binary_mul, reduce_max, reduce_sum_i32
from furiosa.kernels.common.ops import add_i32, positive_mask, reduce_min_i32, subf, subi_sat
from furiosa.kernels.common.ops.selection import select_lt, where_eq, where_gt, where_le, where_lt, where_ne
from furiosa.kernels.common.softmax import softmax
from furiosa.kernels.common.tensor import typecast

_BF16_LOGIT_KEY_BITS = 16
_GREEDY_SAMPLING_THRESHOLD = 1e-5






_ROW_EOS_LIMIT_MAX_LOGIT_BYTES = 20 * 1024 * 1024
_ROW_EOS_SPILL_MIN_LOGIT_BYTES = 14 * 1024 * 1024
_ROW_EOS_SPILL_MIN_VOCAB_SIZE = 150 * 1024
_ROW_EOS_SPILL_MAX_VOCAB_SIZE = 256 * 1024


def parse_eos_token_ids(eos_token_ids: str) -> tuple[int, ...]:
    """Decode the EOS constexpr encoding: decimal ids joined by ``,``.

    ``tcl.constexpr`` carries scalars only, so the EOS set travels as a string.
    Builders must emit it in ascending order with duplicates removed, because
    the encoded text is part of the kernel's specialization identity -- two
    spellings of the same set would compile and cache as two distinct kernels.
    """
    assert eos_token_ids, 'eos_token_ids must name at least one token'
    ids = tuple(int(token_id) for token_id in eos_token_ids.split(','))
    assert ids == tuple(sorted(set(ids))), f'eos_token_ids must be ascending and unique but was {eos_token_ids!r}'
    return ids







@tcl.tensor_operation
def _remaining_i32(consumed, required):
    return tcl.operation.subi_sat(required, consumed)


@tcl.tensor_operation
def _apply_structured_mask(logits, mask):
    return tcl.operation.where(mask != 0, logits, float('-inf'))


@tcl.tensor_operation
def _apply_repetition_penalty(logits, factor):
    logits_f32 = tcl.fetch.typecast(logits, tcl.f32)
    positive = tcl.operation.divf(logits, factor)
    negative = tcl.operation.mulf(factor, logits)
    return tcl.operation.where(logits_f32 < 0.0, negative, positive)


@tcl.tensor_operation
def _eos_index_mask(indices, eos_token_ids: tcl.constexpr[str]):
    """Build one reusable vocabulary mask for all configured EOS ids."""
    eos_ids = parse_eos_token_ids(eos_token_ids)
    mask = tcl.operation.where(indices == eos_ids[0], 1, 0)
    for eos_token_id in eos_ids[1:]:
        mask = tcl.operation.where(indices == eos_token_id, 1, mask)
    return mask


@tcl.tensor_operation
def _mask_eos(logits, eos_mask):
    return tcl.operation.where(eos_mask != 0, float('-inf'), logits)


@tcl.tensor_operation
def _select_min_length_logits(eos_masked, logits, apply_flag):
    return tcl.operation.where(apply_flag != 0, eos_masked, logits)


@tcl.tensor_operation
def _apply_min_length(logits, eos_mask, eos_limit):
    masked_logits = tcl.operation.minf(logits, eos_limit)
    return tcl.operation.where(eos_mask != 0, masked_logits, logits)


@tcl.tensor_operation
def _mask_logits_below_min_p(logits, prob_minus_threshold):
    return tcl.operation.where(prob_minus_threshold < 0.0, float('-inf'), logits)





@tcl.tensor_operation
def _extract_bf16_logit_bits(logits):
    return tcl.operation.bit_andf(logits, 0xFFFF0000)


@tcl.tensor_operation
def _encode_bf16_sort_key(raw_bits):
    high_bits = tcl.operation.shr_logical(raw_bits, 16)
    positive_key = tcl.operation.bit_ori(high_bits, 0x8000)
    negative_key = tcl.operation.bit_xori(high_bits, 0xFFFF)
    return tcl.operation.where(raw_bits >= 0, positive_key, negative_key)


@tcl.tensor_operation
def _shift_right_one_i32(value):
    return tcl.operation.shr_logical(value, 1)


@tcl.tensor_operation
def _select_when_nonnegative(condition, true_value, false_value):
    return tcl.operation.where(condition >= 0, true_value, false_value)


@tcl.tensor_operation
def _count_nonnegative(diff, axes):
    kept = tcl.operation.where(diff >= 0, 1, 0)
    return tcl.operation.reduce(kept, axes=axes, op=tcl.Addi)


@tcl.tensor_operation
def _nonnegative_mask(diff):
    return tcl.operation.where(diff >= 0, 1, 0)


@tcl.tensor_operation
def _zero_mask(diff):
    return tcl.operation.where(diff == 0, 1, 0)


@tcl.tensor_operation
def _probability_to_fixed(prob):
    prob_f32 = tcl.fetch.typecast(prob, tcl.f32)


    return tcl.operation.to_fxp(prob_f32, 1)


@tcl.tensor_operation
def _mask_fixed_probability(prob_scaled, mask):
    return tcl.operation.muli(prob_scaled, mask)


@tcl.tensor_operation
def _cumsum(values, axes):
    return tcl.operation.cumsum(values, axes=axes)


@tcl.tensor_operation
def _mask_logits_below_threshold(logits, diff):
    logits_f32 = tcl.fetch.typecast(logits, tcl.f32)
    masked = tcl.operation.where(diff >= 0, logits_f32, float('-inf'))
    return tcl.commit.typecast(masked, tcl.bf16)


@tcl.tensor_operation
def _mask_logits_by_keep_mask(logits, keep):
    logits_f32 = tcl.fetch.typecast(logits, tcl.f32)
    masked = tcl.operation.where(keep != 0, logits_f32, float('-inf'))
    return tcl.commit.typecast(masked, tcl.bf16)


@tcl.tensor_operation
def _transfer_inf_mask(logits, filtered_logits):
    return tcl.operation.where(filtered_logits > float('-inf'), logits, float('-inf'))


@tcl.tensor_operation
def _logical_or_masks(lhs, rhs):
    return tcl.operation.where(lhs != 0, 1, rhs)


@tcl.tensor_operation
def _top_p_keep_all_mask(top_p):
    return tcl.operation.where(top_p >= 1.0, 1, 0)


@tcl.kernel
def _top_k_filter(
    logits: bf16[T_o, T_i, V_padded],
    top_k: i32[T_o, T_i],
) -> bf16[T_o, T_i, V_padded]:
    reduction_hints = (
        None if int(T_i.size) == 2 else tcl.compiler_hints(population_mode=['base', 'from_input(0)', 'from_output'])
    )
    One = tcl.Axis(1)
    effective_top_k: i32[T_o, T_i] = where_le(top_k, 0, V_padded.size, top_k)
    raw_bits: f32[T_o, T_i, V_padded] = _extract_bf16_logit_bits(logits)
    raw_bits_i32: i32[T_o, T_i, V_padded] = tcl.transmute(raw_bits)
    order_key: i32[T_o, T_i, V_padded] = _encode_bf16_sort_key(raw_bits_i32)

    threshold: tcl.MutTensor[i32, [T_o, T_i]] = tcl.full(0)
    initial_bit: i32[One] = tcl.vector([1 << (_BF16_LOGIT_KEY_BITS - 1)])
    search_bit: tcl.MutTensor[i32, []] = tcl.reshape(initial_bit)
    for _bit in tcl.range(0, _BF16_LOGIT_KEY_BITS):
        candidate: i32[T_o, T_i] = add_i32(threshold, search_bit)
        candidate_diff: i32[T_o, T_i, V_padded] = subi_sat(order_key, candidate)
        local_diff: i32[T_o, T_i, V_padded] = tcl.experimental.fuse(candidate_diff)
        kept_count: i32[T_o, T_i] = _count_nonnegative(local_diff, [V_padded], compiler_hints=reduction_hints)
        over_top_k: i32[T_o, T_i] = subi_sat(kept_count, effective_top_k)
        threshold_update: i32[T_o, T_i] = _select_when_nonnegative(over_top_k, candidate, threshold)
        search_bit_update: tcl.Tensor[i32, []] = _shift_right_one_i32(search_bit)
        threshold.copy_(threshold_update)
        search_bit.copy_(search_bit_update)

    threshold_diff: i32[T_o, T_i, V_padded] = subi_sat(order_key, threshold)
    return _mask_logits_below_threshold(logits, threshold_diff)


@tcl.kernel
def _top_p_filter(
    logits: bf16[T_o, T_i, V_padded],
    top_p: f32[T_o, T_i],
) -> bf16[T_o, T_i, V_padded]:
    reduction_hints = (
        None if int(T_i.size) == 2 else tcl.compiler_hints(population_mode=['base', 'from_input(0)', 'from_output'])
    )
    One = tcl.Axis(1)
    raw_bits: f32[T_o, T_i, V_padded] = _extract_bf16_logit_bits(logits)
    raw_bits_i32: i32[T_o, T_i, V_padded] = tcl.transmute(raw_bits)
    order_key: i32[T_o, T_i, V_padded] = _encode_bf16_sort_key(raw_bits_i32)
    probs_f32: f32[T_o, T_i, V_padded] = softmax(logits, [V_padded])
    fixed_probs: i32[T_o, T_i, V_padded] = _probability_to_fixed(probs_f32)
    fixed_top_p: i32[T_o, T_i] = _probability_to_fixed(top_p)

    threshold: tcl.MutTensor[i32, [T_o, T_i]] = tcl.full(0)
    initial_bit: i32[One] = tcl.vector([1 << (_BF16_LOGIT_KEY_BITS - 1)])
    search_bit: tcl.MutTensor[i32, []] = tcl.reshape(initial_bit)
    for _bit in tcl.range(0, _BF16_LOGIT_KEY_BITS, unroll=_BF16_LOGIT_KEY_BITS):
        candidate: i32[T_o, T_i] = add_i32(threshold, search_bit)
        candidate_diff: i32[T_o, T_i, V_padded] = subi_sat(order_key, candidate)
        local_diff: i32[T_o, T_i, V_padded] = tcl.experimental.fuse(candidate_diff)
        candidate_mask: i32[T_o, T_i, V_padded] = _nonnegative_mask(local_diff)
        selected_probs: i32[T_o, T_i, V_padded] = _mask_fixed_probability(fixed_probs, candidate_mask)
        selected_mass: i32[T_o, T_i] = reduce_sum_i32(
            selected_probs,
            [V_padded],
            compiler_hints=reduction_hints,
        )
        over_top_p: i32[T_o, T_i] = subi_sat(selected_mass, fixed_top_p)
        threshold_update: i32[T_o, T_i] = _select_when_nonnegative(over_top_p, candidate, threshold)
        search_bit_update: tcl.Tensor[i32, []] = _shift_right_one_i32(search_bit)
        threshold.copy_(threshold_update)
        search_bit.copy_(search_bit_update)



    final_diff: i32[T_o, T_i, V_padded] = subi_sat(order_key, threshold)
    above_mask: i32[T_o, T_i, V_padded] = positive_mask(final_diff)
    tied_mask: i32[T_o, T_i, V_padded] = _zero_mask(final_diff)

    above_probs: i32[T_o, T_i, V_padded] = _mask_fixed_probability(fixed_probs, above_mask)
    above_mass: i32[T_o, T_i] = reduce_sum_i32(above_probs, [V_padded])
    remaining: i32[T_o, T_i] = subi_sat(fixed_top_p, above_mass)

    tied_probs: i32[T_o, T_i, V_padded] = _mask_fixed_probability(fixed_probs, tied_mask)
    tied_prefix: i32[T_o, T_i, V_padded] = _cumsum(tied_probs, [V_padded])
    tied_before: i32[T_o, T_i, V_padded] = subi_sat(tied_prefix, tied_probs)
    remaining_at_token: i32[T_o, T_i, V_padded] = _remaining_i32(tied_before, remaining)
    within_remaining: i32[T_o, T_i, V_padded] = positive_mask(remaining_at_token)
    keep_tied: i32[T_o, T_i, V_padded] = _mask_fixed_probability(within_remaining, tied_mask)

    keep: i32[T_o, T_i, V_padded] = _logical_or_masks(above_mask, keep_tied)
    keep_all: i32[T_o, T_i] = _top_p_keep_all_mask(top_p)
    effective_keep: i32[T_o, T_i, V_padded] = _logical_or_masks(keep, keep_all)
    output: bf16[T_o, T_i, V_padded] = _mask_logits_by_keep_mask(logits, effective_keep)
    return output


@tcl.kernel
def process_token_logits(
    logits: bf16[T_o, T_i, V_padded],
    penalty: bf16[T_o, T_i, V_padded],
    structured_mask: boolean[T_o, T_i, V_padded],
    apply_min_length: i32[T_o, T_i],
    eos_mask: i32[V_padded],
    vocab_size: tcl.constexpr[int],
) -> f32[T_o, T_i, V_padded]:

    structured_logits: bf16[T_o, T_i, V_padded] = _apply_structured_mask(logits, structured_mask)


    penalized_logits: f32[T_o, T_i, V_padded] = _apply_repetition_penalty(structured_logits, penalty)




    tile_bytes = int(T_i.size) * int(V_padded.size) * 4


    spill_prone_tile = (
        _ROW_EOS_SPILL_MIN_LOGIT_BYTES < tile_bytes < _ROW_EOS_LIMIT_MAX_LOGIT_BYTES
        and _ROW_EOS_SPILL_MIN_VOCAB_SIZE <= int(V_padded.size) < _ROW_EOS_SPILL_MAX_VOCAB_SIZE
    )
    if tile_bytes <= _ROW_EOS_LIMIT_MAX_LOGIT_BYTES and not spill_prone_tile:
        eos_limit: f32[T_o, T_i] = where_ne(apply_min_length, 0, float('-inf'), float('inf'))
        min_length_logits: f32[T_o, T_i, V_padded] = _apply_min_length(penalized_logits, eos_mask, eos_limit)
    else:
        eos_masked_logits: f32[T_o, T_i, V_padded] = _mask_eos(penalized_logits, eos_mask)
        min_length_logits: f32[T_o, T_i, V_padded] = _select_min_length_logits(
            eos_masked_logits, penalized_logits, apply_min_length
        )







    if 4 < int(T_i.size) <= 16:
        min_length_logits = tcl.experimental.fuse(min_length_logits)
    valid_logits: f32[T_o, T_i, V_padded] = tcl.mask(
        min_length_logits, [V_padded], vocab_size, V_padded.size - vocab_size, float('-inf')
    )

    return valid_logits


@tcl.kernel
def process_sampling_logits(
    valid_logits: f32[T_o, T_i, V_padded],
    temperature: f32[T_o, T_i],
    top_k: i32[T_o, T_i],
    top_p: f32[T_o, T_i],
    min_p: f32[T_o, T_i],
) -> f32[T_o, T_i, V_padded]:
    """Process probabilities; greedy inputs must use top-k/top-p/min-p = -1/1/0."""

    divisor: f32[T_o, T_i] = where_lt(temperature, _GREEDY_SAMPLING_THRESHOLD, 1.0, temperature)
    tempered_logits: f32[T_o, T_i, V_padded] = binary_div(valid_logits, divisor)

    if int(T_i.size) <= 4:
        tempered_logits = tcl.experimental.fuse(tempered_logits)


    processor_logits: bf16[T_o, T_i, V_padded] = typecast(tempered_logits, bf16)


    top_k_logits: bf16[T_o, T_i, V_padded] = _top_k_filter(processor_logits, top_k)


    top_p_logits: bf16[T_o, T_i, V_padded] = _top_p_filter(top_k_logits, top_p)


    probs_bf16: bf16[T_o, T_i, V_padded] = softmax(top_p_logits, [V_padded])
    probs: f32[T_o, T_i, V_padded] = typecast(probs_bf16, f32)
    max_prob: f32[T_o, T_i] = reduce_max(probs, [V_padded])
    min_p_threshold: f32[T_o, T_i] = binary_mul(min_p, max_prob)
    min_p_diff: f32[T_o, T_i, V_padded] = subf(probs, min_p_threshold)
    min_p_logits: bf16[T_o, T_i, V_padded] = _mask_logits_below_min_p(top_p_logits, min_p_diff)

    sampling_logits: f32[T_o, T_i, V_padded] = _transfer_inf_mask(tempered_logits, min_p_logits)
    sampling_probs: f32[T_o, T_i, V_padded] = softmax(sampling_logits, [V_padded])
    return sampling_probs


@tcl.kernel
def sample_probabilities(
    sampling_probs: f32[T_o, T_i, V_padded],
    noise: f32[T_o, T_i],
    indices: i32[V_padded],
) -> i32[T_o, T_i]:
    """Inverse-transform sample one token from each processed distribution."""
    prefix: f32[T_o, T_i, V_padded] = _cumsum(sampling_probs, [V_padded])



    total: f32[T_o, T_i] = reduce_max(prefix, [V_padded])
    threshold: f32[T_o, T_i] = binary_mul(noise, total)
    remaining: f32[T_o, T_i, V_padded] = subf(prefix, threshold)



    candidates: i32[T_o, T_i, V_padded] = where_gt(remaining, 0.0, indices, V_padded.size)
    result: i32[T_o, T_i] = reduce_min_i32(candidates, [V_padded])
    return result


@tcl.kernel
def argmax_token_group(
    scores: f32[T_o, T_i, V_padded],
    indices: i32[V_padded],
) -> i32[T_o, T_i]:
    """Select the first maximum without rounding the f32 score payload."""
    candidate_hints = None if int(T_i.size) == 2 else tcl.compiler_hints(population_mode=['base'])
    max_score: f32[T_o, T_i] = reduce_max(scores, [V_padded])
    diff: f32[T_o, T_i, V_padded] = subf(scores, max_score)
    candidates: i32[T_o, T_i, V_padded] = where_eq(diff, 0.0, indices, V_padded.size, compiler_hints=candidate_hints)
    result: i32[T_o, T_i] = reduce_min_i32(candidates, [V_padded])
    return result


@tcl.kernel
def sample_token_group(
    logits: bf16[T_o, T_i, V_padded],
    noise: f32[T_o, T_i],
    penalty: bf16[T_o, T_i, V_padded],
    structured_mask: boolean[T_o, T_i, V_padded],
    apply_min_length: i32[T_o, T_i],
    temperature: f32[T_o, T_i],
    top_k: i32[T_o, T_i],
    top_p: f32[T_o, T_i],
    min_p: f32[T_o, T_i],
    indices: i32[V_padded],
    eos_mask: i32[V_padded],
    vocab_size: tcl.constexpr[int],
) -> (i32[T_o, T_i], f32[T_o, T_i, V_padded]):
    """Sample randomly or take argmax when a token's temperature is below 1e-5.

    Greedy rows retain penalties and masks and bypass temperature scaling.
    Callers must supply top-k/top-p/min-p's disabled defaults (-1, 1, 0).
    Their probability output is the untempered, unfiltered distribution.
    Identity parameters disable filtering, but the shared processor kernels
    still execute for mixed greedy/random groups.
    """
    valid_logits: f32[T_o, T_i, V_padded] = process_token_logits(
        logits, penalty, structured_mask, apply_min_length, eos_mask, vocab_size
    )
    sampling_probs: f32[T_o, T_i, V_padded] = process_sampling_logits(valid_logits, temperature, top_k, top_p, min_p)
    random_result: i32[T_o, T_i] = sample_probabilities(sampling_probs, noise, indices)
    greedy_result: i32[T_o, T_i] = argmax_token_group(sampling_probs, indices)
    result: i32[T_o, T_i] = select_lt(greedy_result, temperature, _GREEDY_SAMPLING_THRESHOLD, random_result)
    return result, sampling_probs

@tcl.tensor_operation
def _clamp_min(x, minimum):
    return tcl.operation.maxf(x, minimum)

@tcl.tensor_operation
def _select_where_positive(x, yes, no):
    return tcl.operation.where(x > 0.0, yes, no)
