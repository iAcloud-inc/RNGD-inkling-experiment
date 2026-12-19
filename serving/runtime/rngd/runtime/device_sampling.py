from __future__ import annotations

import os
import secrets

import furiosa.tcl as tcl
import torch
import inkling_profile as profile
from furiosa.kernels.common.logit_softcap import logit_softcap
from furiosa.kernels.common.naive.argmax import _reduce_max_f, _reduce_min_i, _select_index_where_max, _subf
from furiosa.kernels.common.math import binary_div, binary_mul, log, reduce_max
from furiosa.kernels.common.ops import reduce_min_i32, subi_sat
from sdk6_sampling_kernel import (
    _clamp_min,
    _cumsum, _select_where_positive, _top_k_filter, _top_p_filter, _transfer_inf_mask,
)
from furiosa.kernels.common.softmax import softmax
from furiosa.kernels.common.tensor import typecast

from device_head import compile_tcl
from lm_head_projection import head_shard


@tcl.tensor_operation
def _hash_mul(x):
    return tcl.operation.muli(x, 0x045D9F3B)


@tcl.tensor_operation
def _hash_xor(x, y):
    return tcl.operation.bit_xori(x, y)


@tcl.tensor_operation
def _hash_shift(x, bits: tcl.constexpr[int]):
    return tcl.operation.shr_logical(x, bits)


@tcl.tensor_operation
def _with_float_exponent(x):
    return tcl.operation.bit_ori(x, 0x3f800000)


@tcl.kernel
def _counter_hash(seed: i32[T], counter: i32[T]) -> i32[T]:

    offset: i32[T] = _hash_mul(counter)
    seeded: i32[T] = _hash_xor(seed, offset)
    value = seeded
    for _ in range(2):
        shifted: i32[T] = _hash_shift(value, 16)
        mixed: i32[T] = _hash_xor(value, shifted)
        next_value: i32[T] = _hash_mul(mixed)
        value = next_value
    final_shift: i32[T] = _hash_shift(value, 16)
    final: i32[T] = _hash_xor(value, final_shift)
    return final


@tcl.tensor_operation
def _valid_scores(logits, ids, limit: tcl.constexpr[int]):
    return tcl.operation.where(ids < limit, logits, float('-inf'))


@tcl.tensor_operation
def _lowest_retained(logits, axis):
    finite = tcl.operation.where(logits > float('-inf'), logits, 3.4028234663852886e38)
    return tcl.operation.reduce(finite, axes=[axis], op=tcl.Minf)


@tcl.tensor_operation
def _strictly_above(diff, axis):
    return tcl.operation.reduce(tcl.operation.where(diff > 0.0, 1, 0), axes=[axis], op=tcl.Addi)


@tcl.tensor_operation
def _equal_to_cutoff(diff):
    return tcl.operation.where(diff == 0.0, 1, 0)


@tcl.tensor_operation
def _allow_cutoff_ties(diff, tie_budget):
    return tcl.operation.where(diff == 0.0, tie_budget, 1)


@tcl.tensor_operation
def _keep_tie(tie_budget, logits):
    selected = tcl.operation.where(tie_budget <= 0, logits, float('-inf'))
    return tcl.commit.typecast(selected, tcl.bf16)


@tcl.tensor_operation
def _strict_keep(diff, selected, logits):
    return tcl.commit.typecast(tcl.operation.where(diff > 0.0, logits, selected), tcl.bf16)


@tcl.kernel
def strict_top_k(logits: bf16[T,One,Total], k: i32[T,One]) -> bf16[T,One,Total]:


    candidates: bf16[T,One,Total] = _top_k_filter(logits, k)
    cutoff: f32[T,One] = _lowest_retained(candidates, Total)
    difference: f32[T,One,Total] = _subf(logits, cutoff)
    above: i32[T,One] = _strictly_above(difference, Total)
    ties: i32[T,One,Total] = _equal_to_cutoff(difference)
    prefix: i32[T,One,Total] = _cumsum(ties, [Total])
    remaining: i32[T,One] = subi_sat(k, above)

    raw_budget: i32[T,One,Total] = subi_sat(prefix, remaining)
    budget: i32[T,One,Total] = _allow_cutoff_ties(difference, raw_budget)
    tied: bf16[T,One,Total] = _keep_tie(budget, logits)
    result: bf16[T,One,Total] = _strict_keep(difference, tied, logits)
    return result


@tcl.kernel
def project_sampling_logits(
    hidden: bf16[T,D], weight: bf16[C,V,D], Rows: tcl.Axis, Total: tcl.Axis,
) -> bf16[Rows,Total]:


    if int(T.size) % 2:
        Tail = tcl.Axis(1)
        tail: bf16[Tail,D] = tcl.full(0.0)
        projected_input: bf16[Rows,D] = tcl.concat([hidden, tail])
    else:
        projected_input: bf16[Rows,D] = tcl.reshape(hidden)
    projected: bf16[Rows,C,V] = head_shard(projected_input, weight)
    flat: bf16[Rows,Total] = tcl.reshape(projected)
    return flat


@tcl.kernel
def distribution(
    logits: bf16[Rows,Total], seeds: i32[Rows], counters: i32[Rows],
    temperature: f32[Rows], top_k: i32[Rows], top_p: f32[Rows],
    Real: tcl.Axis, Groups: tcl.Axis, Pair: tcl.Axis,
    greedy: tcl.constexpr[bool], use_top_k: tcl.constexpr[bool], use_top_p: tcl.constexpr[bool],
) -> (i32[Rows], f32[Rows,Total]):
    tcl.static_assert(Pair.size == 2)
    wide: f32[Rows,Total] = typecast(logits, tcl.f32)
    capped: f32[Rows,Total] = logit_softcap(wide, 30.0)
    token_ids: i32[Total] = tcl.arange(Total)
    valid: f32[Rows,Total] = _valid_scores(capped, token_ids, int(Real.size))
    if greedy:
        max_score: f32[Rows] = _reduce_max_f(valid, [Total])
        difference: f32[Rows,Total] = _subf(valid, max_score)
        candidates: i32[Rows,Total] = _select_index_where_max(difference, token_ids, int(Total.size))
        chosen: i32[Rows] = _reduce_min_i(candidates, [Total])
        probs: f32[Rows,Total] = softmax(valid, [Total])
    else:
        clamped: f32[Rows] = _clamp_min(temperature, 1.0e-10)
        tempered: f32[Rows,Total] = binary_div(valid, clamped)
        processor_logits: bf16[Rows,Total] = typecast(tempered, tcl.bf16)
        processors: bf16[Groups,Pair,Total] = tcl.reshape(processor_logits)
        if use_top_k:
            k: i32[Groups,Pair] = tcl.reshape(top_k)
            ranked_k = strict_top_k(processors, k)
        else:
            ranked_k = processors
        if use_top_p:
            p: f32[Groups,Pair] = tcl.reshape(top_p)
            ranked_p = _top_p_filter(ranked_k, p)
        else:
            ranked_p = ranked_k
        ranking_mask: bf16[Rows,Total] = tcl.reshape(ranked_p)
        sampling_scores: f32[Rows,Total] = _transfer_inf_mask(tempered, ranking_mask)
        grouped_scores: f32[Groups,Pair,Total] = tcl.reshape(sampling_scores)
        grouped_probs: f32[Groups,Pair,Total] = softmax(grouped_scores, [Total])
        hashed: i32[Rows] = _counter_hash(seeds, counters)
        random_mantissa: i32[Rows] = _hash_shift(hashed, 9)
        bits: i32[Rows] = _with_float_exponent(random_mantissa)
        converted: f32[Rows] = tcl.transmute(bits, element_type=tcl.f32)
        uniform_flat: f32[Rows] = _subf(converted, 1.0)
        uniform: f32[Groups,Pair] = tcl.reshape(uniform_flat)
        cumulative: f32[Groups,Pair,Total] = _cumsum(grouped_probs, [Total])
        total: f32[Groups,Pair] = reduce_max(cumulative, [Total])
        threshold: f32[Groups,Pair] = binary_mul(uniform, total)
        diff: f32[Groups,Pair,Total] = _subf(cumulative, threshold)
        possible: i32[Groups,Pair,Total] = _select_where_positive(diff, token_ids, int(Total.size))
        grouped_choice: i32[Groups,Pair] = reduce_min_i32(possible, [Total])
        chosen: i32[Rows] = tcl.reshape(grouped_choice)
        probs: f32[Rows,Total] = tcl.reshape(grouped_probs)
    return chosen, probs


@tcl.kernel
def choose_without_report(
    logits: bf16[Rows,Total], seeds: i32[Rows], counters: i32[Rows],
    temperature: f32[Rows], top_k: i32[Rows], top_p: f32[Rows],
    Real: tcl.Axis, Groups: tcl.Axis, Pair: tcl.Axis,
    greedy: tcl.constexpr[bool], use_top_k: tcl.constexpr[bool], use_top_p: tcl.constexpr[bool],
) -> i32[Rows]:
    chosen, _ = distribution(
        logits, seeds, counters, temperature, top_k, top_p,
        Real, Groups, Pair, greedy, use_top_k, use_top_p,
    )
    return chosen


@tcl.tensor_operation
def _selected_probability(probability, difference):
    return tcl.operation.where(difference == 0, probability, 0.0)


@tcl.tensor_operation
def _drop_probability(probability, difference):
    return tcl.operation.where(difference == 0, 0.0, probability)


@tcl.tensor_operation
def _ignore_zero_probability(maximum, best, fallback: tcl.constexpr[int]):
    return tcl.operation.where(maximum > 0.0, best, fallback)


@tcl.kernel
def compact_logprobs(
    probs: f32[Rows,Total], chosen: i32[Rows], Report: tcl.Axis,
) -> (i32[Rows,Report], f32[Rows,Report]):
    token_ids: i32[Total] = tcl.arange(Total)
    delta: i32[Rows,Total] = subi_sat(token_ids, chosen)
    selected: f32[Rows,Total] = _selected_probability(probs, delta)
    selected_peak: f32[Rows] = _reduce_max_f(selected, [Total])
    values = [selected_peak]
    ids = [chosen]
    ranked = probs
    for _ in range(int(Report.size) - 1):
        maximum: f32[Rows] = _reduce_max_f(ranked, [Total])
        diff: f32[Rows,Total] = _subf(ranked, maximum)
        matches: i32[Rows,Total] = _select_index_where_max(diff, token_ids, int(Total.size))
        best: i32[Rows] = _reduce_min_i(matches, [Total])
        result: i32[Rows] = _ignore_zero_probability(maximum, best, int(Total.size))
        ids.append(result)
        values.append(maximum)
        difference: i32[Rows,Total] = subi_sat(token_ids, best)
        remaining: f32[Rows,Total] = _drop_probability(ranked, difference)
        ranked = remaining
    report_ids: i32[Rows,Report] = tcl.concat(ids, output_axis_at=(Report, 1))
    report_values: f32[Rows,Report] = tcl.concat(values, output_axis_at=(Report, 1))
    report_probs: f32[Rows,Report] = log(report_values)
    return report_ids, report_probs


def _int32(value):
    return ((value + (1 << 31)) & ((1 << 32) - 1)) - (1 << 31)


class SamplingRequest:
    def __init__(self, lanes, *, temperature, top_k, top_p, seed, report, report_top, raw_report=False, requested_ids=()):
        self.greedy = temperature == 0.0
        self.temperature = 1.0 if self.greedy else temperature
        self.top_k = -1 if self.greedy else top_k


        self.top_p = 1.0 if self.greedy else max(top_p, 2.0 ** -30)
        self.seed = _int32(secrets.randbits(32) if seed is None else seed)
        self.raw_report = raw_report
        self.pending_report = None
        self.report = report
        self.report_top = report_top
        self.requested_ids = tuple(requested_ids)
        self._requested_by_device = {}
        self.counters = [0] * lanes
        self.details = [[] for _ in range(lanes)]
        self._options = {}

    def select(self, head, hidden, lanes):
        width = hidden.shape[0]
        if len(lanes) != width:
            raise ValueError("sample lanes must match the hidden row count")
        rows = width + width % 2
        device = head.device
        use_top_k = not self.greedy and self.top_k > 0
        use_top_p = not self.greedy and self.top_p < 1.0
        with profile.span("sampling_options_upload", device=device):
            if (device, rows) not in self._options:
                self._options[device, rows] = (
                    torch.full((rows,), self.seed, dtype=torch.int32).to(device),
                    torch.full((rows,), self.temperature, dtype=torch.float32).to(device),
                    torch.full((rows,), self.top_k, dtype=torch.int32).to(device),
                    torch.full((rows,), self.top_p, dtype=torch.float32).to(device),
                )
            seeds, temperature, top_k, top_p = self._options[device, rows]
            counter_values = [_int32(self.counters[lane] * len(self.counters) + lane) for lane in lanes]
            counters = torch.tensor(counter_values + [0] * (rows - width), dtype=torch.int32).to(device)

        projection_key = ("project", width)
        if projection_key not in head.sampling_modules:
            axes = dict(T=width, D=hidden.shape[-1], C=2, V=head.padded // 2, Rows=rows, Total=head.padded)
            head.sampling_modules[projection_key] = compile_tcl(
                project_sampling_logits, axes, hidden, head.weight, device=device,
            )
        profile.count("lm_head_weight_bytes_logical", head.weight.numel() * head.weight.element_size())
        logits, = profile.call(
            "lm_head_project", head.sampling_modules[projection_key], hidden, head.weight, device=device,
        )
        args = logits, seeds, counters, temperature, top_k, top_p
        return_probs = self.report and not self.raw_report
        sample_key = ("choose", rows, self.greedy, use_top_k, use_top_p, return_probs)
        if sample_key not in head.sampling_modules:
            kernel = distribution if return_probs else choose_without_report
            axes = dict(Rows=rows, Total=head.padded, Real=head.rows, Groups=rows // 2, Pair=2)
            head.sampling_modules[sample_key] = compile_tcl(
                kernel, axes, *args, device=device,
                constexpr={"greedy": self.greedy, "use_top_k": use_top_k, "use_top_p": use_top_p},
            )
        result = profile.call("sample_select", head.sampling_modules[sample_key], *args, device=device)
        chosen = result[0]
        if not self.report:
            return chosen[:width], None, None

        if self.raw_report:
            from raw_report import raw_logprob_report

            report_key = "raw_logprobs", rows, self.report_top
            if report_key not in head.sampling_modules:
                axes = dict(Rows=rows, Total=head.padded, Real=head.rows, Report=self.report_top + 1)
                head.sampling_modules[report_key] = compile_tcl(
                    raw_logprob_report, axes, logits, chosen, device=device,
                )
            ids, values, ranks = profile.call(
                "raw_logprobs", head.sampling_modules[report_key], logits, chosen, device=device,
            )
            if self.requested_ids:
                from strict_requested_report import requested_values

                if device not in self._requested_by_device:
                    self._requested_by_device[device] = torch.tensor(self.requested_ids, dtype=torch.int32).to(device)
                requested = self._requested_by_device[device]
                n = len(self.requested_ids)
                key = ("requested_values", rows, n)
                if key not in head.sampling_modules:
                    dims = dict(Rows=rows, Total=head.padded, Real=head.rows, Requested=n)
                    head.sampling_modules[key] = compile_tcl(requested_values, dims, logits, requested, device=device)
                extra, = profile.call("requested_values", head.sampling_modules[key], logits, requested, device=device)
                return chosen[:width], values[:width, 0], extra[:width], ranks[:width]
            return chosen[:width], ids[:width], values[:width], ranks[:width]

        probs = result[1]
        report_key = "report", rows, self.report_top
        if report_key not in head.sampling_modules:
            axes = dict(Rows=rows, Total=head.padded, Report=self.report_top + 1)
            head.sampling_modules[report_key] = compile_tcl(
                compact_logprobs, axes, probs, chosen, device=device,
            )
        ids, logprobs = profile.call(
            "sample_report", head.sampling_modules[report_key], probs, chosen, device=device,
        )
        return chosen[:width], ids[:width], logprobs[:width]

    def consume(self, result, lanes, active):
        if self.raw_report:
            chosen, ids, probs, ranks = result
        else:
            chosen, ids, probs = result
        with profile.span("sampling_result_wait_copy"):
            tokens = chosen.cpu().tolist()
            if self.raw_report:
                if len(lanes) != 1 or self.pending_report is not None:
                    raise RuntimeError("vLLM expected a single pending probability report per request")
                if self.requested_ids:
                    report_ids = [tokens[0], *self.requested_ids]
                    chosen_score = float(ids[0].cpu().item())
                    requested_scores = probs[0].cpu().tolist()
                    report_values = [chosen_score, *(
                        chosen_score if token_id == tokens[0] else score
                        for token_id, score in zip(self.requested_ids, requested_scores)
                    )]
                else:
                    report_ids = ids[0].cpu().tolist()
                    report_values = probs[0].cpu().tolist()
                self.pending_report = (report_ids, report_values, int(ranks[0].cpu().item()))
            details = zip(ids.cpu().tolist(), probs.cpu().tolist(), strict=True) if self.report and not self.raw_report else ((None, None) for _ in lanes)
            if any(valid and not 0 <= token < 200058 for valid, token in zip(active, tokens, strict=True)):
                raise RuntimeError("sampler returned an ID outside the text vocabulary")
        for lane, valid, (ids_row, probs_row) in zip(lanes, active, details, strict=True):
            if valid:
                self.counters[lane] += 1
                if self.report and not self.raw_report:
                    self.details[lane].append(list(zip(ids_row, probs_row, strict=True)))
        return tokens


_GROUP_OPTIONS = {}
_COUNTER_TABLES = {}
_COUNTER_TABLE = os.getenv("INK_COUNTER_TABLE", "1") == "1"
_COUNTER_SPAN = int(os.getenv("INK_COUNTER_SPAN", "4096"))


def _group_counters(samplers, pad, device):
    """Per-row sampling counters on the device without a per-step host upload.

    The first call for a sampler group uploads a [span, rows] table whose row d holds every
    request's current counter plus d (pad rows stay 0). Later steps return a device view of the
    row that matches the host counters exactly, so the random stream is unchanged; any mismatch
    (new group, counter jump, span exhausted) rebuilds the table from the current counters."""
    current = [s.counters[0] for s in samplers]
    if not _COUNTER_TABLE:
        return torch.tensor([_int32(c) for c in current] + [0] * pad, dtype=torch.int32).to(device)
    rows = len(current) + pad
    key = (device, rows, tuple(map(id, samplers)))
    entry = _COUNTER_TABLES.get(key)
    if entry is not None:
        base, flat, span = entry
        step = current[0] - base[0]
        if 0 <= step < span and all(c - b == step for c, b in zip(current, base)):
            return flat.narrow(0, step * rows, rows)
    if len(_COUNTER_TABLES) >= 64:
        _COUNTER_TABLES.clear()
    span = _COUNTER_SPAN
    host = torch.tensor(current, dtype=torch.int64).unsqueeze(0) + torch.arange(span, dtype=torch.int64).unsqueeze(1)
    host = ((host + (1 << 31)) & ((1 << 32) - 1)) - (1 << 31)
    if pad:
        host = torch.cat([host, torch.zeros(span, pad, dtype=torch.int64)], 1)
    flat = host.to(torch.int32).reshape(-1).contiguous().to(device)
    _COUNTER_TABLES[key] = (current, flat, span)
    return flat.narrow(0, 0, rows)


class GroupSampler:
    """One sampled token per request in a physical decode batch.

    Each row keeps its request's seed, counter, temperature, top-k and top-p, so a row draws from the
    same seeded stream as SamplingRequest.select with a single lane. Requests are grouped only when the
    choose kernel constants (top-k and top-p use) agree and no probability report is requested."""

    def __init__(self, samplers):
        kinds = {self.kind(s) for s in samplers}
        if len(kinds) != 1 or None in kinds:
            raise ValueError("samplers in one batch must share kernel constants and report nothing")
        self.samplers = samplers
        self.use_top_k, self.use_top_p = kinds.pop()
        self._options = _GROUP_OPTIONS
        self._option_key = tuple((s.seed, s.temperature, s.top_k, s.top_p) for s in samplers)

    @staticmethod
    def kind(sampler):
        if sampler is None or sampler.greedy or sampler.report or sampler.raw_report or sampler.requested_ids:
            return None
        if len(sampler.counters) != 1:
            return None
        return (sampler.top_k > 0, sampler.top_p < 1.0)

    def select(self, head, hidden, lanes):
        width = hidden.shape[0]
        if width != len(self.samplers) or tuple(lanes) != tuple(range(width)):
            raise ValueError("group sampler rows must match the batch")
        rows = width + width % 2
        pad = rows - width
        device = head.device
        with profile.span("sampling_options_upload", device=device):
            key = (device, self._option_key)
            if key not in self._options:
                if len(self._options) >= 256:
                    self._options.clear()
                ss = self.samplers
                self._options[key] = (
                    torch.tensor([s.seed for s in ss] + [0] * pad, dtype=torch.int32).to(device),
                    torch.tensor([s.temperature for s in ss] + [1.0] * pad, dtype=torch.float32).to(device),
                    torch.tensor([s.top_k for s in ss] + [-1] * pad, dtype=torch.int32).to(device),
                    torch.tensor([s.top_p for s in ss] + [1.0] * pad, dtype=torch.float32).to(device),
                )
            seeds, temperature, top_k, top_p = self._options[key]
            counters = _group_counters(self.samplers, pad, device)
        projection_key = ("project", width)
        if projection_key not in head.sampling_modules:
            axes = dict(T=width, D=hidden.shape[-1], C=2, V=head.padded // 2, Rows=rows, Total=head.padded)
            head.sampling_modules[projection_key] = compile_tcl(
                project_sampling_logits, axes, hidden, head.weight, device=device,
            )
        logits, = profile.call(
            "lm_head_project", head.sampling_modules[projection_key], hidden, head.weight, device=device,
        )
        args = logits, seeds, counters, temperature, top_k, top_p
        sample_key = ("choose", rows, False, self.use_top_k, self.use_top_p, False)
        if sample_key not in head.sampling_modules:
            axes = dict(Rows=rows, Total=head.padded, Real=head.rows, Groups=rows // 2, Pair=2)
            head.sampling_modules[sample_key] = compile_tcl(
                choose_without_report, axes, *args, device=device,
                constexpr={"greedy": False, "use_top_k": self.use_top_k, "use_top_p": self.use_top_p},
            )
        result = profile.call("sample_select", head.sampling_modules[sample_key], *args, device=device)
        return result[0][:width]

    inline = os.getenv("INK_INLINE_SAMPLE", "1") == "1"

    def inline_spec(self, width):
        return (width + width % 2, self.use_top_k, self.use_top_p)

    def inline_operands(self, head, width):
        """Seeds, counters, temperature, top-k, top-p as device tensors (counters from a resident table)."""
        rows = width + width % 2
        pad = rows - width
        device = head.device
        key = (device, self._option_key)
        if key not in self._options:
            if len(self._options) >= 256:
                self._options.clear()
            ss = self.samplers
            self._options[key] = (
                torch.tensor([s.seed for s in ss] + [0] * pad, dtype=torch.int32).to(device),
                torch.tensor([s.temperature for s in ss] + [1.0] * pad, dtype=torch.float32).to(device),
                torch.tensor([s.top_k for s in ss] + [-1] * pad, dtype=torch.int32).to(device),
                torch.tensor([s.top_p for s in ss] + [1.0] * pad, dtype=torch.float32).to(device),
            )
        seeds, temperature, top_k, top_p = self._options[key]
        counters = _group_counters(self.samplers, pad, device)
        return seeds, counters, temperature, top_k, top_p

    def consume(self, chosen, defer=False):
        if defer:
            for sampler in self.samplers:
                sampler.counters[0] += 1
            return [None] * len(self.samplers)
        with profile.span("sampling_result_wait_copy"):
            tokens = chosen.cpu().tolist()
        if any(not 0 <= token < 200058 for token in tokens):
            raise RuntimeError("sampler returned an ID outside the text vocabulary")
        for sampler in self.samplers:
            sampler.counters[0] += 1
        return tokens


def inline_sampling_programs(head, width, rows, use_top_k, use_top_p):
    """Compiled projection and choose programs for an in-sequence sampled head (GroupSampler cache keys)."""
    device = head.device
    projection_key = ("project", width)
    if projection_key not in head.sampling_modules:
        hidden = torch.empty(width, head.weight.shape[-1], dtype=torch.bfloat16)
        axes = dict(T=width, D=head.weight.shape[-1], C=2, V=head.padded // 2, Rows=rows, Total=head.padded)
        head.sampling_modules[projection_key] = compile_tcl(
            project_sampling_logits, axes, hidden, head.weight, device=device,
        )
    sample_key = ("choose", rows, False, use_top_k, use_top_p, False)
    if sample_key not in head.sampling_modules:
        args = (torch.empty(rows, head.padded, dtype=torch.bfloat16), torch.empty(rows, dtype=torch.int32),
                torch.empty(rows, dtype=torch.int32), torch.empty(rows, dtype=torch.float32),
                torch.empty(rows, dtype=torch.int32), torch.empty(rows, dtype=torch.float32))
        axes = dict(Rows=rows, Total=head.padded, Real=head.rows, Groups=rows // 2, Pair=2)
        head.sampling_modules[sample_key] = compile_tcl(
            choose_without_report, axes, *args, device=device,
            constexpr={"greedy": False, "use_top_k": use_top_k, "use_top_p": use_top_p},
        )
    return head.sampling_modules[projection_key], head.sampling_modules[sample_key]
