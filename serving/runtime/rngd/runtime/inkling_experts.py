from __future__ import annotations

from functools import lru_cache

import furiosa.tcl as tcl
import torch
from furiosa.torch.config import CompilerConfig, TacticHintConfig, TacticSortingPolicy

import inkling_profile as profile
from device_head import compile_tcl
from inkling_kernels.inkling_nvfp4_moe import (
    nvfp4_quantize_input,
    nvfp4_slots_sum,
    nvfp4_slots_swiglu,
    project_independent_slots,
    project_shared_slots,
)
from inkling_kernels.inkling_router import router_prepacked
from inkling_mx import mx_decode
from inkling_mx_batch import join_mx_octet

_D = 2304
_E = 128
_K = 8
_F = 1152
_NV_SLOTS_PER_PROGRAM = 2


@lru_cache(maxsize=1)
def expert_compiler_config():
    return CompilerConfig(
        tactic_hint=TacticHintConfig.ForLlmModelIOBound,
        tactic_sorting_policy=TacticSortingPolicy.ByEstimation,
        enable_tactic_pruning=True,
        hierarchical_tactic_population=True,
        implicit_type_casting=False,
    )


def _run(cache, label, kernel, axes, args, device):
    key = kernel, tuple(sorted(axes.items()))
    if key not in cache:

        projections = (mx_decode, project_independent_slots, project_shared_slots)
        config = None if kernel in projections else expert_compiler_config()
        cache[key] = compile_tcl(kernel, axes, *args, device=device, compiler_config=config)
    return profile.call(label, cache[key], *args, device=device)


def _quantize(cache, label, row, device, *, submit=_run):
    rows, axis = row.shape
    return submit(cache, label, nvfp4_quantize_input, dict(T=rows, D=axis, G=axis // 16, B=16),
                (row,), device)


@tcl.kernel
def join_expert_rows(left: bf16[U,D], right: bf16[U,D], T: tcl.Axis) -> bf16[T,D]:
    joined: bf16[T,D] = tcl.concat([left, right], output_axis_at=(T, 0))
    return joined


@tcl.kernel
def join_expert_blocks(left: bf16[L,D], right: bf16[R,D], Total: tcl.Axis) -> bf16[Total,D]:
    joined: bf16[Total,D] = tcl.concat([left, right], output_axis_at=(Total, 0))
    return joined


def join_rows(blocks, submit, cache, device):
    blocks = list(blocks)
    while len(blocks) > 1:
        merged = []
        for index in range(0, len(blocks) - 1, 2):
            left, right = blocks[index:index + 2]
            axes = dict(L=left.shape[0], R=right.shape[0], D=left.shape[1],
                        Total=left.shape[0] + right.shape[0])
            merged.append(submit(cache, "experts_join", join_expert_blocks, axes, (left, right), device)[0])
        if len(blocks) % 2:
            merged.append(blocks[-1])
        blocks = merged
    return blocks[0]


def _project_slot_group(cache, label, kernel, tiles, ids, weights, device, *, submit=_run):
    rows, groups, block = tiles[0].shape
    axes = dict(J=ids.shape[0], G=groups, B=block, E=_E, R=_D, P=8)
    if kernel is project_shared_slots:
        axes["T"] = rows
    return submit(cache, label, kernel, axes, (*tiles, ids, *weights), device)[0]


def _nvfp4_grouped_row(cache, row, operands, device, slot_width=_NV_SLOTS_PER_PROGRAM, *, submit=_run):
    router_weight, router_bias, *packed = operands
    up, down = packed[:4], packed[4:]
    scores, ids = submit(cache, "nvfp4_route", router_prepacked, dict(T=1, D=_D, E=_E, K=_K, C=3, U=1024),
                       (row, router_weight, router_bias), device)

    slot_groups = ids.reshape(_K).to(dtype=torch.int32).split(slot_width)
    input_tiles = _quantize(cache, "nvfp4_input_quant", row, device, submit=submit)
    projected = []
    for slots in slot_groups:
        group = _project_slot_group(cache, "nvfp4_w13_group", project_shared_slots,
                                    input_tiles, slots, up, device, submit=submit)
        projected.extend(group.split(1))
    middle = submit(cache, "nvfp4_swiglu", nvfp4_slots_swiglu, dict(T=1, K=_K, R=2 * _F, F=_F),
                  (*projected, scores), device)[0].reshape(_K, _F)
    outputs = []
    for start, slots in enumerate(slot_groups):
        first = start * slot_width
        group_tiles = _quantize(cache, "nvfp4_middle_quant", middle[first:first + slot_width], device, submit=submit)
        group = _project_slot_group(cache, "nvfp4_w2_group", project_independent_slots,
                                    group_tiles, slots, down, device, submit=submit)
        outputs.extend(group.split(1))
    return submit(cache, "nvfp4_sum", nvfp4_slots_sum, dict(T=1, K=_K, D=_D), tuple(outputs), device)[0]


def _mxfp8_row(cache, row, operands, device, *, submit=_run):
    axes = dict(T=1, D=_D, E=_E, K=_K, F=_F, F2=2 * _F, Do=_D // 32, Fo=_F // 32, B=32, C=3, U=1024)
    return submit(cache, "mxfp8_row", mx_decode, axes, (row, *operands), device)[0]


def join_mxfp8_rows(rows, submit, cache, device):
    """Pack complete octets of reference outputs, preserving every lane's bits."""
    full_octets = len(rows) - len(rows) % 8
    blocks = [
        submit(cache, "mxfp8_row_pack", join_mx_octet, dict(U=1, T=8, D=_D),
               tuple(rows[start:start + 8]), device)[0]
        for start in range(0, full_octets, 8)
    ]
    return join_rows([*blocks, *rows[full_octets:]], submit, cache, device)


def forward_experts(cache, activation, operands, *, nvfp4, device, submit=_run):
    """Keep activations, packed weights and all routing intermediates on device."""
    if activation.ndim != 2 or activation.shape[1] != _D or activation.shape[0] < 1:
        raise ValueError(f"expected at least one row of {_D} expert activations")
    run_row = _nvfp4_grouped_row if nvfp4 else _mxfp8_row
    if activation.shape[0] == 1:
        return run_row(cache, activation, operands, device, submit=submit)
    rows = [run_row(cache, activation[row:row + 1], operands, device, submit=submit) for row in range(activation.shape[0])]
    if len(rows) == 2:
        return submit(cache, "experts_b2_join", join_expert_rows, dict(T=2, U=1, D=_D), tuple(rows), device)[0]
    if not nvfp4 and len(rows) >= 8:
        return join_mxfp8_rows(rows, submit, cache, device)
    return join_rows(rows, submit, cache, device)
