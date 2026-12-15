from __future__ import annotations

import os

import torch

from batch_expert_bands import (
    assign_expert_band, choose_expert_band, join_paired_routes, join_routes, materialize_band_indices, route_scores,
)
from batch_experts import batch_middle, batch_router_plan, batch_router_projection, general_rank_plan, paired_rank_plan
from batch_grid_wide import grid_paired_slots, grid_w13_wide, grid_w2_wide, sum_paired_slots
from vendor_batch import grid_paired_slots as upper_slots, grid_w13_wide as upper_wide, grid_paired_slots, grid_w2_wide
from split_jobs import emit_rows
from device_head import compile_tcl
from inkling_experts import expert_compiler_config, join_expert_blocks, join_expert_rows, join_rows
from inkling_kernels.inkling_router import router_prepacked
from quantizers import BatchQuantizers, load_single_w2, quantize_single_w2
from b1_w13 import load_single_w13, quantize_single_w13
from wide_expert_plan import assign_wide_experts, assign_wide_experts_4_and_8, wide_plan_jobs, wide_plan_uses_core


def stage_specs(batch, paired_routes=False, route_width=2):
    f8, bf, fp = torch.float8_e4m3fn, torch.bfloat16, torch.float32
    u8, i32 = torch.uint8, torch.int32
    slots = 8 * batch
    plan = (((slots,), i32), ((), i32), ((batch, 8), i32))
    reverse = ((slots, batch), i32)
    outer = (((128,), fp), ((128,), fp))
    upper = (((128, 2304, 144, 8), u8), ((128, 2304, 144), f8), *outer)
    lower = (((128, 2304, 72, 8), u8), ((128, 2304, 72), f8), *outer)
    encoded = (((batch, 144, 16), f8), ((batch, 144), f8), ((batch,), fp))
    intermediate = (((batch, 8, 72, 16), f8), ((batch, 8, 72), f8), ((batch, 8), fp))
    axes = dict(T=batch, K=8, N=slots, J=8, E=128, R=2304, P=8, B=16)
    rank = batch_router_plan if batch == 2 else general_rank_plan
    stages = {
        "router_projection": (batch_router_projection, dict(T=batch, D=2304, E=128, C=3, U=1024),
                              (((batch, 2304), bf), ((3, 128, 1024), bf))),
        "rank_plan": (rank, dict(T=batch, E=128, K=8, N=slots), (((batch, 128), fp), ((128,), fp))),
        "w13": (upper_wide, dict(axes, G=144), encoded + plan + upper),
        "swiglu": (batch_middle, dict(T=batch, K=8, R=2304, F=1152), (((batch, 8, 2304), bf), ((batch, 8), fp))),
        "w2": (grid_w2_wide, dict(axes, G=72), intermediate + plan + (reverse,) + lower),
    }
    if paired_routes:
        pairs = ((slots, route_width), i32)
        lower_inputs = (((slots, 72, 16), f8), ((slots, 72), f8), ((slots,), fp))
        stages.update({
            "rank_plan": (paired_rank_plan, dict(T=batch, E=128, K=8, N=slots, Pair=route_width),
                          (((batch, 128), fp), ((128,), fp))),
            "w13_paired": (upper_slots, dict(axes, G=144, I=batch, Pair=route_width), encoded + plan + (pairs,) + upper),
            "w2_paired": (grid_paired_slots, dict(axes, G=72, I=slots, Pair=route_width), lower_inputs + plan + (pairs,) + lower),
            "fold": (sum_paired_slots, dict(T=batch, K=8, R=2304), (((batch, 8, 2304), bf),)),
        })
    return stages


class BatchedExperts:
    def __init__(self, device, batch, aot, *, quantizer_width=None, small_bf=False):
        if batch not in (2,4,6,8,16):
            raise ValueError("unsupported physical expert batch width")
        self.device = device
        self.slots = 8 * batch
        self.paired_routes = batch >= 8 or small_bf
        self.use_bf16 = small_bf or (batch in (8,16) and os.environ.get("INKLING_MOE_ACT")=="bf16")
        self.tile = int(os.getenv(f"EXPERT_TILE_{batch}", "16" if batch>=4 else "8"))
        if self.tile not in (8,16,32) or self.slots%self.tile:raise ValueError((self.tile,batch))
        route_width = 2
        if route_width not in (2, 4):
            raise ValueError("expert route width must be 2 or 4")
        if batch == 8:
            route_width = 2
        self.stages = stage_specs(batch, self.paired_routes, route_width)
        self.compiled = {}
        self.quantizers = BatchQuantizers(aot, batch, device, artifact_width=quantizer_width)
    def _emit(self, capture, name, *inputs):
        if name.startswith(("w13","w2")) or name in ("input","middle"):
            from pathlib import Path
            from furiosa.torch._C import ir
            from furiosa.torch._module.runnable import Runnable
            import hashlib,json
            path=Path("scale/compiled")/f"{self.slots//8}-{name}.runnable"
            if self.slots==64 and name.startswith(("w13","w2")):path=path.with_name("pair-"+path.name)
            if self.use_bf16 and name.endswith("_paired"):
                tag="bf" if self.slots==128 or (self.slots>=64 and self.tile==8) else f"bf{self.tile}"
                path=path.parent/f"{tag}-{self.slots//8}-{name}.runnable"
            if name not in self.compiled:
                payload=path.read_bytes()
                manifest=json.loads(path.with_suffix(".json").read_text())
                if hashlib.sha256(payload).hexdigest()!=manifest["sha256"]:raise ValueError(path)
                image=ir.Runnable.deserialize(payload)
                assert image.expected_num_fusion==8 and len(image.input_dram_shapes)==len(inputs)
                self.compiled[name]=Runnable(image).to(self.device)
            return capture.emit_runnable(self.compiled[name],inputs,"vendor_"+name)
        if name not in self.compiled:
            kernel, axes, specs = self.stages[name]
            examples = tuple(torch.empty(shape, dtype=dtype) for shape, dtype in specs)
            projection = name.startswith(("w13", "w2"))
            constexpr = None
            if name in ("w13", "w2"):
                constexpr = {"paired_lut": True}
            elif name in ("w13_paired", "w2_paired"):
                constexpr = {"pad_lookup": axes["I"] < 16, "input_tokens": name == "w13_paired",
                             "reuse_four_rows": False}
            self.compiled[name] = compile_tcl(
                kernel, axes, *examples, device=self.device,
                constexpr=constexpr,
                compiler_config=None if projection else expert_compiler_config(),
            )
        return capture.emit(self.compiled[name], inputs, label=name)

    def capture(self, capture, activation, operands):
        logits, = self._emit(capture, "router_projection", activation, operands[0])
        if self.paired_routes:
            return self._capture_paired(capture, activation, operands, logits)
        scores, ids, order, count, forward, reverse = self._emit(capture, "rank_plan", logits, operands[1])
        encoded = self._emit(capture,"input",activation) if self.slots>=32 else self.quantizers.input(capture,activation)
        upper, = self._emit(capture, "w13", *encoded, order, count, forward, *operands[2:6])
        middle, = self._emit(capture, "swiglu", upper, scores)
        quantized = self.quantizers.middle(capture,middle)
        output, = self._emit(capture, "w2", *quantized, order, count, forward, reverse, *operands[6:])
        return output

    def _capture_paired(self, capture, activation, operands, logits):
        scores, order, count, forward, slots = self._emit(capture, "rank_plan", logits, operands[1])
        if self.use_bf16:
            upper, = self._emit(capture,"w13_paired",activation.reshape(self.slots//8,144,16),order,count,forward,slots,*operands[2:6])
            middle, = self._emit(capture,"swiglu",upper,scores)
            output, = self._emit(capture,"w2_paired",middle.reshape(self.slots,72,16),order,count,forward,slots,*operands[6:])
            return self._emit(capture,"fold",output)[0]
        encoded = self._emit(capture,"input",activation) if self.slots>=32 else self.quantizers.input(capture,activation)
        upper, = self._emit(capture, "w13_paired", *encoded, order, count, forward, slots, *operands[2:6])
        if str(self.slots//8) in os.getenv("FUSED_MIDDLE","").split(","):
            codes,scales,maxima = self._emit(capture,"middle",upper,scores)
        else:
            middle, = self._emit(capture,"swiglu",upper,scores)
            codes,scales,maxima=self.quantizers.middle(capture,middle)
        output, = self._emit(capture, "w2_paired", codes.reshape(self.slots, 72, 16), scales.reshape(self.slots, 72),
                             maxima.reshape(self.slots), order, count, forward, slots, *operands[6:])
        folded, = self._emit(capture, "fold", output)
        return folded


class BandedExperts:
    """Reuse expert weights across a physical batch with one route plan per band."""

    def __init__(self, device, aot, *, quantizer_width, reference=None, compact_reference=False, batch=32,
                 unified=False):
        if batch not in (32, 64, 96, 128) or (batch > 64 and not unified):
            raise ValueError("unsupported banded expert batch width")
        self.device = device
        self.compiled = {}
        self.batch, self.slots = batch, 8 * batch
        self.quantizers = BatchQuantizers(aot, batch, device, artifact_width=quantizer_width)
        self.reference = reference
        self.compact_reference = reference is not None and compact_reference
        self.unified = unified or batch == 64
        self.band_starts = (tuple(torch.tensor(start, dtype=torch.int32).to(device) for start in (0, 64))
                            if not self.unified else ())
        w2_pair = int(os.environ.get("INKLING_WIDE_ROUTE_WIDTH", "4")) if self.unified and batch == 128 else 4


        jobs = wide_plan_jobs(batch) if self.unified else (self.slots + 3 * 64) // 4
        self.plan_axes = dict(T=batch, K=8, N=jobs, Pair=4)
        w2_jobs = wide_plan_jobs(batch, w2_pair) if self.unified else jobs
        self.w2_plan_axes = dict(self.plan_axes, N=w2_jobs, Pair=w2_pair)

    def _emit(self, capture, label, kernel, operands, axes, **constexpr):
        if label == "w2_banded" and self.batch < 64:
            return emit_rows(self, capture, label, operands, axes)
        if label not in self.compiled:
            self.compiled[label] = compile_tcl(kernel, axes, *operands, device=self.device,
                                               constexpr=constexpr or None)
        return capture.emit(self.compiled[label], operands, label=label)

    def _project(self, capture, label, activation, plans, ids, weights, groups, *, input_tokens):
        plan_axes = self.plan_axes if input_tokens else self.w2_plan_axes
        axes = dict(plan_axes, J=8, E=128, I=self.batch if input_tokens else self.slots,
                    R=2304, G=groups, B=16, P=8)
        outputs = [self._emit(capture, label, upper_slots if input_tokens else grid_paired_slots, (*activation, *plan, *weights), axes,
                              pad_lookup=False, input_tokens=input_tokens, reuse_four_rows=axes["Pair"] == 8)[0]
                   for plan in plans]
        if len(outputs) == 1:
            return outputs[0]
        selected, = self._emit(capture, "expert_band_select", choose_expert_band, (*outputs, ids),
                               dict(T=self.batch, K=8, R=2304))
        return selected

    def _route(self, capture, activation, router, bias):
        groups = iter(self._route_group(capture, rows, router, bias) for rows in activation.split(32))
        scores, ids = next(groups)
        for next_scores, next_ids in groups:
            left, right = scores.shape[0], next_scores.shape[0]
            scores, ids = self._emit(capture, f"join_routes_b{left + right}", join_routes,
                                     (scores, ids, next_scores, next_ids), dict(T=left + right, L=left, R=right, K=8))
        return scores, ids

    def _route_group(self, capture, activation, router, bias):
        if self.reference is None:
            logits, = self._emit(capture, "router_projection", batch_router_projection, (activation, router),
                                 dict(T=32, D=2304, C=3, E=128, U=1024))
            return self._emit(capture, "expert_band_rank", route_scores, (logits, bias), dict(T=32, E=128, K=8))
        halves = []
        for rows in activation.split(16):
            logits, = self.reference._emit(capture, "router_projection", rows, router)
            if self.compact_reference:
                if "rank_only" not in self.compiled:
                    self.compiled["rank_only"] = compile_tcl(route_scores, dict(T=16, E=128, K=8), logits, bias,
                                                              device=self.device,
                                                              compiler_config=expert_compiler_config())
                halves.extend(capture.emit(self.compiled["rank_only"], (logits, bias), label="rank_only"))
            else:
                scores, order, _, forward, _ = self.reference._emit(capture, "rank_plan", logits, bias)
                halves.extend((scores, order, forward))
        if self.compact_reference:
            return self._emit(capture, "join_routes", join_routes, halves, dict(T=32, L=16, R=16, K=8))
        pair_width = self.reference.stages["rank_plan"][1]["Pair"]
        return self._emit(capture, "join_paired_routes", join_paired_routes, halves,
                          dict(T=32, U=16, N=128, K=8, Pair=pair_width))

    def _reference_epilogue(self, capture, label, activation, *additional):
        inputs = tuple(value.split(16) for value in (activation, *additional))
        halves = [self.reference._emit(capture, label, *operands)[0] for operands in zip(*inputs, strict=True)]
        rows = tuple(half.reshape(16, -1) for half in halves)
        joined = self._join_epilogue(capture, label, rows)
        return joined.reshape(self.batch, *halves[0].shape[1:])

    def _join_epilogue(self, capture, label, groups):
        def submit(_, _label, kernel, axes, operands, _device):
            return capture.run(f"join_{label}", kernel, axes, operands)

        return join_rows(groups, submit, capture.modules, self.device)

    def capture(self, capture, activation, operands):
        router, bias, *weights = operands
        scores, ids = self._route(capture, activation, router, bias)
        plans = []
        if self.unified:
            if self.w2_plan_axes["Pair"] == 8:
                axes = dict(T=self.batch, K=8, E=128, N4=self.plan_axes["N"], N8=self.w2_plan_axes["N"], Four=4, Eight=8)
                both = self._emit(capture, f"b{self.batch}_expert_plan_4_8", assign_wide_experts_4_and_8, (ids,), axes)
                plans.append(both[:4])
                w2_plans = [both[4:]]
            else:
                plans.append(self._emit(capture, f"b{self.batch}_expert_plan", assign_wide_experts, (ids,),
                                        dict(self.plan_axes, E=128), compact_on_core=wide_plan_uses_core(self.batch, 4)))
                w2_plans = plans
        else:
            w2_plans = plans
        for start in self.band_starts:
            order, count, encoded = self._emit(capture, "expert_band_plan", assign_expert_band, (ids, start),
                                               dict(self.plan_axes, Band=64))
            forward, reverse = self._emit(capture, "expert_band_indices", materialize_band_indices, (encoded,),
                                          self.plan_axes)
            plans.append((order, count, forward, reverse))
        encoded = self.quantizers.input(capture, activation)
        upper = self._project(capture, "w13_banded", encoded, plans, ids, weights[:4], 144, input_tokens=True)
        if self.reference is None or self.compact_reference:
            epilogue = (self._emit(capture, "swiglu", batch_middle, inputs, dict(T=32, K=8, R=2304, F=1152))[0]
                        for inputs in zip(upper.split(32), scores.split(32), strict=True))
            rows = tuple(value.reshape(32, 8 * 1152) for value in epilogue)
            middle = self._join_epilogue(capture, "swiglu", rows).reshape(self.batch, 8, 1152)
        else:
            middle = self._reference_epilogue(capture, "swiglu", upper, scores)
        codes, scales, maxima = self.quantizers.middle(capture, middle)
        encoded = codes.reshape(self.slots, 72, 16), scales.reshape(self.slots, 72), maxima.reshape(self.slots)
        lower = self._project(capture, "w2_banded", encoded, w2_plans, ids, weights[4:], 72, input_tokens=False)
        if self.reference is not None and not self.compact_reference:
            return self._reference_epilogue(capture, "fold", lower)
        folds = tuple(self._emit(capture, "fold", sum_paired_slots, (rows,), dict(T=32, K=8, R=2304))[0]
                      for rows in lower.split(32))
        return self._join_epilogue(capture, "fold", folds)


class SingleTokenExperts:
    """Project all eight selected NVFP4 experts together for one request."""

    def __init__(self, device, aot, quantizer_width):
        self.device = device
        self.quantizers = BatchQuantizers(aot, quantizer_width, device)
        self.single_w13 = None if os.environ.get("INKLING_ROUTE_QUANT") == "1" else load_single_w13(aot, device)
        self.single_w2 = (load_single_w2(aot, device)
                          if os.environ.get("INKLING_B1_W2_EXACT", "1") == "1" else None)
        self.projections = {}

    def _quantizer_input(self, capture, source):
        if self.quantizers.batch == 1:
            return source
        flattened = source.reshape(1, -1)
        duplicated, = capture.run("duplicate_quantizer_row", join_expert_blocks,
                                  dict(L=1, R=1, D=flattened.shape[1], Total=2), (flattened, flattened))
        return duplicated.reshape(2, *source.shape[1:])

    def _emit_projection(self, capture, filename, operands, label):
        if filename not in self.projections:
            from pathlib import Path
            from furiosa.torch._C import ir
            from furiosa.torch._module.runnable import Runnable
            image = ir.Runnable.deserialize(Path(__file__).with_name(filename).read_bytes())
            if image.expected_num_fusion != 8:
                raise ValueError(f"{label} requires fusion8")
            self.projections[filename] = Runnable(image).to(self.device)
        return capture.emit_runnable(self.projections[filename], operands, label)[0]

    def capture(self, capture, activation, operands, *, return_slots=False):
        if os.getenv("REGION")=="joint" and return_slots:
            name=os.getenv("MOE_PROGRAM","rumd")
            if name=="rumd":
                if os.environ.get("INKLING_MOE_ACT")=="bf16":
                    return self._emit_projection(capture,"a16.runnable",(activation,*operands),"mega_moe_bf16")
                return self._emit_projection(capture,"rumd.runnable",(activation,*operands),"mega_moe")
        gate, bias, *weights = operands
        if os.environ.get("INKLING_SDK6_SPLIT_ROUTE", "0") == "1":
            from sdk6_split import route_only
            from bounded_quant import bounded_prepare
            from quant_split import finish_quant
            scores,route=capture.run("route_only",route_only,dict(T=1,D=2304,C=3,E=128,U=1024,K=8),(activation,gate,bias))
            s4,i4,s6,i6,maximum=capture.run("route_prepare",bounded_prepare,dict(T=1,D=2304,G=144,B=16),(activation,))
            codes,scales=capture.run("route_finish",finish_quant,dict(T=1,D=2304,G=144,B=16),(activation,s4,i4,s6,i6,maximum))
        elif os.environ.get("INKLING_ROUTE_QUANT") == "1":
            if not hasattr(self,"route_quant_program"):
                from pathlib import Path
                from furiosa.torch._C import ir
                from furiosa.torch._module.runnable import Runnable
                b=Path(__file__).with_name("routequant.runnable").read_bytes()
                self.route_quant_program=Runnable(ir.Runnable.deserialize(b)).to(self.device)
            scores,route,codes,scales,maximum=capture.emit_runnable(self.route_quant_program,(activation,gate,bias),"routequant")
        else:
            scores, ids = capture.run("nvfp4_route", router_prepacked,
                                      dict(T=1, D=2304, E=128, K=8, C=3, U=1024), (activation, gate, bias))
            route = ids.reshape(8).to(dtype=torch.int32)
            if self.single_w13 is not None:
                codes, scales, maximum = quantize_single_w13(capture, self.single_w13, activation)
            else:
                encoded_input = self._quantizer_input(capture, activation)
                codes, scales, maximum = (tensor[:1] for tensor in self.quantizers.input(capture, encoded_input))
        if os.getenv("REGION")=="joint" and return_slots and os.getenv("MOE_PROGRAM")=="um":
            from pathlib import Path
            from furiosa.torch._C import ir
            from furiosa.torch._module.runnable import Runnable
            if "um" not in self.projections:
                self.projections["um"]=Runnable(ir.Runnable.deserialize(Path("mega/bin/um.runnable").read_bytes())).to(self.device)
            parts=capture.emit_runnable(self.projections["um"],(codes,scales,maximum,route,*weights[:4],scores),"mega_um")
            return self._emit_projection(capture,"fused-down-limited.runnable",(*parts,route,*weights[4:]),"fused_down")
        upper = self._emit_projection(capture, ("sdk6-reference-w13.runnable" if os.environ.get("INKLING_SDK6_W13", "vendor")=="reference" else "scaled-w13-1.runnable"),
                                      (codes, scales, maximum, route, *weights[:4]), "scaled_w13")
        if self.single_w2 is not None and os.environ.get("INKLING_MIDDLE_PREPARE") == "1":
            from prepare_middle import middle_prepare
            if middle_prepare not in self.projections:
                print("B1 swiglu_prepare capture active", file=__import__("sys").stderr, flush=True)
                self.projections[middle_prepare] = True
            if os.getenv("INK_MIDDLE")=="1":
                from pathlib import Path
                from furiosa.torch._C import ir
                from furiosa.torch._module.runnable import Runnable
                image_name = "merged-middle-prepare.runnable"
                if image_name not in self.projections:
                    img = ir.Runnable.deserialize(Path(__file__).with_name(image_name).read_bytes())
                    assert img.expected_num_fusion==8
                    self.projections[image_name] = Runnable(img).to(self.device)
                params = capture.emit_runnable(self.projections[image_name],(upper,scores),"merged_middle")
            else:
                params = capture.run("swiglu_prepare", middle_prepare, dict(T=1,K=8,R=2304,F=1152,G=72,B=16), (upper,scores))
            if os.getenv("INK_DOWN")=="1":
                lower = self._emit_projection(capture,"fused-down-limited.runnable",(*params,route,*weights[4:]),"fused_down")
                if return_slots:
                    return lower
                folded, = capture.run("ordered_expert_sum",sum_paired_slots,dict(T=1,K=8,R=2304),(lower,))
                return folded
            c, sc = capture.emit_runnable(self.single_w2[1], params, "w2_finish")
            codes, scales, maximum = c.reshape(1,8,72,16), sc.reshape(1,8,72), params[-1].reshape(1,8)
        else:
            middle, = capture.run("swiglu", batch_middle, dict(T=1, K=8, R=2304, F=1152), (upper, scores))
            if self.single_w2 is not None:
                codes, scales, maximum = quantize_single_w2(capture, self.single_w2, middle)
            else:
                encoded_middle = self._quantizer_input(capture, middle)
                codes, scales, maximum = (tensor[:1] for tensor in self.quantizers.middle(capture, encoded_middle))
        weight, weight_scale, weight_max, reciprocal = weights[4:]
        operands = (codes, scales, maximum, route, weight.reshape(128, 36, 72, 16, 32),
                    weight_scale.reshape(128, 36, 72, 64), weight_max, reciprocal)
        lower = self._emit_projection(capture, "cut-w2-repck64.runnable", operands, "w2_row64")
        if return_slots:
            return lower
        folded, = capture.run("ordered_expert_sum", sum_paired_slots, dict(T=1, K=8, R=2304), (lower,))
        return folded
