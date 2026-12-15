from __future__ import annotations
import furiosa.tcl as tcl
import torch
import os
import inkling_profile as profile
from inkling_compile import compile_tcl_module
from furiosa.kernels.common.logit_softcap import logit_softcap
from furiosa.kernels.common.naive.argmax import _reduce_max_f, _subf, _select_index_where_max, _reduce_min_i
from furiosa.kernels.common.tensor import typecast
from lm_head_projection import head_shard


@tcl.kernel
def select_token(padded: bf16[T,C,V], Total: tcl.Axis, Real: tcl.Axis) -> i32[T]:
    flat: bf16[T,Total] = tcl.reshape(padded)
    real: bf16[T,Real] = tcl.slice(flat, Total, 0)
    widened: f32[T,Real] = typecast(real,tcl.f32)
    capped: f32[T,Real] = logit_softcap(widened,30.0)
    maximum: f32[T] = _reduce_max_f(capped,[Real])
    difference: f32[T,Real] = _subf(capped,maximum)
    indices: i32[Real] = tcl.arange(Real)
    masked: i32[T,Real] = _select_index_where_max(difference,indices,Real.size)
    picked: i32[T] = _reduce_min_i(masked,[Real])
    return picked


def compile_tcl(kernel, dims, *args, device, constexpr=None, compiler_config=None):
    compiled = compile_tcl_module(kernel, dims, args, constexpr=constexpr, compiler_config=compiler_config)
    return profile.call("program_load", compiled.to, device)


@tcl.kernel
def project_and_select(
    hidden: bf16[T,D], weight: bf16[C,V,D], Total: tcl.Axis, Real: tcl.Axis,
) -> i32[T]:
    logits: bf16[T,C,V] = head_shard(hidden, weight)
    return select_token(logits, Total, Real)


class GreedyHead:
    def __init__(self, weight, device, rows=200058):
        self.rows = rows
        self.padded = ((rows+511)//512)*512
        self.weight = weight[:self.padded].reshape(2, self.padded//2, 2304).contiguous().to(device)
        self.device = device
        self.modules = {}
        self.sampling_modules = {}
        self.screened = None
        if os.environ.get("INKLING_SCREENED_B1_HEAD") == "1" and rows == 200058:
            from screened_head import ScreenedHead
            self.screened = ScreenedHead(weight,self.weight,device,os.environ["INKLING_AOT_DIR"])


    def __call__(self, hidden):
        width = hidden.shape[0]
        if self.screened is not None and width==1:
            return profile.call("lm_head_greedy",self.screened,hidden,device=self.device)
        self.prepare(width, hidden)
        profile.count("lm_head_weight_bytes_logical", self.weight.numel() * self.weight.element_size())
        return profile.call("lm_head_greedy", self.modules[width], hidden, self.weight, device=self.device)[0]

    def prepare(self, width, hidden=None):
        if width not in self.modules:
            dims = dict(T=width, D=2304, C=2, V=self.padded//2, Total=self.padded, Real=self.rows)
            if hidden is None:
                hidden = torch.empty(width, dims["D"], dtype=torch.bfloat16)
            self.modules[width] = compile_tcl(
                project_and_select, dims, hidden, self.weight, device=self.device,
            )


@tcl.kernel
def shard_select(hidden:bf16[T,D],weight:bf16[C,V,D],Total:tcl.Axis,Real:tcl.Axis)->i32[T]:
    L=tcl.Axis(Real.size.div_exact(2))
    logits:bf16[T,C,V]=head_shard(hidden,weight)
    flat:bf16[T,Total]=tcl.reshape(logits)
    valid:bf16[T,Real]=tcl.slice(flat,Total,0)
    panel:bf16[T,C,L]=tcl.reshape(valid)
    wide:f32[T,C,L]=typecast(panel,tcl.f32)
    capped:f32[T,C,L]=logit_softcap(wide,30.0)
    best:f32[T,C]=_reduce_max_f(capped,[L])
    peak:f32[T]=_reduce_max_f(best,[C])
    gap:f32[T,C,L]=_subf(capped,peak)
    indices:i32[Real]=tcl.arange(Real)
    idx:i32[C,L]=tcl.reshape(indices)
    hits:i32[T,C,L]=_select_index_where_max(gap,idx,Real.size)
    local:i32[T,C]=_reduce_min_i(hits,[L])
    result:i32[T]=_reduce_min_i(local,[C])
    return result
