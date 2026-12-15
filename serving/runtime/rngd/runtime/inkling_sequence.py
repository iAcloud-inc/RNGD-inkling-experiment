from __future__ import annotations

from dataclasses import dataclass

import furiosa.tcl as tcl
from furiosa.kernels.common.tensor import typecast
from furiosa.torch._C import ir, module
from furiosa.torch import get_dram_shape as _get_dram_shape
import torch

from device_head import compile_tcl
import inkling_experts as experts


def _layout(tensor):
    return _get_dram_shape(tensor) or ir.FlatDramShape.new_as_broadcast_strided(
        tensor.shape, tensor.stride(), tensor.dtype,
    )


@tcl.kernel
def _route_id_cast(ids: i16[K]) -> i32[K]:
    return typecast(ids, tcl.i32)


@dataclass(frozen=True)
class View:
    capture: "Capture"
    node: int
    layout: ir.FlatDramShape

    @property
    def shape(self):
        return tuple(self.layout.host_sizes)

    @property
    def ndim(self):
        return len(self.layout.host_sizes)

    @property
    def dtype(self):
        return self.layout.dtype

    @property
    def device(self):
        return self.capture.device

    def stride(self):
        return tuple(self.layout.host_strides)

    def metadata(self):
        return torch.empty_strided(self.shape, self.stride(), dtype=self.dtype, device="meta")

    def reshape(self, *shape):
        tensor = self.metadata().view(*shape)
        node = self.capture.view(self, tensor.shape, tensor.stride(), 0)
        return node

    def __getitem__(self, index):
        if not isinstance(index, (int, slice)) or isinstance(index, slice) and index.step not in (None, 1):
            raise TypeError("sequence views support leading-axis indices and contiguous slices")
        tensor = self.metadata()[index]
        return self.capture.view(self, tensor.shape, tensor.stride(), tensor.storage_offset())

    def split(self, width):
        return tuple(self[start:start + width] for start in range(0, self.shape[0], width))

    def to(self, *, dtype):
        if dtype == torch.int32 and self.dtype == torch.int16 and len(self.shape) == 1:
            return self.capture.run("route_id_cast", _route_id_cast, {"K": self.shape[0]}, (self,))[0]
        raise TypeError("unsupported sequence tensor cast")


class Capture:
    def __init__(self, modules, device):
        self.builder = module._RunnableSequenceBuilder()
        self.device = device
        self.modules = modules
        self.launches = 0
        self.labels = []
        self.constants = {}

    def input(self, index, tensor):
        return View(self, self.builder.placeholder(index), _layout(tensor))

    def inputs(self, operands):
        return tuple(self.input(i, value) for i, value in enumerate(operands))

    def view(self, value, sizes, strides, offset_elements):
        if not value.layout.is_broadcast():
            raise ValueError("single-chip sequence views require broadcast DRAM shapes")
        layout = ir.FlatDramShape.new_as_broadcast_strided(sizes, strides, value.dtype)
        node = self.builder.slice(value.node, offset_elements * value.dtype.itemsize, layout)
        return View(self, node, layout)

    def constant(self, tensor):
        key = id(tensor)
        if key not in self.constants:
            self.constants[key] = (tensor, self.builder.const_tensor(tensor))
        return self.constants[key][1]

    def tensor(self, value):
        if isinstance(value, View):
            return value
        return View(self, self.constant(value), _layout(value))

    def run(self, name, kernel, axes, args):
        key = kernel, tuple(sorted(axes.items()))
        if key not in self.modules:
            projection = (
                experts.mx_decode, experts.project_independent_slots, experts.project_shared_slots,
            )
            config = None if kernel in projection else experts.expert_compiler_config()
            self.modules[key] = compile_tcl(
                kernel, axes, *args, device=self.device, compiler_config=config,
            )
        return self.emit(self.modules[key], args, label=name)

    def emit(self, compiled, operands, *, label="tcl"):
        inner = compiled.runnable._inner
        weights = compiled.module_weight
        operands = tuple(self.tensor(value) for value in operands)
        examples = tuple(value.metadata() for value in operands)
        flat = weights.flatten_inputs(examples, {})
        nodes = {id(example): value for example, value in zip(examples, operands, strict=True)}
        for weight in weights.weights:
            nodes[id(weight)] = self.tensor(weight)
        flat_values = [nodes[id(tensor)] for tensor in flat]
        flat_nodes = [value.node for value in flat_values]
        outputs = self._launch(inner, flat_nodes, label)
        reconstruct = compiled.output_reconstructor
        def passthrough(pair):
            target = pair.target_tensor
            return self.view(flat_values[pair.input_idx], target.shape, target.stride(),
                             pair.offset_src_to_dst // target.element_size())
        def zero(meta):
            tensor = torch.empty_strided(meta.shape, meta.stride(), dtype=meta.dtype, device=self.device)
            return self.tensor(tensor)
        return weights.unflatten_outputs(
            reconstruct(outputs, passthrough, zero),
        )

    def emit_runnable(self, runnable, args, label):
        inputs = [self.tensor(value) for value in args]
        for layout, value in zip(runnable.input_dram_shapes, inputs, strict=True):
            if tuple(layout.host_sizes) != value.shape or layout.dtype != value.dtype:
                raise ValueError(f"incompatible serialized quantizer operands for {label}")
        return self._launch(runnable._inner, [value.node for value in inputs], label)

    def _launch(self, inner, nodes, label):
        launch = self.builder.runnable(inner.binary, inner.weight, inner.stacks,
                                       inner._flattened_params, nodes, inner)
        self.launches += 1
        self.labels.append(label)
        return [View(self, self.builder.getitem(launch, i), layout)
                for i, layout in enumerate(inner.output_dram_shapes)]

    def finish(self, outputs):
        self.builder.output([value.node for value in outputs])
        return self.builder.build()


def build_nvfp4(modules, activation, operands, device):
    cap = Capture(modules, device)
    logical_activation, *logical_weights = cap.inputs((activation, *operands))

    def record(cache, label, kernel, axes, args, target):
        return cap.run(label, kernel, axes, args)

    output = experts.forward_experts(
        modules, logical_activation, tuple(logical_weights), nvfp4=True, device=device, submit=record,
    )
    return cap.finish([output]), cap.launches
