import torch
from furiosa.tcl.kernel import specialize_kernel
from furiosa.torch._module.runnable import CompileModule
from furiosa.torch._module.kernel import TclFunction as TclModule

import inkling_profile as profile


class TupleResults(torch.nn.Module):
    def __init__(self, definition):
        super().__init__()
        self.kernel = TclModule(definition)

    def forward(self, *args):
        outputs = self.kernel(*args)
        if isinstance(outputs, torch.Tensor):
            return (outputs,)
        return tuple(outputs)


def export_tcl(kernel, axes, operands, *, constexpr=None):
    """Bind physical axes and export with stride-matched CPU metadata examples."""
    examples = tuple(torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device="cpu") for t in operands)
    definition = specialize_kernel(kernel, axes, constexpr=constexpr)
    return torch.export.export(TupleResults(definition), examples, strict=False)


def compile_tcl_module(kernel, axes, operands, *, constexpr=None, compiler_config=None, bucket=None):
    """Compile before loading, preserving the SDK's mutable-input and output ABI."""
    name = getattr(kernel, "__name__", type(kernel).__name__)
    with profile.compiling(kernel, width=axes.get("B", axes.get("T")), bucket=bucket):
        with profile.span("tcl_export"):
            graph = export_tcl(kernel, axes, operands, constexpr=constexpr)
        from sdk6_prebuilt import key,load
        path=key(kernel,axes,constexpr,operands,compiler_config)
        definition=specialize_kernel(kernel,axes,constexpr=constexpr)
        module=load(path,graph,definition,compiler_config)
        if module is not None:
            return module
        import time
        from sdk6_collect_aot import capture
        started=time.monotonic()
        with profile.span("sdk_compile"):
            compiled=CompileModule.from_exported(graph, compiler_config=compiler_config, task_name=f"inkling:{name}")
        capture(kernel,axes,constexpr,operands,compiler_config,definition,graph,compiled,time.monotonic()-started)
        return compiled
