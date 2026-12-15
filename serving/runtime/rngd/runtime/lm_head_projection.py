from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.kernels.common.contract import einsum_dpe_typed

@tcl.kernel
def head_shard(x: bf16[T,D], weights: bf16[C,V,D]) -> bf16[T,C,V]:
    layout=tcl.context(layout={tcl.Cluster:C})
    out: bf16[T,C,V] = einsum_dpe_typed(x,weights,[T,C,V],tcl.bf16,compiler_hints=layout)
    return out
