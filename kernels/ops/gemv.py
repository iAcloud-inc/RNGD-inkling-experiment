from __future__ import annotations

import furiosa.tcl as tcl

from furiosa.kernels.common.math import binary_mul,reduce_sum

from furiosa.kernels.common.tensor import typecast

from fastm import einsum_dpe_typed

from screened_head_kernels import _quant

@tcl.tensor_operation
def decode_int(a):
    return tcl.commit.typecast(tcl.operation.to_float(a),tcl.bf16)

@tcl.tensor_operation
def cast_int(a):
    return tcl.operation.to_float(a)

@tcl.kernel
def direct(x:bf16[D],w:bf16[M,D])->bf16[M]:
    return einsum_dpe_typed(x,w,[M],tcl.bf16)

@tcl.kernel
def block(x:bf16[D],w:bf16[M,D],Groups:tcl.Axis,N:tcl.Axis)->bf16[M]:
    C=tcl.Axis(2)
    mat:bf16[C,Groups,N,D]=tcl.reshape(w)
    hint=tcl.compiler_hints(layout={tcl.Cluster:C,tcl.Partitioning:[Groups]},heuristic_hint={'broadcast_missing_partitioning_slots':True})
    out:bf16[C,Groups,N]=einsum_dpe_typed(x,mat,[C,Groups,N],tcl.bf16,compiler_hints=hint)
    val:bf16[M]=tcl.reshape(out)
    return val

@tcl.kernel
def fpw(x:bf16[D],w:f8_e4[M,D],gain:bf16[M])->bf16[M]:
    mat:bf16[M,D]=typecast(w,tcl.bf16)
    out:f32[M]=einsum_dpe_typed(x,mat,[M],tcl.f32)
    return binary_mul(out,gain,output_type=tcl.bf16)

@tcl.kernel
def fp(x:bf16[D],w:f8_e4[M,D],gain:bf16[M])->bf16[M]:
    v:f8_e4[D]=_quant(x)
    out:f32[M]=einsum_dpe_typed(v,w,[M],tcl.f32)
    return binary_mul(out,gain,output_type=tcl.bf16)

@tcl.kernel
def intw(x:bf16[D],w:i8[M,D],gain:bf16[M])->bf16[M]:
    mat:bf16[M,D]=decode_int(w)
    out:f32[M]=einsum_dpe_typed(x,mat,[M],tcl.f32)
    return binary_mul(out,gain,output_type=tcl.bf16)

@tcl.kernel
def dual(x:bf16[D],w:f8_e4[M,D],gain:bf16[M])->bf16[M]:
    v:f8_e4[D]=_quant(x)
    C=tcl.Axis(2)
    N=tcl.Axis(M.size.div_exact(2))
    mat:f8_e4[C,N,D]=tcl.reshape(w)
    hint=tcl.context(layout={tcl.Cluster:C})
    raw:f32[C,N]=einsum_dpe_typed(v,mat,[C,N],tcl.f32,compiler_hints=hint)
    out:f32[M]=tcl.reshape(raw)
    return binary_mul(out,gain,output_type=tcl.bf16)

@tcl.tensor_operation
def range_factor(x,axis):
    ab=tcl.operation.absf(x)
    peak=tcl.operation.reduce(ab,axes=[axis],op=tcl.Maxf)
    return tcl.operation.mulf(tcl.operation.maxf(peak,1.e-12),0.007874015748031496)

@tcl.tensor_operation
def as_int(x,scale):
    ratio=tcl.operation.divf(x,scale)
    fixed=tcl.operation.to_int(ratio)
    return tcl.commit.typecast(fixed,tcl.i8)

@tcl.tensor_operation
def undo_int(raw,s,g):
    result=tcl.operation.mulf(tcl.operation.mulf(tcl.operation.to_float(raw),s),g)
    return tcl.commit.typecast(result,tcl.bf16)

@tcl.kernel
def intdot(x:bf16[D],w:i8[M,D],gain:bf16[M])->bf16[M]:
    norm:tcl.Tensor[tcl.f32,[]]=range_factor(x,D)
    q:i8[D]=as_int(x,norm)
    z:i32[M]=einsum_dpe_typed(q,w,[M],tcl.i32)
    y:bf16[M]=undo_int(z,norm,gain)
    return y

@tcl.kernel
def intdual(x:bf16[D],w:i8[M,D],gain:bf16[M])->bf16[M]:
    norm:tcl.Tensor[tcl.f32,[]]=range_factor(x,D)
    q:i8[D]=as_int(x,norm)
    C=tcl.Axis(2)
    N=tcl.Axis(M.size.div_exact(2))
    mat:i8[C,N,D]=tcl.reshape(w)
    hint=tcl.context(layout={tcl.Cluster:C})
    raw:i32[C,N]=einsum_dpe_typed(q,mat,[C,N],tcl.i32,compiler_hints=hint)
    z:i32[M]=tcl.reshape(raw)
    y:bf16[M]=undo_int(z,norm,gain)
    return y

