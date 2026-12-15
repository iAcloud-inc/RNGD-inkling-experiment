from __future__ import annotations
import torch
import numpy as np
import furiosa.tcl as tcl

def pack_w2(weight,scale):
    e,r,g,p=weight.shape
    lanes=64
    tiles=r//lanes
    if r%lanes or p!=8 or g!=72:
        raise ValueError(f'unexpected NVFP4 W2 storage {weight.shape}')
    packed=np.empty((e,tiles,g,2*p,lanes//2),dtype=np.uint8)
    for start in range(0,e,4):
        src=weight[start:start+4].numpy().reshape(-1,tiles,lanes,g,p)
        even=src[:,:,::2].transpose(0,1,3,4,2)
        odd=src[:,:,1::2].transpose(0,1,3,4,2)
        dst=packed[start:start+4]
        dst[:,:,:,::2]=(even&15)|(odd<<4)
        dst[:,:,:,1::2]=(even>>4)|(odd&240)
    scales=scale.reshape(e,tiles,lanes,g).transpose(2,3).contiguous()
    return torch.from_numpy(packed).reshape_as(weight),scales.reshape_as(scale)

@tcl.tensor_operation
def reorder(x,axes):
    return tcl.commit.permute(tcl.fetch(x),axes)

from furiosa.kernels.common.tensor import table_lookup,typecast

_E2M1_E4M3 = (0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C)
_E2M1_E4M3 = _E2M1_E4M3 + tuple(value | 0x80 for value in _E2M1_E4M3)
_PAIR_RAW = tuple(_E2M1_E4M3[i & 15] | (_E2M1_E4M3[i >> 4] << 8) for i in range(256))
_PAIR_LUT = [value - 65536 if value >= 32768 else value for value in _PAIR_RAW]


@tcl.kernel
def decode_selected(raw:u8[J,R,G,P], scale:f8_e4[J,R,G], B:tcl.Axis) -> (f8_e4[J,R,G,B],bf16[J,R,G]):
    H=tcl.Axis(R.size.div_exact(64))
    L=tcl.Axis(64)
    A=tcl.Axis(32)
    Table=tcl.Axis(256)
    lut:i16[Table]=tcl.vector(_PAIR_LUT)
    rows:u8[J,H,G,B,A]=tcl.reshape(raw)
    bits:f8_e4[J,H,G,B,A]=tcl.transmute(rows,element_type=tcl.f8_e4)
    pairs:i16[J,H,G,B,A]=table_lookup(bits,lut)
    codes:f8_e4[J,H,G,B,L]=tcl.transmute(pairs,element_type=tcl.f8_e4,output_axis=L)
    ordered:f8_e4[J,H,L,G,B]=reorder(codes,[J,H,L,G,B])
    result:f8_e4[J,R,G,B]=tcl.reshape(ordered)
    sc:f8_e4[J,H,G,L]=tcl.reshape(scale)
    perm:f8_e4[J,H,L,G]=reorder(sc,[J,H,L,G])
    restored:f8_e4[J,R,G]=tcl.reshape(perm)
    return result,typecast(restored,tcl.bf16)
