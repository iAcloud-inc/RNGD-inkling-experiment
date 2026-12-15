from __future__ import annotations

from pathlib import Path
import torch
from furiosa.torch._C import ir
from furiosa.torch._module.runnable import Runnable


def upward_bfloat16(values):
    nearest=values.to(torch.bfloat16)
    return torch.where(nearest.float()<values,(nearest.view(torch.int16)+1).view(torch.bfloat16),nearest)


class ScreenedHead:
    def __init__(self,host_weight,exact_weight,device,aot):
        nrows,width,per_tile=200192,2304,128
        if host_weight.device.type!='cpu' or host_weight.dtype!=torch.bfloat16 or host_weight.shape[0]<nrows or host_weight.shape[1]!=width:
            raise ValueError('B1 screening requires the original BF16 LM head')
        code=torch.empty((nrows,width),dtype=torch.float8_e4m3fn)
        scale=torch.empty(nrows,dtype=torch.bfloat16)
        residual=torch.empty(nrows//per_tile,dtype=torch.bfloat16)
        norm=torch.empty_like(residual)
        for start in range(0,nrows,per_tile*16):
            stop=min(start+per_tile*16,nrows)
            weight=host_weight[start:stop]
            power=torch.ceil(torch.log2(weight.float().abs().amax(1).clamp_min(1.e-30)/448))
            factor=(2.0**power).bfloat16()
            quant=(weight/factor[:,None]).to(torch.float8_e4m3fn)
            approx=quant.float()*factor.float()[:,None]
            err=(weight.float()-approx).norm(dim=1).reshape(-1,per_tile).amax(1)
            mag=approx.norm(dim=1).reshape(-1,per_tile).amax(1)
            if not torch.isfinite(err).all() or not torch.isfinite(mag).all():
                raise ValueError('B1 screening requires finite head weights and scales')
            code[start:stop]=quant
            scale[start:stop]=factor
            residual[start//per_tile:stop//per_tile]=upward_bfloat16(err)
            norm[start//per_tile:stop//per_tile]=upward_bfloat16(mag)
        self.filter_weights=tuple(t.to(device) for t in (code.reshape(2,nrows//2,width),scale.reshape(2,-1),residual,norm))
        self.original=exact_weight.reshape(nrows//per_tile,per_tile,width)
        self.device=device
        def load(kind):
            blob=Path(aot)/'b1_head'/f'{kind}-seed-200192-128.runnable'
            native=ir.Runnable.deserialize(blob.read_bytes())
            if native.expected_num_fusion!=8:raise ValueError(blob)
            return Runnable(native).to(device)
        self.screen,self.refine=load('screen'),load('refine')
        self.standalone=None

    def emit(self,cap,hidden):
        upper,seed=cap.emit_runnable(self.screen,(hidden,*self.filter_weights),'head_fp8_bounds')
        token,_=cap.emit_runnable(self.refine,(hidden,self.original,upper,seed),'head_bf16_refine')
        return token

    def __call__(self,hidden):
        if self.standalone is None:
            from inkling_sequence import Capture
            cap=Capture({},self.device)
            x,=cap.inputs([hidden])
            self.standalone=cap.finish([self.emit(cap,x)])
        return self.standalone.run([hidden])[0]
