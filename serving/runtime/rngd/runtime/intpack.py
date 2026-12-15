import torch,numpy as np
def intpack(w,s,gain,lut,device):
    raw=w.cpu().view(torch.uint8).numpy()
    scales=s.cpu().view(torch.uint8).numpy().reshape(raw.shape[:-1])
    e,r=raw.shape[:2]
    quant=torch.empty((e,r,raw.shape[-2]*16),dtype=torch.int8)
    coeff=torch.empty((e,r),dtype=torch.bfloat16)
    gain=gain.reshape(e,1).float()
    for i in range(0,e,2):
        keys=(scales[i:i+2,...,None].astype(np.uint16)<<8)|raw[i:i+2]
        restored=torch.from_numpy(lut[keys].view(np.uint8)).view(torch.bfloat16).reshape(-1,r,quant.shape[2]).float()
        step=restored.abs().amax(-1).clamp_min_(1.e-8).div_(127.)
        coeff[i:i+2].copy_(step*gain[i:i+2])
        quant[i:i+2].copy_(restored.div_(step.unsqueeze(-1)).round_().clamp_(-127,127))
    if not torch.isfinite(coeff).all():raise ValueError("nonfinite INT8 scale")
    return quant.to(device),coeff.to(device)
