import torch
def aligned(weight,mode):
    assert weight.ndim==2 and weight.shape[0] in (6560,8608)
    data=weight.cpu()
    def part(lo,hi):
        return data[lo:hi].reshape(8,-1,data.shape[-1])
    chunks=[part(0,3072),part(3488,6560)]
    if weight.shape[0]==8608:chunks.extend([part(6560,7584),part(7584,8608)])
    chunks.extend([part(3072,3456),part(3456,3480),part(3480,3488)])
    if mode=='pitch29':
        if weight.shape[0]==6560:chunks.append(data.new_zeros(8,12,data.shape[-1]))
    elif not mode.startswith('order'):
        chunks.append(data.new_zeros(8,12,data.shape[-1]))
    return torch.cat(chunks,dim=1).reshape(-1,data.shape[-1]).contiguous().to(weight.device)
