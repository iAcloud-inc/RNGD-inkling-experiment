import torch

def reorder(weight,groups):
    assert weight.ndim==2 and weight.shape[0] in (6560,8608)
    assert groups in (2,8)
    rows=weight.cpu()
    def block(begin,end):
        return rows[begin:end].reshape(groups,-1,rows.shape[-1])
    grouped=[block(0,3072),block(3072,3456),block(3456,3480),block(3480,3488),block(3488,6560)]
    if rows.shape[0]==8608:grouped.extend((block(6560,7584),block(7584,8608)))
    return torch.cat(grouped,dim=1).reshape(weight.shape).contiguous().to(weight.device)
