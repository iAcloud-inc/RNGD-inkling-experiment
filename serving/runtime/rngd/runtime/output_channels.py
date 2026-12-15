import json,torch
def select(w,k,method,root):
    assert w.ndim==3 and tuple(w.shape)==(2,100096,2304)
    if not method:
        ids=torch.tensor(json.loads((root/'channels.json').read_text())[:k],dtype=torch.int16)
        return ids,w.cpu().index_select(2,ids.long())
    raise ValueError("Unsupported output projection configuration")
