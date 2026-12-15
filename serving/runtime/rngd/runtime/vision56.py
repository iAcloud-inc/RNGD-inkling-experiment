from pathlib import Path
import time,os,json,hashlib,re
import torch
import torch.nn.functional as F
import furiosa.torch as ft
from furiosa.torch._module.runnable import Runnable
from furiosa.torch._C import ir
from safetensors import safe_open
from inkling_sequence import Capture
ROOT=Path(os.getenv("INK_VISION_ROOT","serving")).resolve()
BF=torch.bfloat16

def weights(folder="checkpoint"):
    with safe_open(str(Path(folder)/'model-00001-of-00001.safetensors'),framework='pt',device='cpu') as f:
        return {k[13:]:f.get_tensor(k) for k in f.keys() if k.startswith('model.visual.')}

def blockweights(w,i):
    b=f'backbone.layers.{i}.'
    def pair(s):
        return [w[b+s+'.weight'],w[b+s+'.bias']]
    a=pair('ln_1')
    for name in ['q','k','v']:
        u,v=pair('self_attn.'+name+'_proj')
        a.extend([u.view(16,64,1024),v.view(16,64)])
    u,v=pair('self_attn.out_proj')
    return a+[u.view(1024,16,64),v,w[b+'ls_1.gamma'],*pair('ln_2'),*pair('mlp.c_fc'),*pair('mlp.c_proj'),w[b+'ls_2.gamma']]

def patchweights(w):
    return [w['backbone.embeddings.patch_embedding.weight'],w['backbone.ln_pre.weight'],w['backbone.ln_pre.bias']]

def inputs50(rgb,w):
    h0,w0,_=rgb.shape
    h,width=(h0+39)//40,(w0+39)//40
    assert 1<=h*width<=1023 and rgb.dtype==torch.uint8
    ht,wt=h*2,width*2
    n=ht*wt+1
    limit=((n+127)//128)*128 if os.getenv("V56_BUCKETS","1")=="1" else (256 if n<=256 else 1024)
    if n>1024:
        limit=next(z for z in (1536,2048,3072,4096)if z>=n)
    pix=torch.full((ht*20,wt*20,3),-1.)
    pix[:h0,:w0]=rgb.float()
    mean=torch.tensor([.48145466,.4578275,.40821073])
    std0=torch.tensor([.26862954,.2613026,.2757771])
    std=torch.tensor([.26862954,.26130258,.27577711])
    px=(((pix/255-mean)/std0).bfloat16().float()*std+mean)*2-1
    patches=torch.zeros(limit,1200,dtype=BF)
    patches[1:n]=px.reshape(ht,20,wt,20,3).permute(0,2,1,3,4).reshape(-1,1200)
    b='backbone.embeddings.'
    pos=torch.zeros(limit,1024,dtype=BF)
    pos[0]=w[b+'class_embedding'].flatten()+w[b+'cls_position_embedding'].flatten()
    grid=w[b+'position_embedding'].view(32,32,1024).permute(2,0,1).unsqueeze(0)
    pos[1:n]=F.interpolate(grid.float(),(ht,wt),mode='bilinear',align_corners=False).flatten(2)[0].T
    idx=torch.zeros(((limit+255)//256)*256,dtype=torch.int32)
    idx[:n-1]=torch.arange(1,n).reshape(h,2,width,2).permute(0,2,1,3).flatten()
    x=torch.arange(n-1)%wt+1
    y=torch.arange(n-1)//wt+1
    inv=torch.tensor([10000.0**(-i/64) for i in range(0,64,4)])
    angle=torch.zeros(limit,32)
    angle[1:n]=torch.cat((x[:,None]*inv,y[:,None]*inv),1)
    mask=torch.zeros(limit)
    mask[n:]=-1e9
    return [patches,pos,angle.cos(),angle.sin(),-angle.sin(),mask,idx],n

def reference(w,sample,n):
    p,pos,c,s,_,mask,idx=sample
    limit=len(p)
    wp,g,b=patchweights(w)
    def ln(x,w,b):return F.layer_norm(x.float(),[1024],w.float(),b.float(),1e-5).bfloat16()
    x=ln(F.linear(p,wp)+pos,g,b)
    def rotate(a):
        u,v=a.float().view(limit,16,32,2).unbind(-1)
        return torch.stack([u*c[:,None]-v*s[:,None],v*c[:,None]+u*s[:,None]],-1).flatten(-2).bfloat16()
    layers=[x]
    for i in range(23):
        n1,b1,qw,qb,kw,kb,vw,vb,ow,ob,g1,n2,b2,wi,bi,wo,bo,g2=blockweights(w,i)
        z=ln(x,n1,b1)
        def linear(u,b):return F.linear(z,u.flatten(0,1),b.flatten()).view(limit,16,64)
        q,k,v=rotate(linear(qw,qb)),rotate(linear(kw,kb)),linear(vw,vb)
        def attend(m):
            return F.scaled_dot_product_attention(q.float().transpose(0,1),k.float().transpose(0,1),v.float().transpose(0,1),attn_mask=m).transpose(0,1).contiguous().bfloat16()
        a=attend(mask)
        if i==0:
            cm=torch.zeros(limit,limit).masked_fill(torch.ones(limit,limit,dtype=torch.bool).triu(1),-1e9)+mask
            attention=(q,k,v,mask,a,cm,attend(cm))
        r=x+F.linear(a.flatten(1),ow.flatten(1),ob)*g1
        x=r+F.linear(F.gelu(F.linear(ln(r,n2,b2),wi,bi)),wo,bo)*g2
        layers.append(x)
    pool=x[idx.long()].view(-1,4096)
    proj=F.linear(F.gelu(F.linear(pool,w['proj_in.weight'])),w['proj_out.weight'])
    return layers,pool,proj,attention

def program(name,dev):
    return Runnable(ir.Runnable.deserialize((ROOT/'bin'/(name+'.runnable')).read_bytes())).to(dev)

class Vision:
    def __init__(self,dev,folder='checkpoint'):
        self.device=dev
        w=weights(folder)
        self.w={k:v for k,v in w.items() if 'embeddings.' in k}
        assert len(w)==422,len(w)
        self.fixed=[x.contiguous().to(dev) for x in [*patchweights(w),*[a for i in range(23) for a in blockweights(w,i)],w['proj_in.weight'],w['proj_out.weight']]]
        self.fn={}
        self.seqs={}
    def select(self,n):
        self.names=[f'patch50_{n}']+[f'block50_{n}']*23+[f'join50_{n}']
        for key in set(self.names):
            if key not in self.fn:self.fn[key]=program(key,self.device)
    def data(self,sample):
        return [x.contiguous().to(self.device) for x in sample]+self.fixed
    def record(self,data,observe=False):
        self.select(data[0].shape[0])
        cap=Capture({},self.device)
        p,pos,c,s,ms,mask,idx,wp,gn,bn,*rest=cap.inputs(data)
        def emit(i,args):
            key=self.names[i]
            return cap.emit_runnable(self.fn[key],args,key)[0]
        x=emit(0,[p,wp,pos,gn,bn])
        stages=[x]
        for i in range(23):
            x=emit(i+1,[x,c,s,ms,mask,*rest[i*18:(i+1)*18]])
            stages.append(x)
        out=emit(-1,[x,idx,*rest[-2:]])
        return cap.finish(stages+[out] if observe else [out])
    def forward(self,sample):
        data=self.data(sample)
        n=len(sample[0])
        if n not in self.seqs:self.seqs[n]=self.record(data)
        self.seq=self.seqs[n]
        self.select(n)
        return self.seq.run(data)[0]

def imagekey(rgb):
    h,w,ch=rgb.shape
    return hashlib.sha256(f'Inkling-2-RGB50/{h}/{w}/{ch}/'.encode()+rgb.contiguous().numpy().tobytes()).hexdigest()

class ImageBank:
    """Bind image-scoped vLLM requests to disjoint unused rows after text vocabulary."""
    def __init__(self,engine):
        self.engine=engine
        self.vision=Vision(engine.device,engine.folder)
        self.used={}
        self.owners={}
        from photowide57 import FIRST_IMAGE_PAGE, BANK_PAGES, PAGE_ROWS
        self.pages = range(FIRST_IMAGE_PAGE, FIRST_IMAGE_PAGE + BANK_PAGES)
        assert tuple(engine.input_residual.shape)==(self.pages.stop * PAGE_ROWS,2304)
        assert tuple(engine.input_inverse.shape)==(self.pages.stop,PAGE_ROWS)
        self.put=program('put56_64',engine.device)
    def install(self,rgb,active):
        data,n=inputs50(rgb,self.vision.w)
        result=self.vision.forward(data)
        count=(n-1)//4
        pages=(count+63)//64
        def free():
            taken={x//64 for ids in self.used.values() for x in ids}
            return [i for i in self.pages if i not in taken]
        slots=free()
        while len(slots)<pages:
            old=next((k for k in self.used if k not in active),None)
            if old is None:raise RuntimeError("all vision pages leased")
            print("V56_EVICT",old[:12],len(active),flush=True)
            del self.used[old]
            slots=free()
        dev=self.engine.device
        batches=[]
        for j in range(pages):
            idx=slots[j]
            ids=torch.arange(idx*64,(idx+1)*64,dtype=torch.int32)
            batches.extend(ids.tolist())
            self.put(result[j*64:(j+1)*64],ids.to(dev),torch.tensor([idx],dtype=torch.int32).to(dev),self.engine.input_residual,self.engine.input_inverse)
        ft.current_stream(dev).synchronize()
        return batches[:count]
    def bind(self,tokens,namespace,active,features):
        import base64
        from photowide57 import decode, request_key, validate_spans, MAX_IMAGES
        if not 1<=len(features)<=MAX_IMAGES:
            raise ValueError('invalid multimodal input count')
        spans=[(at,n,ns) for at,n,ns,_ in features]
        if hashlib.sha256(request_key(spans).encode()).hexdigest()!=namespace:
            raise ValueError('image request namespace mismatch')
        validate_spans(tokens, [(at,n) for at,n,_ in spans])
        start=time.perf_counter()
        # Each vLLM multimodal hash identifies the actual resized pixels and tenant.
        # Pin live pages, including earlier features of the request being installed.
        self.owners={k:v for k,v in self.owners.items() if k in active}
        required={ns for _,_,ns in spans}
        pinned=required.union(*self.owners.values())
        result=list(tokens)
        hits=0
        for at,n,ns,data in features:
            if ns in self.used:
                rows=self.used[ns]=self.used.pop(ns)
                hits+=1
            else:
                w,h,pixels=decode(base64.b64decode(data,validate=True),ns)
                rgb=torch.frombuffer(bytearray(pixels),dtype=torch.uint8).view(h,w,3)
                rows=self.install(rgb,pinned)
                self.used[ns]=rows
            if len(rows)!=n:
                raise ValueError('unexpected image feature count')
            result[at:at+n]=rows
        self.owners[namespace]=required
        print('VISION_BIND',len(features),sum(n for _,n,_ in spans),hits,
              round((time.perf_counter()-start)*1000,3),flush=True)
        return result
