import os,threading
from PIL import Image,ImageFilter
import numpy as np
slots=threading.BoundedSemaphore(int(os.environ.get('INK_IMAGE_DECODERS','3')))
def document_box(img):


    w,h=img.size
    if max(w,h)<950:return None
    ratio=min(1.,1500/max(w,h))
    tw,th=max(1,round(w*ratio)),max(1,round(h*ratio))
    if min(tw,th)<70:return None
    thumb=img.resize((tw,th),Image.Resampling.BOX,reducing_gap=2.0)
    rgb=np.asarray(thumb).astype(np.int16)
    bg=np.median(rgb[::5,::5],axis=(0,1))
    if min(bg)<186 or max(bg)-min(bg)>45:return None
    fg=np.max(np.abs(rgb-bg.astype(np.int16)),axis=-1)>26
    if np.mean(fg)>.20:return None

    hr=fg.mean(axis=1)>.56;vr=fg.mean(axis=0)>.56
    if hr.mean()>.04 or vr.mean()>.04:return None
    for mask in (hr,vr):
        mask[1:] |= mask[:-1].copy()
        mask[:-1] |= mask[1:].copy()
    fg[hr,:]=False;fg[:,vr]=False
    rows=fg.sum(axis=1)>=max(2,int(.0025*tw))
    cols=fg.sum(axis=0)>=max(2,int(.0025*th))
    if rows.sum()<7 or cols.sum()<10:return None
    y,x=np.nonzero(fg&rows[:,None]&cols[None,:])
    if len(x)<70:return None
    x0,x1=int(x.min()),int(x.max()+1)
    y0,y1=int(y.min()),int(y.max()+1)
    padx=max(6,round(.12*(x1-x0)));pady=max(6,round(.10*(y1-y0)))
    box=(max(0,int((x0-padx)*w/tw)),max(0,int((y0-pady)*h/th)),
         min(w,int((x1+padx)*w/tw)+1),min(h,int((y1+pady)*h/th)+1))
    a,b,c,d=box
    if (c-a)*(d-b)>w*h*.82:return None
    return box
def high_contrast_box(img):

    w,h=img.size
    if min(w,h)<300 or max(w,h)<1200:return None
    ratio=min(1.,2400/max(w,h))
    tw,th=max(1,round(w*ratio)),max(1,round(h*ratio))
    thumb=img.resize((tw,th),Image.Resampling.BOX,reducing_gap=2.)
    x=np.asarray(thumb)
    hi=x.max(-1);lo=x.min(-1)
    dark=(hi<110)&((hi-lo)<22)
    light=lo>228
    near=np.zeros_like(light)
    for d in [1,2,3]:
        near[d:]|=light[:-d];near[:-d]|=light[d:]
        near[:,d:]|=light[:,:-d];near[:,:-d]|=light[:,d:]
    paper=np.asarray(Image.fromarray(light.astype(np.uint8)*255).filter(ImageFilter.BoxBlur(7)))


    strokes=dark&near&(paper>173)
    if strokes.mean()>.04:return None
    y,x=np.nonzero(strokes)
    if len(y)<45:return None
    top,bottom=int(y.min()),int(y.max()+1)
    left,right=int(x.min()),int(x.max()+1)
    if bottom-top<8 or right-left<15:return None
    white=light[top:bottom,left:right].mean()
    if white<.52 or (bottom-top)*(right-left)>.25*th*tw:return None
    dx=max(8,int((right-left)*.18));dy=max(8,int((bottom-top)*.30))
    return (max(0,int((left-dx)*w/tw)),max(0,int((top-dy)*h/th)),
            min(w,int((right+dx)*w/tw)+1),min(h,int((bottom+dy)*h/th)+1))
def resize_for_task(img,reading,limit=None):


    box=document_box(img) if reading and os.environ.get('INK_DOC_ROI','1')=='1' else None
    original=img.size
    if not box and reading and os.environ.get('INK_SIGN_ROI')=='1':box=high_contrast_box(img)
    if box:img=img.crop(box)
    cap=limit or int(os.getenv("INK_DOCUMENT_ROWS","255") if reading else os.getenv("INK_VISION_ROWS","128"))
    if os.environ.get('INK_AUTO_ROWS')=='1' and reading and box:
        w,h=img.size
        ratio=w*h/(original[0]*original[1])
        if ratio<.43 and max(w,h)<=2.36*min(w,h):cap=min(cap,128)
    if not 1<=cap<=1023:raise ValueError('image token budget must be in 1..1023')
    w,h=img.size
    if ((w+39)//40)*((h+39)//40)>cap:
        s=max(min(c*40/w,(cap//c)*40/h)for c in range(1,cap+1))
        size=(max(1,int(w*s)),max(1,int(h*s)))
        img=img.resize(size,Image.Resampling.LANCZOS,reducing_gap=3.0)
    return img,box,cap
