import base64, io, os, re, threading, json, tempfile
from pathlib import Path
from collections import deque
from PIL import Image, ImageOps
from photowide57 import encode
import viswide57

cfg=json.loads(Path('stack.json').read_bytes())
os.environ.setdefault("INK_DOCUMENT_ROWS",str(cfg['document_tokens']))
os.environ.setdefault("INK_VISION_ROWS",str(cfg['vision_tokens']))
os.environ.setdefault('INK_SIGN_ROI','1')
limit=threading.BoundedSemaphore(cfg['vision_decode_threads'])
bank=Path('serving/work/visionwide57')
bank.mkdir(mode=0o700,parents=True,exist_ok=True)
cv=threading.Condition()
refs={}
pages={}
queue=deque()

class Lease:
    """One reference per ASGI request, including SSE, cancellation and late decoders."""
    def __init__(self):
        self.path=None
        self.closed=False

    def bind(self,raw,ns,n):
        f=bank/(ns+'.rgb')
        need=(n+63)//64
        with cv:
            if self.closed or self.path is not None:raise ValueError('invalid image request lifetime')
            if len(queue)>=cfg['queue_limit']:raise BlockingIOError('image queue full')
            queue.append(self)
            try:
                if not cv.wait_for(lambda:self.closed or (queue[0] is self and (f in refs or sum(pages.values())+need<=16)),timeout=cfg['queue_timeout']):
                    raise BlockingIOError('image queue timeout')
                if self.closed:raise ValueError('cancelled image request')
                if f not in refs:
                    with tempfile.NamedTemporaryFile(dir=bank,delete=False) as tmp:
                        try:
                            tmp.write(raw)
                            tmp.flush()
                            os.replace(tmp.name,f)
                        finally:
                            Path(tmp.name).unlink(missing_ok=True)
                    pages[f]=need
                refs[f]=refs.get(f,0)+1
                self.path=f
            finally:
                queue.remove(self)
                cv.notify_all()

    def close(self):
        with cv:
            self.closed=True
            f,self.path=self.path,None
            if f:
                refs[f]-=1
                if not refs[f]:
                    del refs[f],pages[f]
                    f.unlink(missing_ok=True)
            cv.notify_all()

def decode(url,text,turns,client):
    header,body=url.split(',',1)
    if header not in ('data:image/png;base64','data:image/jpeg;base64') or len(body)>44739244:
        raise ValueError('expected inline PNG/JPEG')
    reading=bool(re.search(r'(?i)\b(ocr|read|transcribe|transcription|written|caption|text|digits|code|document|number|receipt|printed|invoice|total)\b|숫자|문서|영수증|읽어|적혀|글자|금액|문자|코드',text))
    structured=bool(re.search(r'(?i)\b(row|column|table|chart|graph|receipt|invoice|sum|calculate|difference|explain|compare)\b|영수증|몇 번째|계산|차이|합계|수식|비교|설명|표에서',text))
    hangul=reading and not structured and bool(re.search(r'(?i)\b(korean|hangul)\b|한글|한국어',text))
    with limit:
        buf=base64.b64decode(body,validate=True)
        if len(buf)>33554432:raise ValueError('image larger than 32 MiB')
        with Image.open(io.BytesIO(buf),formats=('PNG','JPEG')) as src:
            if src.format!=('PNG' if 'png' in header else 'JPEG') or getattr(src,'is_animated',False):
                raise ValueError('expected one still image with matching format')
            w,h=src.size
            if not 0<w*h<=50000000 or max(w,h)>16384:raise ValueError('image exceeds size limit')
            img=ImageOps.exif_transpose(src)
            if 'A' in img.getbands() or 'transparency' in img.info:
                layer=img.convert('RGBA')
                img=Image.new('RGB',layer.size,'white')
                img.paste(layer,mask=layer.getchannel('A'))
            elif img.mode!='RGB':img=img.convert('RGB')
            img,_,cap=viswide57.resize_for_task(img,reading and turns==1 and not hangul,511 if hangul else None)
            w,h=img.size
            n=((w+39)//40)*((h+39)//40)
            if not 1<=n<=cap:raise ValueError('invalid image dimensions')

            raw,key,ns=encode(w,h,img.tobytes(),'v62:'+os.environ['INK_CARD']+':'+(client or ''))
            return raw,key,ns,n
