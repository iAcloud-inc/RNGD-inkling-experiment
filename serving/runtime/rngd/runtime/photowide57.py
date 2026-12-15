import hashlib,struct
from hashlib import sha256
def encode(w,h,data,salt):
    if not (0<w and 0<h and ((h+39)//40)*((w+39)//40)<=1023 and len(data)==h*w*3):raise ValueError('Bad image dimensions')
    sid=b'\0'*33 if salt is None else b'\1'+sha256(salt.encode('utf-8')).digest()
    raw=struct.pack('<4sII33s',b'IK58',w,h,sid)+data
    key=sha256(b'inkling-vision-cache58\0'+raw).hexdigest()
    return raw,key,sha256(key.encode('ascii')).hexdigest()
def decode(raw,namespace):
    if len(raw)<45:raise ValueError('Bad image record')
    magic,w,h,sid=struct.unpack('<4sII33s',raw[:45])
    if not(magic==b'IK58' and sid[0]in (0,1) and 0<w and 0<h and ((h+39)//40)*((w+39)//40)<=1023 and len(raw)==h*w*3+45):raise ValueError('Bad image record')
    key=sha256(b'inkling-vision-cache58\0'+raw).hexdigest()
    if sha256(key.encode('ascii')).hexdigest()!=namespace:raise ValueError('RGB digest mismatch')
    return w,h,raw[45:]

# A single request reserves whole 64-row pages in the RNGD embedding bank.
MAX_IMAGES = 4
PAGE_ROWS = 64
BANK_PAGES = 64
FIRST_IMAGE_PAGE = 3126

def request_key(spans):
    digest=sha256(b'inkling-rngd-mm-v2')
    for offset,rows,ns in spans:
        digest.update(struct.pack('<II32s',offset,rows,bytes.fromhex(ns)))
    return digest.hexdigest()

def validate_spans(tokens, spans):
    starts = [i+1 for i,t in enumerate(tokens) if t == 200005]
    if starts != [at for at,n in spans] or tokens.count(200054) != sum(n for _,n in spans):
        raise ValueError('invalid image positions')
    for offset, rows in spans:
        if rows <= 0 or tokens[offset:offset+rows] != [200054]*rows:
            raise ValueError('invalid image token sequence')

def image_budgets(sizes):
    """Each image can use its full grid, including when four documents share a prompt."""
    if not 1<=len(sizes)<=MAX_IMAGES:
        raise ValueError('invalid image count')
    if any(min(w,h)<1 for w,h in sizes):
        raise ValueError('invalid image dimensions')
    return [min(1023,((w+39)//40)*((h+39)//40)) for w,h in sizes]
