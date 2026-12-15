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
