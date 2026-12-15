import argparse,base64,concurrent.futures,hashlib,io,json,sys,time,urllib.error,urllib.request
from pathlib import Path

MODEL='inkling-rngd'
class Client:
    def __init__(self,port,path,tenant=None):
        self.root=f'http://127.0.0.1:{port}'
        keys=json.loads(Path(path).read_bytes())
        self.auth=keys[tenant] if tenant else next(iter(keys.values()))
    def request(self,route,payload=None,*,expect=200,auth=True):
        headers={'Content-Type':'application/json'}
        if auth:headers['Authorization']='Bearer '+self.auth
        data=None if payload is None else json.dumps(payload,separators=(',',':')).encode()
        q=urllib.request.Request(self.root+route,data=data,headers=headers)
        try:
            r=urllib.request.urlopen(q,timeout=600)
        except urllib.error.HTTPError as error:
            r=error
        with r:
            if r.status!=expect:
                error=r.read(256)
                raise RuntimeError((route,r.status,expect,error))
            if r.status!=200:return r.status
            if r.headers.get_content_type()=='text/event-stream':
                rows=[];done=False
                for line in r:
                    if not line.startswith(b'data:'):continue
                    raw=line.partition(b':')[2].strip()
                    if raw==b'[DONE]':done=True;break
                    item=json.loads(raw)
                    if 'error' in item:raise RuntimeError('SSE error')
                    rows.append(item)
                if not (done and rows):raise RuntimeError('incomplete event stream')
                return rows
            return json.load(r)
    def completion(self,docs,n=8,tag='smoke'):
        z={'model':MODEL,'prompt':docs,'temperature':0,'stream':True,'max_tokens':n,
           'stream_options':{'include_usage':True},'add_special_tokens':False,'ignore_eos':True,'return_token_ids':True,'cache_salt':tag}
        data=self.request('/v1/completions',z)
        tokens=[[]for _ in docs];counts=0;stops=set()
        for row in data:
            if row.get('usage'):counts=row['usage']['completion_tokens']
            for x in row['choices']:
                tokens[x['index']].extend(x['token_ids']or [])
                if x.get('finish_reason'):stops.add(x['index'])
        if len(stops)!=len(docs) or counts!=len(docs)*n or any(len(t)!=n for t in tokens):
            raise RuntimeError('incomplete completions')
        return tokens
def text(prompt):
    return dict(model=MODEL,messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=128)
def attachment():
    from PIL import Image
    b=io.BytesIO()
    Image.new('RGB',(360,240),(210,12,14)).save(b,'PNG')
    u='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
    return text([dict(type='image_url',image_url={'url':u}),dict(type='text',text='What color fills this image? Answer in one English word.')])
def check(c,vision):
    start=time.monotonic()
    result={'ready':c.request('/ready',auth=False)}
    if not result['ready']['ready']:raise RuntimeError('incomplete pool')
    c.request('/v1/models',expect=401,auth=False)
    if MODEL not in {i['id'] for i in c.request('/v1/models')['data']}:raise RuntimeError('missing model')
    for b in (1,2,4):
        docs=[[42+i,51,70,71]*64+[16+i] for i in range(b)]
        seq=c.completion(docs,tag='stack-smoke-'+str(b))
        result['B'+str(b)]=sum(map(len,seq))
    q=text('지금부터 한국어로 대답해. 한국의 수도 이름만 써 줘.')
    q['max_tokens']=384
    chat=c.request('/v1/chat/completions',q)
    answer=chat['choices'][0]['message']['content']or ''
    if '서울' not in answer:raise RuntimeError(('unexpected Korean chat result',chat['choices'][0].get('finish_reason'),chat.get('usage')))
    result['chat_tokens']=chat['usage']['completion_tokens']
    q['stream']=True;q['stream_options']={'include_usage':True}
    parts=c.request('/v1/chat/completions',q)
    out=''.join(x['delta'].get('content')or ''for row in parts for x in row['choices'])
    if '서울' not in out:raise RuntimeError('missing visible Korean SSE answer')
    if not any(row.get('usage') for row in parts):raise RuntimeError('missing usage')
    result['korean']=result['stream']=True
    for bad in ([200058],[-1],[True],[200054],[[1]]*5):
        c.request('/v1/completions',dict(model=MODEL,prompt=bad),expect=400)
    if vision:
        req=attachment()
        image=c.request('/v1/chat/completions',req)
        visible=image['choices'][0]['message']['content']or ''
        if 'red' not in visible.casefold() or 'diagnostic'in image:raise RuntimeError('unexpected image response')
        req.update(stream=True,stream_options={'include_usage':True})
        stream=c.request('/v1/chat/completions',req)
        visible=''.join(x['delta'].get('content')or '' for row in stream for x in row['choices'])
        if 'red' not in visible.casefold():raise RuntimeError('unexpected image stream')
        result['vision']=True
    result['seconds']=round(time.monotonic()-start,3)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':check(Client(int(sys.argv[1]),sys.argv[2]),bool(int(sys.argv[3])))
