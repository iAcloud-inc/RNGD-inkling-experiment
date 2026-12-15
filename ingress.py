import os

from aiohttp import ClientConnectorError,web,ClientSession,ClientTimeout,ClientError,TCPConnector
import asyncio
async def session(app):
    async with ClientSession(timeout=ClientTimeout(total=None,sock_connect=4,sock_read=12000),
                             connector=TCPConnector(limit=100),auto_decompress=False) as http:
        app['http']=http
        yield
async def forward(req):
    auth=req.headers.getall("Authorization",[])
    if len(auth)!=1 or not auth[0].startswith("Bearer "):return web.json_response({"error":"API key required"},status=401)

    path=req.path
    if req.method in ('GET','HEAD'):
        model=req.match_info.get('model_id')
        path='/v1/models'
        if model is not None:
            import re
            path+='/'+(model if re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}',model) else 'unknown')
    url='http://127.0.0.1:18080'+path
    allowed=('Authorization','Content-Type')
    headers={k:req.headers[k]for k in allowed if k in req.headers}
    headers['Accept-Encoding']='identity'
    if 'Content-Encoding' in req.headers:return web.Response(status=415)
    if req.method=="POST" and req.content_type!="application/json":return web.Response(status=415)
    if req.content_length is not None and req.content_length>64<<20:return web.Response(status=413)
    payload=req.content if req.method=="POST" else None
    try:
        # A failed connection has not transmitted a request body. Never replay an accepted POST.
        deadline=asyncio.get_running_loop().time()+3
        while True:
            try:
                upstream=await req.app['http'].request(req.method,url,headers=headers,data=payload,allow_redirects=False)
                break
            except ClientConnectorError:
                if asyncio.get_running_loop().time()>=deadline:raise
                await asyncio.sleep(.05)
        async with upstream as res:
            h={k:v for k,v in res.headers.items() if k.lower() in ('content-type','cache-control','x-request-id','retry-after')}
            response=web.StreamResponse(status=res.status,headers=h)
            await response.prepare(req)
            async for data in res.content.iter_any():await response.write(data)
            await response.write_eof()
            return response
    except (ClientError,asyncio.TimeoutError):
        if 'response' in locals() and response.prepared:raise
        return web.json_response({"error":"gateway unavailable"},status=503)
app=web.Application(client_max_size=64<<20,handler_args={'auto_decompress':False})
app.cleanup_ctx.append(session)
for base in ('/v1/models','/models'):
    for suffix in ('','/','/{model_id}','/{model_id}/'):
        app.router.add_get(base+suffix,forward)
for path in ('/v1/chat/completions','/v1/completions'):app.router.add_post(path,forward)
web.run_app(app,host=os.environ["INKLING_BIND_IP"],port=18080,access_log=None,handler_cancellation=True)
