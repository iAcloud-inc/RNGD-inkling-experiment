import os, asyncio
from aiohttp import ClientSession, ClientTimeout, ClientError, web
addr='http://127.0.0.1:'+str(int(os.environ['INK_VISION_PORT']))
port=int(os.environ['INK_HTTP_PORT'])

async def session(app):
    async with ClientSession(timeout=ClientTimeout(total=None,sock_connect=3,sock_read=12000),
                             auto_decompress=False,headers={'Accept-Encoding':'identity'},trust_env=False) as client:
        app['upstream']=client
        yield

async def health(req):
    try:
        async with req.app['upstream'].get(addr+'/health',timeout=ClientTimeout(total=1.5)) as up:
            return web.Response(status=up.status)
    except (ClientError,asyncio.TimeoutError):
        return web.Response(status=503)

async def chat(req):
    body=await req.read()
    response=None
    try:
        async with req.app['upstream'].post(addr+'/v1/chat/completions',data=body,allow_redirects=False,
                    headers={'Content-Type':'application/json'}) as up:
            response=web.StreamResponse(status=up.status,headers={k:v for k,v in up.headers.items()
                  if k.lower() in {'content-type','cache-control','x-request-id','retry-after'}})
            await response.prepare(req)
            async for part in up.content.iter_any():await response.write(part)
            await response.write_eof()
            return response
    except (ClientError,asyncio.TimeoutError):
        if response is not None and response.prepared:raise
        return web.json_response({'error':{'message':'vLLM unavailable'}},status=503)

if __name__=='__main__':
    app=web.Application(client_max_size=46*1024*1024)
    app.cleanup_ctx.append(session)
    app.router.add_get('/health',health)
    app.router.add_post('/v1/chat/completions',chat)
    web.run_app(app,host='127.0.0.1',port=port,access_log=None,handler_cancellation=True)
