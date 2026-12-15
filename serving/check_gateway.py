import asyncio,json,sys,collections,contextlib
from pathlib import Path
from aiohttp import ClientSession,ClientTimeout,web
from aiohttp.test_utils import TestServer
from gateway import Router,MODEL,info
class Mock:
    def __init__(self,i):
        self.id=i;self.ok=True;self.model=MODEL
        self.calls=0;self.peak=0;self.live=0;self.queue=0;self.busy=0
        self.reserved=asyncio.Event();self.barrier=asyncio.Event()
        self.drop=False
    async def handle(self,r):
        if r.path=='/health':return web.Response(status=200 if self.ok else 503)
        if r.path=='/v1/models':return web.json_response(dict(data=[dict(id=self.model)]))
        if r.path=='/metrics':
            return web.Response(text=f'vllm:num_requests_waiting{{model_name="{MODEL}"}} {self.queue}\nvllm:num_requests_running {self.busy}\nvllm:kv_cache_usage_perc 0.25\n')
        body=await r.json()
        self.calls+=1
        n=info(body,False)[0];self.live+=n;self.peak=max(self.live,self.peak)
        try:
            if body.get('user')=='multiprompt':
                docs=body['prompt']
                if docs[0][0]==9898:return web.json_response({'error':'no capacity'},status=503)
                if docs[0][0]==9897:
                    self.reserved.set()
                    await self.barrier.wait()
                elif docs[0][0]==7:await asyncio.sleep(.025)
                n=body['max_tokens']
                choices=[dict(index=j,text=str(doc[0]),token_ids=[doc[0]]*n,finish_reason='length')for j,doc in enumerate(docs)]
                usage=dict(prompt_tokens=sum(map(len,docs)),completion_tokens=n*len(docs))
                usage['total_tokens']=sum(usage.values())
                if not body.get('stream'):return web.json_response(dict(choices=choices,usage=usage))
                response=web.StreamResponse(headers={'Content-Type':'text/event-stream'})
                await response.prepare(r)
                for item in (dict(choices=choices),dict(choices=[],usage=usage)):
                    raw=('data: '+json.dumps(item)+'\n\n').encode()
                    await response.write(raw[:10]);await response.write(raw[10:])
                await response.write(b'data: [DONE]\n\n')
                await response.write_eof()
                return response
            if self.drop:
                r.transport.abort()
                return web.Response(status=500)
            if body.get('prompt') in ('hang','cancel'):
                self.reserved.set()
                await self.barrier.wait()
            if body.get('prompt')=='redirect':return web.Response(status=307,headers={'Location':'/health'})
            if body.get('prompt')=='invalid':return web.json_response(dict(error='bad prompt'),status=400)
            if body.get('stream'):
                res=web.StreamResponse(headers={'Content-Type':'text/event-stream'})
                await res.prepare(r)
                if body.get('prompt') in ('final-event','incomplete-event'):
                    await res.write(b'data: {"text":"[DONE]"}\n\n')
                    if body['prompt']=='final-event':
                        await res.write(b'data: [DO')
                        await asyncio.sleep(.01)
                        await res.write(b'NE]\n\n')
                    await asyncio.sleep(2)
                    return res
                for v in (b'data: {"x":',b'1}\n\n',b'data: [DONE]\n\n'):await res.write(v)
                await res.write_eof();return res
            await asyncio.sleep(.018)
            return web.json_response(dict(i=self.id))
        finally:self.live-=n
    def app(self):
        app=web.Application()
        app.router.add_route('*','/{tail:.*}',self.handle)
        return app
def reservation():
    import parallel57
    gw=Router([18100,18101],18108,owner=18101,reserve_vision=True)
    for peer in gw.all:peer.ok=True
    assert gw.owner.reserved==1 and gw.peers[0].reserved==0 and gw.vision.reserved==0
    first=gw.choose((4,False,'long',[]))
    assert first[0] is gw.peers[0] and gw.peers[0].active==4
    assert gw.choose((4,False,'blocked',[]))is None
    assert gw.choose((3,False,'fits',[]))[0] is gw.owner
    assert gw.choose((1,False,'text',[]))is None
    assert gw.choose((1,True,'image',[]))[0] is gw.vision
    assert gw.choose((1,True,'next',[]))is None
    gw.peers[0].active=0;gw.vision.active=0
    parts=[(b'payload',(1,False,'item'+str(i),[]))for i in range(2)]
    assert parallel57.allocate(gw,parts)is None
    gw.owner.active=2
    assert {p.port for p in parallel57.allocate(gw,parts)}=={18100,18101}
    assert gw.owner.active==3
    gw.owner.active=0;gw.peers[0].active=4
    assert gw.choose((1,True,'image',[]))[0]is gw.vision
    assert gw.choose((3,False,'also fits',[]))[0] is gw.owner
    normal=Router([18100,18101],18108,owner=18101)
    for peer in normal.all:peer.ok=True
    assert normal.choose((4,False,'long',[]))
    assert normal.choose((4,False,'long',[]))
    assert normal.choose((1,True,'image',[]))is None
    try:Router([18100],18108,owner=18100,reserve_vision=True)
    except ValueError:pass
    else:raise AssertionError('B4 needs one worker with four text slots')
    print('verified shared-card reservation and full-capacity default',flush=True)

async def main():
    reservation()
    stats={}
    async with contextlib.AsyncExitStack()as ctx:
        ms=[Mock(i) for i in range(8)]
        servers=[await ctx.enter_async_context(TestServer(m.app(),handler_cancellation=True)) for m in ms]
        ports=[s.port for s in servers]
        route=Router(ports,wait=.36,max_pending=65,probe=300,expose=True)
        server=await ctx.enter_async_context(TestServer(route.app(),handler_cancellation=True))
        url=server.make_url('/v1/completions')
        cli=await ctx.enter_async_context(ClientSession(timeout=ClientTimeout(total=4)))
        async def submit(p,expect=200,**kw):
            body={'model':MODEL,'prompt':p,**kw}
            async with cli.post(url,json=body,allow_redirects=False)as resp:
                raw=await resp.read()
                assert resp.status==expect,(resp.status,expect,raw[:120])
                if expect!=200:return
                if kw.get('stream'):assert raw==b'data: {"x":1}\n\ndata: [DONE]\n\n';return
                if kw.get('user')=='multiprompt':return json.loads(raw)
                return json.loads(raw)['i'],resp.headers['X-Inkling-Route'],int(resp.headers['X-Inkling-Resident-Tokens'])
        def empty():return route.pending==0 and not any(p.active for p in route.peers)
        assert all(p.ok for p in route.peers)
        batch=await asyncio.gather(*(submit([i+1])for i in range(80)))
        hits=collections.Counter(x[0]for x in batch);stats['distribution']=dict(hits)
        assert min(hits.values())>=8 and max(hits.values())<=12 and len(hits)==8 and empty(),hits
        assert all(m.peak<=4 for m in ms)
        large=await asyncio.gather(*(submit([[j+1]for j in range(4)],cache_salt=str(i))for i in range(8)))
        assert len({x[0] for x in large})==8 and empty()
        stats['peak']=[m.peak for m in ms]
        ms[0].queue=3;ms[1].busy=4
        await route.refresh()
        small=await asyncio.gather(*(submit('s'+str(i))for i in range(6)))
        assert all(t[0]>=2 for t in small)
        ms[0].queue=0;ms[1].busy=0
        await route.refresh()
        one=await submit('repeat',cache_salt='tenant-a')
        two=await submit('repeat',cache_salt='tenant-a')
        three=await submit('repeat',cache_salt='tenant-b')
        assert one[0]==two[0] and two[1]=='affinity'and three[1]=='load'
        row=[9]*513
        from gateway import parse
        keys=parse(json.dumps(dict(prompt=row,model=MODEL,cache_salt='A',add_special_tokens=False)).encode(),b'test',False)[1][3][0]
        route.peers[3].resident=frozenset(keys)
        assert (await submit(row,cache_salt='B',add_special_tokens=False))[1:] == ('load',0)


        route.peers[3].resident=frozenset(keys)
        assert (await submit(row,cache_salt='A',add_special_tokens=False)) == (3,'resident',512)
        stats['salt_and_prefix']=True
        await submit('stream',stream=True)
        await submit('invalid',400)
        for x in (None,[1.2],[],[True],['test',9],[200058],[[2]]*5,[1,'a']):
            await submit(x,400)
        await submit('wrong',400,model='wrong')
        await submit('wrong',400,stream='y')
        await submit('wrong',400,prompt_embeds='x')
        await submit('wrong',400,cache_salt='')
        for item,status in [({'type':'image_url','image_url':{'url':'https://example.invalid'}},400),
                            ({'type':'image_url','image_url':{'url':'data:image/png;base64,abc'}},503),
                            ({'type':'audio_url'},400)]:
            async with cli.post(server.make_url('/v1/chat/completions'),json=dict(model=MODEL,messages=[dict(role='user',content=[item])]))as r:
                assert r.status==status
        await submit([200054],400)
        await submit('<|unused_200054|>',400)
        await submit([123],400,max_tokens=True)
        await submit([12],400,temperature=float('inf'))
        await submit([12],400,vllm_xargs={'x':1})
        await submit([12],400,max_tokens=131072)
        await submit([12],400,stream_options={'garbage':True})
        assert parse(json.dumps(dict(prompt=row,model=MODEL)).encode(),b'first',False)[0]!=parse(json.dumps(dict(prompt=row,model=MODEL)).encode(),b'second',False)[0]
        async with cli.post(url,data='{"model":"inkling-rngd","prompt":"a","prompt":"b"}',headers={'content-type':'application/json'})as z:assert z.status==400
        import hashlib
        route.clients={hashlib.sha256(b'unit').digest():b'test'}
        await submit('bad',401)
        async with cli.get(server.make_url('/v1/models'),headers={'Authorization':'Bearer unit'})as z:assert z.status==200
        async with cli.get(server.make_url('/v1/models'))as z:assert z.status==401
        async with cli.get(server.make_url('/ready'))as z:assert z.status==200
        route.clients=None
        ms[2].model='another-model'
        for m in ms:m.ok=m.id==2
        await route.refresh()
        await submit('unavailable',503)
        ms[0].ok=True;await route.refresh()
        assert sum(p.ok for p in route.peers)==1
        a=asyncio.create_task(submit('hang',n=4))
        await asyncio.wait_for(ms[0].reserved.wait(),1)
        route.limit=1
        b=asyncio.create_task(submit('timeout',429))
        async with asyncio.timeout(1):
            while route.pending<1:await asyncio.sleep(.004)
        await submit('overflow',429)
        await b
        assert route.pending==0
        ms[0].barrier.set()
        await a
        assert empty()
        ms[0].barrier.clear();ms[0].reserved.clear()
        c=asyncio.create_task(submit('cancel',n=4))
        await asyncio.wait_for(ms[0].reserved.wait(),1)
        c.cancel()
        with contextlib.suppress(asyncio.CancelledError):await c
        async with asyncio.timeout(1):
            while not empty():await asyncio.sleep(.003)
        ms[0].barrier.set()
        await submit('redirect',502);await route.refresh()
        before=sum(m.calls for m in ms)
        ms[0].drop=True
        await submit('no-retry',502)
        assert sum(m.calls for m in ms)==before+1 and empty()
        ms[0].drop=False
        for m in ms:m.ok=True;m.model=MODEL
        await route.refresh()
        async with cli.get(server.make_url('/health'))as h:
            assert (await h.json())['healthy']==8
        from gateway import _DONE_ENDINGS,event_tail,response_timeout
        assert response_timeout({'stream':True,'max_tokens':60000}).sock_read==600
        assert response_timeout({'max_tokens':60000}).sock_read==5600
        assert response_timeout({'max_tokens':1}).sock_read==601
        assert response_timeout({}).sock_read==11523
        for raw in (b'data: [DONE]\n\n', b'data:[DONE]\r\n\r\n'):
            for cut in range(1,len(raw)):
                a=event_tail(b'x'*48+b'\n',raw[:cut])
                assert not a.endswith(_DONE_ENDINGS)
                assert event_tail(a,raw[cut:]).endswith(_DONE_ENDINGS)
        for name,ended in (('final-event',True),('incomplete-event',False)):
            before=route.count.copy()
            async with cli.post(url,json=dict(model=MODEL,prompt=name,stream=True))as res:
                assert res.status==200
                chosen=next(x for x in route.peers if x.active)
                chosen.running=1
                assert b'[DONE]'in await res.content.readuntil(b'\n\n')
                if ended:assert await res.content.readuntil(b'\n\n')==b'data: [DONE]\n\n'
                res.close()
            for _ in range(100):
                if empty():break
                await asyncio.sleep(.01)
            assert empty()
            assert route.count['successful_sequences']-before['successful_sequences']==int(ended)
            assert chosen.running==int(not ended)
            assert route.count['closed_after_done']-before['closed_after_done']==int(ended)
            await route.refresh()
        stats.update(recovered=8,no_retry=True,counts=dict(route.count),mode='simulated peers, actual gateway HTTP and SSE')
        assert stats['counts']['busy']==2
        assert stats['counts']['cancellations']>=1
        print(json.dumps(stats),flush=True)
        route.parallel_min=256
        opts=dict(user='multiprompt',temperature=0,return_token_ids=True,add_special_tokens=False,max_tokens=3)
        docs=[[x]*277 for x in (7,13,16,19)]
        split=await submit(docs,**opts)
        assert [x['token_ids']for x in split['choices']]==[[x[0]]*3 for x in docs]
        assert split['usage']==dict(prompt_tokens=1108,completion_tokens=12,total_tokens=1120)
        body=dict(model=MODEL,prompt=docs,stream=True,stream_options={'include_usage':True},**opts)
        async with cli.post(url,json=body)as reply:
            assert reply.status==200,(reply.status,await reply.text())
            lines=[v.partition('data: ')[2]for v in (await reply.text()).splitlines()if v.startswith('data: ')]
            assert lines.count('[DONE]')==1 and lines[-1]=='[DONE]'
            pages=[json.loads(row)for row in lines[:-1]]
            assert len({x['id']for x in pages})==1
            assert sorted([y for v in pages for y in v['choices']],key=lambda y:y['index'])==split['choices']
            assert pages[-1]['usage']==split['usage'] and len(pages)==5
        assert route.count['distributed_requests']==2 and empty()
        before=sum(m.calls for m in ms)
        await submit([[9898]*300]+docs[:2],expect=503,**opts)
        assert empty() and sum(m.calls for m in ms)<=before+3
        await route.refresh()
        async with cli.post(url,json=dict(model=MODEL,prompt=docs,**opts),headers={'X-Inkling-Placement':'single'})as r:
            assert r.status==200 and len((await r.json())['choices'])==4
        assert route.count['distributed_requests']==3
        import tempfile
        with tempfile.TemporaryDirectory()as tmpdir:
            route.drain_root=Path(tmpdir);peer=route.peers[0]
            mark=route.drain_root/f'drain-{peer.port}';mark.touch()
            await route.refresh()
            assert peer.draining and not peer.ok
            async with cli.get(server.make_url('/ready'))as r:assert r.status==503
            mark.unlink();await route.refresh()
            assert not peer.draining and peer.ok
        async with cli.get(server.make_url('/metrics'))as r:
            body=await r.text()
            assert 'inkling_response_seconds_bucket{le="+Inf"} 'in body
            assert 'inkling_distributed_requests_total 3'in body
        assert empty()
        print('verified concurrent greedy prompts, JSON and SSE order, per-worker drain, aggregate usage, error, no retry',flush=True)
        if len(sys.argv)>1:
            d=Path('serving/runs')/sys.argv[1];d.mkdir(exist_ok=True)
            (d/'simulation.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':asyncio.run(main())
