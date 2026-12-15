import asyncio, contextvars, json
from copy import deepcopy
from dataclasses import replace
from starlette.exceptions import HTTPException
from vllm.renderers.hf import HfRenderer, safe_apply_chat_template
from vision_media61 import Lease, decode

active=contextvars.ContextVar('inkling_image_lease',default=None)
IMAGE=200005
ROW=200054

class VisionLeaseMiddleware:
    def __init__(self,app):
        self.app=app

    async def __call__(self,scope,receive,send):
        if scope['type']=='http' and scope.get('path')=='/health':
            async def health(message):
                if message['type']=='http.response.start':
                    message=dict(message,headers=[*message.get('headers',[]),(b'x-inkling-vision',b'62')])
                await send(message)
            return await self.app(scope,receive,health)
        if scope['type']!='http' or scope.get('path')!='/v1/chat/completions':
            return await self.app(scope,receive,send)
        lease=Lease()
        token=active.set(lease)
        try:
            await self.app(scope,receive,send)
        finally:
            lease.close()
            active.reset(token)

def has_image(msgs):
    return any(p.get('type')=='image_url' for m in msgs if isinstance(m.get('content'),list) for p in m['content'] if isinstance(p,dict))

class RNGDVisionRenderer(HfRenderer):
    def _vision(self,original,params,salt,lease):
        messages=deepcopy(original)
        users=[]
        url=None
        fnames={}
        for m in messages:
            role=m['role']
            if m.get('reasoning'):m['reasoning_content']=m['reasoning']
            for call in m.get('tool_calls') or ():
                fn=call['function']
                fnames[call['id']]=fn['name']
                args=fn.get('arguments') or {}
                if isinstance(args,str):args=json.loads(args)
                if not isinstance(args,dict):raise ValueError('tool arguments must be objects')
                fn['arguments']=args
            if role=='tool' and m.get('tool_call_id') in fnames:m['name']=fnames[m['tool_call_id']]
            parts=m.get('content')
            if isinstance(parts,list):
                for i,p in enumerate(parts):
                    if p.get('type')=='image_url':
                        if url is not None or role not in ('user','tool'):raise ValueError('one user or tool image allowed')
                        url=p['image_url']['url']
                        parts[i]={'type':'image'}
                    elif p.get('type')!='text':raise ValueError('unsupported image chat part')
                text=' '.join(p.get('text','') for p in parts)
            else:text=parts or ''
            if role=='user':users.append(text)
        if not isinstance(url,str):raise ValueError('expected an inline image')
        kwargs=params.get_apply_chat_template_kwargs()
        kwargs['tokenize']=True
        ids=list(safe_apply_chat_template(self.model_config,self.get_tokenizer(),messages,**kwargs))
        if ids.count(IMAGE)!=1 or ids.count(ROW)!=1 or ids.index(ROW)!=ids.index(IMAGE)+1:
            raise ValueError('invalid or duplicate image marker')
        try:
            raw,key,ns,n=decode(url,users[-1] if users else '',len(users),salt)
        except Exception as exc:
            raise ValueError('invalid or oversized PNG/JPEG image') from None
        i=ids.index(ROW)
        ids[i:i+1]=[ROW]*n
        if len(ids)>=self.model_config.max_model_len:raise ValueError('image and prompt exceed context limit')
        lease.bind(raw,ns,n)
        print('INK_VISION61 rows=%d prompt=%d tools=%d history=%d'%(n,len(ids),len(kwargs.get('tools') or []),len(fnames)),flush=True)
        return messages,ids,key

    async def render_chat_async(self,conversations,chat_params,tok_params=None,*,prompt_extras=None,skip_mm_cache=False):
        if not any(has_image(conv) for conv in conversations):
            return await super().render_chat_async(conversations,chat_params,tok_params,
                        prompt_extras=prompt_extras,skip_mm_cache=skip_mm_cache)
        lease=active.get()
        if lease is None or len(conversations)!=1:raise ValueError('use one image via chat completions')
        extras=dict(prompt_extras or {})
        tok_params=tok_params or self.default_chat_tok_params
        if tok_params.truncate_prompt_tokens is not None:raise ValueError('cannot truncate image slots')
        try:
            conv,ids,key=await asyncio.to_thread(self._vision,conversations[0],chat_params,extras.get('cache_salt'),lease)
        except BlockingIOError:
            raise HTTPException(429,'image admission queue full') from None
        extras['cache_salt']=key

        budget=min(tok_params.max_output_tokens or 0,self.model_config.max_model_len-len(ids))
        tok_params=replace(tok_params,max_output_tokens=budget)
        inputs=await self.render_cmpl_async([{'prompt_token_ids':ids}],tok_params,
                        prompt_extras=extras,skip_mm_cache=skip_mm_cache)
        return [conv],inputs
