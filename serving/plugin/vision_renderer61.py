import asyncio, contextvars
from dataclasses import replace
from starlette.exceptions import HTTPException
from PIL import Image
from vllm.renderers.hf import HfRenderer
from vision_media61 import Lease, validate_inline
from photowide57 import MAX_IMAGES, PAGE_ROWS

active=contextvars.ContextVar('inkling_image_lease',default=None)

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


def image_context(messages):
    urls=[]
    users=[]
    for message in messages:
        content=message.get('content') or ''
        if isinstance(content,list):
            for part in content:
                if part.get('type')=='image_url':
                    if len(urls)>=MAX_IMAGES or message['role'] not in ('user','tool'):
                        raise ValueError('invalid image count or role')
                    url=part.get('image_url')
                    if not isinstance(url,dict) or not isinstance(url.get('url'),str):
                        raise ValueError('expected an inline PNG or JPEG')
                    urls.append(url['url'])
                elif part.get('type') not in ('text','refusal'):
                    raise ValueError('unsupported chat part')
            content=' '.join(p.get('text','') for p in content)
        if message['role']=='user':
            users.append(content)
    return urls,users

class RNGDVisionRenderer(HfRenderer):
    async def render_chat_async(self,conversations,chat_params,tok_params=None,*,prompt_extras=None,skip_mm_cache=False):
        contexts=[image_context(conv) for conv in conversations]
        if not any(urls for urls,_ in contexts):
            return await super().render_chat_async(conversations,chat_params,tok_params,
                        prompt_extras=prompt_extras,skip_mm_cache=skip_mm_cache)
        lease=active.get()
        if lease is None or len(conversations)!=1:raise ValueError('use one conversation per image request')
        urls,users=contexts[0]
        extras=dict(prompt_extras or {})
        extras['mm_processor_kwargs']=dict(text=users[-1] if users else '',
                                          salt=extras.pop('cache_salt',None))
        tok_params=tok_params or self.default_chat_tok_params
        if tok_params.truncate_prompt_tokens is not None:raise ValueError('cannot truncate image slots')
        for url in urls:
            await asyncio.to_thread(validate_inline,url)
        params=replace(chat_params,chat_template_content_format='openai',media_io_kwargs={})
        try:
            conv,prompts=await super().render_chat_async(conversations,params,tok_params,
                                             prompt_extras=extras,skip_mm_cache=True)
        except (OSError,Image.DecompressionBombError) as exc:
            raise ValueError('cannot decode inline PNG or JPEG') from exc
        inputs=prompts[0]
        spans=inputs['mm_placeholders']['image']
        if len(spans)!=len(urls):raise ValueError('image count mismatch')
        if len(inputs['prompt_token_ids'])>=self.model_config.max_model_len:
            raise ValueError('image and prompt exceed context limit')
        pages=sum((r.length+PAGE_ROWS-1)//PAGE_ROWS for r in spans)
        try:
            await asyncio.to_thread(lease.bind,inputs['cache_salt'],pages)
        except BlockingIOError:
            raise HTTPException(429,'image admission queue full') from None
        return conv,prompts
