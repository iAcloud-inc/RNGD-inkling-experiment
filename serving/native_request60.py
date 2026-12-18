import json,re
from copy import deepcopy

def check(ok,message):
    if not ok:raise ValueError(message)

def fname(f):
    n=f.get('name') if isinstance(f,dict) else None
    check(isinstance(n,str) and re.fullmatch(r'[\w./:-]{1,256}',n),'invalid function name')
    return n

def normalize(z):
    if z.get('store') is False:z.pop('store')
    if z.get('reasoning_effort') is None:z['reasoning_effort']='medium'
    if z.get('reasoning_effort')=='off':z['reasoning_effort']='none'
    messages=z.get('messages')
    check(isinstance(messages,list) and messages,'messages must be a nonempty list')
    refs={}
    for m in messages:
        check(isinstance(m,dict),'expected a chat message')
        role=m.get('role')
        if role=='developer':m['role']='system'
        if role=='assistant':


            if m.get('content') in (None,''):m['content']=[]
            reason=m.pop('reasoning_content',None) or m.pop('reasoning_text',None)
            if reason and not m.get('reasoning'):m['reasoning']=reason
            if m.get('reasoning') is not None:check(isinstance(m['reasoning'],str),'expected reasoning text')
            if m is not messages[-1]:m.pop('reasoning',None)
            if not m.get('tool_calls'):m.pop('tool_calls',None)
            calls=m.get('tool_calls',[])
            check(isinstance(calls,list),'tool_calls must be an array')
            for c in calls:
                check(isinstance(c,dict) and c.get('type')=='function' and isinstance(c.get('id'),str) and c['id'],'invalid tool call')
                f=c.get('function')
                refs[c['id']]=fname(f)
                raw=f.get('arguments') or '{}'
                args=json.loads(raw) if isinstance(raw,str) else raw
                check(isinstance(args,dict),'expected JSON object arguments')
                f['arguments']=json.dumps(args,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        elif role=='tool':
            key=m.get('tool_call_id')
            check(isinstance(key,str) and key in refs,'missing matching tool call')
            m['name']=refs[key]
        if isinstance(m.get('content'),list):
            for part in m['content']:
                check(isinstance(part,dict),'invalid content part')
                if part.get('type')=='input_text':part['type']='text'
    tools=z.get('tools') or []
    check(isinstance(tools,list),'expected function tools')
    choice=z.get('tool_choice') or 'auto'
    named=None
    if isinstance(choice,dict):
        check(choice.get('type')=='function','expected function tool_choice')
        named=fname(choice.get('function'))
    else:check(choice in ('auto','none','required'),'supported tool_choice values are auto, none, required and a named function')
    if tools and choice!='none':
        names=set()
        for t in tools:
            check(isinstance(t,dict) and t.get('type')=='function','expected function tool')
            n=fname(t.get('function'))
            check(n not in names,'duplicate function name')
            names.add(n)
        # Inkling has no constrained tool grammar; native vLLM parses required and named
        # choices like auto. A named choice also narrows the offered tools to that function.
        if named is not None:
            check(named in names,'tool_choice names an unknown function')
            z['tools']=[t for t in tools if t['function']['name']==named]
        z['tool_choice']='auto'
    else:
        for k in ('tools','tool_choice','parallel_tool_calls'):z.pop(k,None)
    if 'parallel_tool_calls'in z:check(type(z['parallel_tool_calls']) is bool,'invalid parallel_tool_calls')

def media_request(z):

    limit=z.get('max_tokens')
    check(limit is None or (type(limit) is int and limit>0),'invalid output budget')
    z['max_tokens']=min(limit or 16384,16384)
    for m in z['messages']:
        if isinstance(m.get('content'),list):
            for p in m['content']:
                if p.get('type')=='image_url':
                    check(m['role'] in ('user','tool'),'expected image on user or tool message')
                    check(len(p['image_url']['url'].partition(',')[2])<=44739244,'image size')
    check(not z.get('continue_final_message'),'image continuation unsupported')

def count_inputs(template,payload,unsupported):

    messages=deepcopy(payload['messages'])
    for m in messages:
        if m.get('reasoning'):m['reasoning_content']=m['reasoning']
        for item in m.get('tool_calls',[]):
            fn=item['function']
            fn['arguments']=json.loads(fn['arguments'])
        if m['role']=='tool' and isinstance(m['content'],list):
            m['content']='\n'.join(x['text'] for x in m['content'])
    return template.render(messages=messages,tools=payload.get('tools'),raise_exception=unsupported,
                           reasoning_effort=payload.get('reasoning_effort'),add_generation_prompt=True)

def set_budget(payload,n):
    check(0<n<131072,'input must leave at least one token in the 131072 token context')
    cap=payload.get('max_tokens')
    payload['max_tokens']=min(16384 if cap is None else cap,16384,131072-n)
    check(payload.get('min_tokens',0)<=payload['max_tokens'],'not enough context for min_tokens')
