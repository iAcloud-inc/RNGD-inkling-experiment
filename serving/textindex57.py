from pathlib import Path
from hashlib import sha256
import rings_index,json
from native_request60 import count_inputs

class TextIndex:
    def __init__(self,directory):
        from jinja2 import Environment
        from tokenizers import Tokenizer
        d=Path(directory)
        self.tokenizer=Tokenizer.from_file(str(d/'tokenizer.json'))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        body=(d/'chat_template.jinja').read_text()
        body=body.replace('{%- generation -%}','').replace('{%- endgeneration -%}','')
        env=Environment()
        env.filters['tojson']=lambda value,**kwargs:json.dumps(value,ensure_ascii=False,allow_nan=False,**kwargs)
        self.template=env.from_string(body)
    @staticmethod
    def unsupported(*_):raise ValueError('unsupported template option')
    def ids(self,payload,chat):
        if chat:
            if payload.get('continue_final_message'):return []
            rows=[count_inputs(self.template,payload,self.unsupported)]
            if len(rows[0])>4<<20:raise ValueError('prompt too large')
        else:
            prompt=payload['prompt']
            rows=[prompt]if isinstance(prompt,str)else prompt
            if not rows or any(not isinstance(x,str)or len(x)>2<<20 for x in rows):return []
        special=payload.get('add_special_tokens',not chat)
        if type(special) is not bool:return []
        return [self.tokenizer.encode(text,add_special_tokens=special).ids for text in rows]
    def augment(self,payload,chat,plan,ids=None):
        if plan[1]or plan[3]:return plan
        try:
            if ids is None:ids=self.ids(payload,chat)
            if not ids or any(len(v)>131072 for v in ids):return plan
            salt=sha256(payload['cache_salt'].encode()).hexdigest()
            keys=[rings_index.positions(salt,t)for t in ids if len(t)>=256]
            if keys:return (*plan[:3],keys)
        except (ValueError,KeyError,TypeError,AttributeError,RuntimeError,OverflowError,IndexError):
            return plan
        return plan
