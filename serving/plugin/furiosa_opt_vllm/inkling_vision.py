"""Represent each RNGD image as a vLLM feature with its own placeholder span."""
import hashlib
import torch
from vllm.inputs import mm_input
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalBatchedField, MultiModalFieldElem, MultiModalKwargsItem,
    MultiModalKwargsItems, PlaceholderRange,
)
from vllm.multimodal.processing import BaseDummyInputsBuilder, BaseMultiModalProcessor, BaseProcessingInfo
from photowide57 import MAX_IMAGES, BANK_PAGES, PAGE_ROWS, request_key, validate_spans
from .inkling import InklingTextDecoder

class InklingInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self):
        return {'image': MAX_IMAGES}

    def get_mm_max_tokens_per_item(self,seq_len,mm_counts):
        return {'image':1023}

class InklingDummyInputs(BaseDummyInputsBuilder):
    def get_dummy_text(self,mm_counts):
        return '<|content_image|><|unused_200054|>' * mm_counts.get('image',0)

    def get_dummy_mm_data(self,seq_len,mm_counts,mm_options=None,**kwargs):
        from PIL import Image
        return {'image':[Image.new('RGB',(320,240)) for _ in range(mm_counts.get('image',0))]}

class InklingImageProcessor(BaseMultiModalProcessor):
    def _get_mm_fields_config(self,*args,**kwargs):
        from vllm.multimodal.inputs import MultiModalFieldConfig
        return {'rgb':MultiModalFieldConfig.batched('image',keep_on_cpu=True)}

    def _get_prompt_updates(self,*args,**kwargs):
        return []  # Variable row counts are expanded by prepare_images below.

    def prepare_images(self,ids,records):
        offsets=[i for i,t in enumerate(ids) if t==200054]
        if not 1<=len(records)==len(offsets)<=MAX_IMAGES:
            raise ValueError('image marker count mismatch')
        validate_spans(ids,[(off,1) for off in offsets])
        spans,features,hashes,expanded=[],[],[],[]
        cursor=0
        for off,(raw,key,ns,rows) in zip(offsets,records,strict=True):
            expanded.extend(ids[cursor:off])
            spans.append(PlaceholderRange(offset=len(expanded),length=rows))
            expanded.extend([200054]*rows)
            cursor=off+1
            hashes.append(ns)
            rgb=torch.frombuffer(bytearray(raw),dtype=torch.uint8)
            elem=MultiModalFieldElem(data=rgb,field=MultiModalBatchedField(keep_on_cpu=True))
            features.append(MultiModalKwargsItem({'rgb':elem}))
        expanded.extend(ids[cursor:])
        if sum((p.length+PAGE_ROWS-1)//PAGE_ROWS for p in spans)>BANK_PAGES:
            raise ValueError('image pages exceed embedding bank')
        key=request_key([(s.offset,s.length,h) for s,h in zip(spans,hashes,strict=True)])
        return mm_input(prompt_token_ids=expanded,mm_kwargs=MultiModalKwargsItems({'image':features}),
                        mm_hashes={'image':hashes},mm_placeholders={'image':spans},cache_salt=key)

    def apply(self,inputs,timing_ctx):
        from vision_media61 import from_pil
        items=inputs.mm_data_items['image']
        count=items.get_count()
        if not 1<=count<=MAX_IMAGES:
            raise ValueError('invalid image count')
        from photowide57 import image_budgets
        caps=image_budgets([items.get(i).size for i in range(count)])
        kwargs=inputs.hf_processor_mm_kwargs
        records=[from_pil(items.get(i),kwargs.get('text',''),
                          kwargs.get('salt'),caps[i]) for i in range(count)]
        return self.prepare_images(inputs.prompt,records)

@MULTIMODAL_REGISTRY.register_processor(InklingImageProcessor,info=InklingInfo,dummy_inputs=InklingDummyInputs)
class InklingVisionDecoder(InklingTextDecoder):
    supports_multimodal=True

    @classmethod
    def get_placeholder_str(cls,modality,i):
        if modality!='image':raise ValueError(modality)
        return '<|content_image|><|unused_200054|>'
