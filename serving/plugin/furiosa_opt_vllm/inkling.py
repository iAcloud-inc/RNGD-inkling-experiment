"""Checkpoint config and text-model inspection for the native Inkling decoder."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from huggingface_hub.dataclasses import strict
from transformers import AutoConfig, PreTrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

ARCH = "Inkling2LoopForConditionalGeneration"


@strict
class InklingTextConfig(PreTrainedConfig):
    model_type = "inkling2_loop_text"
    attribute_map = {
        "model_max_length": "max_position_embeddings",
        "sliding_window_size": "sliding_window",
    }


@strict
class InklingConfig(PreTrainedConfig):
    model_type = "inkling2_loop"
    sub_configs = {"text_config": AutoConfig}
    text_config: dict | PreTrainedConfig | None = None

    def __post_init__(self, **kwargs):
        if isinstance(self.text_config, dict):
            self.text_config = InklingTextConfig(**self.text_config)
        super().__post_init__(**kwargs)


def register_config() -> None:
    for cls in (InklingTextConfig, InklingConfig):
        if cls.model_type not in CONFIG_MAPPING:
            AutoConfig.register(cls.model_type, cls)


def register() -> None:
    from vllm.model_executor.models import ModelRegistry

    register_config()
    import os
    model = ("furiosa_opt_vllm.inkling_vision:InklingVisionDecoder" if os.getenv("INK_ENABLE_VISION")=="1"
             else "furiosa_opt_vllm.inkling:InklingTextDecoder")
    if ARCH not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCH, model)


class InklingTextDecoder(torch.nn.Module):
    """vLLM inspects this class. The Furiosa runner loads the native weight tree."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        raise NotImplementedError("Inkling requires the native Furiosa text decoder")

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Inkling text forward kernels are not linked")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Inkling token embeddings belong to the native decoder")

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Inkling logits belong to the native decoder")
