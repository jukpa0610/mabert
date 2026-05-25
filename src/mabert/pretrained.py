# -*- coding: utf-8 -*-
"""Shared HuggingFace base class for MaBERT models."""

from __future__ import annotations

import torch.nn as nn
from transformers.modeling_utils import PreTrainedModel

from .configuration import MaBertConfig


class MaBertPreTrainedModel(PreTrainedModel):
    config_class = MaBertConfig
    base_model_prefix = "mabert"
    supports_gradient_checkpointing = False

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
