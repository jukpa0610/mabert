# -*- coding: utf-8 -*-
"""Interleaved MaBERT encoder."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .blocks import MaBertMambaBlock, MaBertTransformerBlock
from .configuration import MaBertConfig
from .utils import make_additive_attention_mask


class MaBertEncoder(nn.Module):
    """Interleaved Mamba/Transformer encoder."""

    def __init__(self, config: MaBertConfig) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList()
        for token in config.mix_tokens:
            if token == "M":
                self.layers.append(MaBertMambaBlock(config))
            elif token == "T":
                self.layers.append(MaBertTransformerBlock(config))
            else:  # defensive; config validation should make this unreachable
                raise ValueError(f"Unknown layer token: {token}")

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        additive_mask = None
        if attention_mask is not None:
            additive_mask = make_additive_attention_mask(attention_mask, hidden_states.dtype)

        for layer in self.layers:
            if isinstance(layer, MaBertTransformerBlock):
                hidden_states = layer(hidden_states, additive_mask)
            else:
                hidden_states = layer(hidden_states, attention_mask)
        return hidden_states
