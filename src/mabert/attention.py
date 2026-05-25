# -*- coding: utf-8 -*-
"""Transformer self-attention components for MaBERT."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .configuration import MaBertConfig


class MaBertSelfAttention(nn.Module):
    def __init__(self, config: MaBertConfig) -> None:
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.attn_dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.out_dropout = nn.Dropout(config.hidden_dropout_prob)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        x = x.view(bsz, seq_len, self.num_attention_heads, self.attention_head_size)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        query = self._shape(self.query(hidden_states))
        key = self._shape(self.key(hidden_states))
        value = self._shape(self.value(hidden_states))

        scores = torch.matmul(query, key.transpose(-1, -2))
        scores = scores / (self.attention_head_size ** 0.5)
        if attention_mask is not None:
            scores = scores + attention_mask

        probs = torch.softmax(scores, dim=-1)
        probs = self.attn_dropout(probs)
        context = torch.matmul(probs, value)
        context = context.permute(0, 2, 1, 3).contiguous()
        context = context.view(hidden_states.size(0), hidden_states.size(1), self.all_head_size)
        return self.out_dropout(self.out_proj(context))
