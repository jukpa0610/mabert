# -*- coding: utf-8 -*-
"""Transformer and Mamba encoder blocks for MaBERT."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .attention import MaBertSelfAttention
from .configuration import MaBertConfig
from .feedforward import MaBertFeedForward
from .utils import apply_pad_mask


class MaBertTransformerBlock(nn.Module):
    """Pre-LN Transformer context block matching Equations 2-4."""

    def __init__(self, config: MaBertConfig) -> None:
        super().__init__()
        self.ln_attn = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = MaBertSelfAttention(config)
        self.ln_ffn = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ffn = MaBertFeedForward(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        attn_input = self.ln_attn(hidden_states)
        hidden_states = hidden_states + self.attention(attn_input, attention_mask)
        hidden_states = hidden_states + self.dropout(self.ffn(self.ln_ffn(hidden_states)))
        return hidden_states


class MaBertMambaBlock(nn.Module):
    """Padding-safe unidirectional Mamba sequential block matching Equations 5-7."""

    def __init__(self, config: MaBertConfig) -> None:
        super().__init__()
        try:
            from mamba_ssm.modules.mamba2 import Mamba2
        except Exception as exc:  # pragma: no cover - depends on CUDA extension install
            raise ImportError(
                "MaBERT requires mamba-ssm==2.3.0 with Mamba2. "
                "Install the dependencies listed in requirements.txt."
            ) from exc

        self.use_padding_safe_masking = bool(config.use_padding_safe_masking)
        self.ln_mamba = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mamba = Mamba2(
            d_model=config.hidden_size,
            d_state=config.d_state,
            d_conv=config.d_conv,
            expand=config.expand,
        )
        self.ln_ffn = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ffn = MaBertFeedForward(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def _mask(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if not self.use_padding_safe_masking:
            return x
        return apply_pad_mask(x, attention_mask)

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        normalized = self.ln_mamba(hidden_states)
        mamba_input = self._mask(normalized, attention_mask)

        # Eq. 6: zero the Mamba output before it enters the residual stream.
        mamba_output = self._mask(self.mamba(mamba_input), attention_mask)
        ssm_output = hidden_states + self.dropout(mamba_output)

        ffn_output = self.dropout(self.ffn(self.ln_ffn(ssm_output)))
        block_output = ssm_output + ffn_output

        # Eq. 7: prevent padding-position representations from propagating upward.
        return self._mask(block_output, attention_mask)
