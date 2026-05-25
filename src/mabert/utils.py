# -*- coding: utf-8 -*-
"""Mask utilities for MaBERT."""

from __future__ import annotations

from typing import Optional

import torch


def apply_pad_mask(x: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
    if attention_mask is None:
        return x
    mask = (attention_mask > 0).to(dtype=x.dtype, device=x.device).unsqueeze(-1)
    return x * mask


def make_additive_attention_mask(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    keep = (attention_mask > 0).to(dtype=dtype)
    min_value = torch.finfo(dtype).min
    return (1.0 - keep[:, None, None, :]) * min_value
