#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal MaBERT model smoke test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mabert import MaBertConfig, MaBertForMaskedLM, MaBertForSequenceClassification  # noqa: E402


def load_paper_config() -> MaBertConfig:
    config_path = ROOT / "configs" / "mabert_base.json"
    with config_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    config = MaBertConfig(**raw)
    assert config.mix_pattern_str == "MMTMMTMMTMMT"
    assert config.d_state == 16 and config.d_conv == 4 and config.expand == 2
    assert config.mamba_bidirectional is False
    assert config.use_padding_safe_masking is True
    return config


def make_tiny_config(num_labels: int = 3) -> MaBertConfig:
    return MaBertConfig(
        vocab_size=101,
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=16,
        mix_pattern="MMT",
        d_state=16,
        d_conv=4,
        expand=2,
        num_labels=num_labels,
    )


def main() -> None:
    paper_config = load_paper_config()
    print(f"paper_config_ok pattern={paper_config.mix_pattern_str}")

    if not torch.cuda.is_available():
        raise RuntimeError("mamba-ssm Mamba2 requires a CUDA-capable environment for this smoke test.")
    device = torch.device("cuda")

    config = make_tiny_config(num_labels=3)
    input_ids = torch.randint(0, config.vocab_size, (2, 8), device=device)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[0, 6:] = 0

    labels = input_ids.clone()
    labels[:, ::2] = -100

    mlm_model = MaBertForMaskedLM(config).to(device)
    mlm_out = mlm_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    assert mlm_out.logits.shape == (2, 8, config.vocab_size)
    assert torch.isfinite(mlm_out.loss)
    print(f"mlm_forward_ok logits={tuple(mlm_out.logits.shape)} loss={mlm_out.loss.item():.4f}")

    cls_model = MaBertForSequenceClassification(config).to(device)
    cls_labels = torch.tensor([0, 2], device=device)
    cls_out = cls_model(input_ids=input_ids, attention_mask=attention_mask, labels=cls_labels)
    assert cls_out.logits.shape == (2, config.num_labels)
    assert torch.isfinite(cls_out.loss)
    print(f"classification_forward_ok logits={tuple(cls_out.logits.shape)} loss={cls_out.loss.item():.4f}")


if __name__ == "__main__":
    main()
