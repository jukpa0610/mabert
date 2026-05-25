# MaBERT Supplementary Code

This repository contains the supplementary model code for MaBERT, an encoder-only interleaved Transformer-Mamba hybrid for masked language modeling and sequence classification.

The code is intentionally model-only: it provides the paper-faithful architecture, default model configuration, dependency list, and a minimal forward-pass smoke test. It does not include datasets, preprocessing pipelines, training loops, benchmark runners, checkpoints, generated tables, or experiment artifacts.

## Directory Structure

```text
mabert_supplementary/
  src/mabert/                  # MaBERT Python package
    configuration.py           # MaBertConfig
    embeddings.py              # token, position, and segment embeddings
    attention.py               # Transformer self-attention
    feedforward.py             # position-wise FFN
    blocks.py                  # Transformer and Mamba blocks
    encoder.py                 # interleaved encoder stack
    pretrained.py              # shared HF PreTrainedModel base
    modeling.py                # MaBertModel, MLM head, CLS classifier
    utils.py                   # padding and attention-mask helpers
  configs/mabert_base.json     # paper default model configuration
  scripts/smoke_test.py        # minimal import and forward test
  requirements.txt             # verified Python package versions
  LICENSE
  REPRODUCIBILITY.md
```

## Paper-Faithful Model Defaults

The default configuration in `configs/mabert_base.json` follows the MaBERT architecture described in the paper:

- 12-layer encoder with `MMTMMTMMTMMT` interleaving
- `M`: unidirectional Mamba2 sequential block
- `T`: Pre-LayerNorm Transformer context block
- Mamba configuration: `d_state=16`, `d_conv=4`, `expand=2`
- BERT-base hidden shape: hidden size 768, 12 attention heads, FFN size 3072
- learned absolute position embeddings
- two-stage padding-safe masking in each Mamba block:
  - mask normalized hidden states before the Mamba core
  - mask Mamba outputs before residual addition
  - mask the final Mamba block output before passing to upper layers
- MLM head over token-level contextual representations
- sequence classification head: `[CLS] -> dropout -> linear`

## Installation

The code was checked in the `mabert` conda environment with Python 3.10, CUDA, and the package versions listed in `requirements.txt`.

```bash
cd mabert_supplementary
pip install -r requirements.txt
```

`mamba-ssm` and `causal-conv1d` require CUDA-compatible builds. If your environment does not already provide matching CUDA wheels, install versions compatible with your local CUDA and PyTorch runtime.

## Smoke Test

Run the minimal validation script from this directory:

```bash
cd mabert_supplementary
python scripts/smoke_test.py
```

The script loads `configs/mabert_base.json` to verify the paper defaults, then runs MLM and sequence-classification forward passes with a tiny MaBERT instance. A CUDA-capable environment is required because Mamba2 uses CUDA kernels.

Expected output has this form:

```text
paper_config_ok pattern=MMTMMTMMTMMT
mlm_forward_ok logits=(2, 8, 101) loss=...
classification_forward_ok logits=(2, 3) loss=...
```

## Minimal Usage

This package uses a simple `src` layout and is not installed as a wheel. Add `src` to `PYTHONPATH` or insert it into `sys.path` before importing.

```python
import sys
sys.path.insert(0, "src")

import torch
from mabert import MaBertConfig, MaBertForMaskedLM, MaBertForSequenceClassification

config = MaBertConfig()
mlm_model = MaBertForMaskedLM(config).cuda()

input_ids = torch.randint(0, config.vocab_size, (2, 128), device="cuda")
attention_mask = torch.ones_like(input_ids)
labels = input_ids.clone()
labels[:, 1::2] = -100

out = mlm_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
print(out.loss, out.logits.shape)

cls_config = MaBertConfig(num_labels=3)
cls_model = MaBertForSequenceClassification(cls_config).cuda()
logits = cls_model(input_ids=input_ids, attention_mask=attention_mask).logits
print(logits.shape)
```

## Reproducibility Scope

This supplementary package is intended to disclose and validate the MaBERT model architecture. See `REPRODUCIBILITY.md` for the pretraining and downstream evaluation recipe reported in the paper, as well as notes about datasets and checkpoints that are not included in this model-only package.
