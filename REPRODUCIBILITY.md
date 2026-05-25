# Reproducibility Notes

This supplementary package provides the model architecture code for MaBERT. It does not include corpora, pretrained checkpoints, preprocessing caches, training scripts, evaluation scripts, or generated result tables.

## Model Configuration

The paper default configuration is provided at `configs/mabert_base.json`.

Key architecture settings:

- encoder depth: 12 layers
- interleaving pattern: `MMTMMTMMTMMT`
- Mamba scan direction: unidirectional
- Mamba core: Mamba2
- Mamba state size: 16
- Mamba convolution width: 4
- Mamba expansion factor: 2
- hidden size: 768
- attention heads: 12
- feed-forward size: 3072
- dropout: 0.1
- position embeddings: learned absolute position embeddings
- padding-safe masking: enabled before Mamba, after Mamba, and at Mamba block output
- classification head: `[CLS] -> dropout -> linear`

## Pretraining Recipe Reported in the Paper

The paper uses a controlled MLM-only pretraining setup:

- corpus: BookCorpus + English Wikipedia
- objective: masked language modeling only, no NSP
- masking ratio: 0.15
- mask replacement: 80% `[MASK]`, 10% random token, 10% unchanged token
- base pretraining budget: 1M steps
- base length schedule: 900K steps at sequence length 128, then 100K steps at sequence length 512
- long-context adaptation: 10K continued MLM steps at sequence length 4096
- global batch size: 256
- optimizer: AdamW
- beta values: 0.9, 0.98
- epsilon: 1e-6
- peak learning rate: 6e-4
- warmup steps: 24K
- scheduler: linear decay
- weight decay: 0.01
- dropout: 0.1

## Downstream Evaluation Recipe Reported in the Paper

General language understanding:

- benchmark: GLUE
- tasks: CoLA, SST-2, MRPC, QQP, MNLI-m, MNLI-mm, QNLI, RTE
- maximum input length: 512
- optimizer: AdamW
- learning rate: 2e-5
- per-device batch size: 16
- gradient accumulation: 1
- epochs: 3
- warmup ratio: 0.10
- weight decay: 0.01
- seeds: 5
- checkpoint selection: best validation metric

Long-document classification:

- dataset: arXiv topic classification
- number of classes: 11
- maximum input lengths: 512, 1024, 2048, 4096
- optimizer: AdamW
- learning rate: 2e-5
- per-device batch size: 2
- gradient accumulation: 8
- effective batch size: 16
- epochs: 5
- warmup ratio: 0.06
- weight decay: 0.01
- early stopping: patience 3
- seeds: 5
- primary metric: macro-F1
- secondary metric: accuracy
- checkpoint selection: best validation macro-F1

## Data Sources

The model code does not download or redistribute datasets. To reproduce the paper experiments, obtain the datasets from their official or commonly used sources:

- BookCorpus or an available BookCorpus-compatible corpus
- English Wikipedia dump
- GLUE benchmark datasets
- arXiv topic classification dataset

Use the tokenizer and preprocessing protocol specified for each compared model when reproducing the controlled baseline experiments.

## Checkpoints

No pretrained checkpoint is included in this model-only package. If a checkpoint is released separately, load it with the classes in `src/mabert` and the matching `MaBertConfig`.

## Verification Included Here

Run:

```bash
python scripts/smoke_test.py
```

This checks that:

- the paper default config loads correctly
- the interleaving pattern is `MMTMMTMMTMMT`
- Mamba is unidirectional
- padding-safe masking is enabled
- MLM forward works on a tiny CUDA model
- sequence-classification forward works on a tiny CUDA model

The smoke test is not a training or benchmark reproduction script.
