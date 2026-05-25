# -*- coding: utf-8 -*-
"""Configuration for the paper-faithful MaBERT implementation."""

from __future__ import annotations

from typing import Iterable, List, Optional, Union

from transformers.configuration_utils import PretrainedConfig


def _default_mix_pattern(num_hidden_layers: int) -> str:
    # Paper final encoder: MMTMMTMMTMMT for 12 layers.
    return ("MMT" * ((num_hidden_layers + 2) // 3))[:num_hidden_layers]


def _parse_mix_pattern(pattern: Optional[Union[str, Iterable[str]]], num_hidden_layers: int) -> List[str]:
    if pattern is None:
        pattern = _default_mix_pattern(num_hidden_layers)
    if isinstance(pattern, str):
        tokens = [ch.upper() for ch in pattern.strip()]
    else:
        tokens = [str(ch).upper() for ch in pattern]

    if len(tokens) != int(num_hidden_layers):
        raise ValueError(f"mix_pattern length {len(tokens)} != num_hidden_layers {num_hidden_layers}")
    bad = [(idx, tok) for idx, tok in enumerate(tokens) if tok not in {"M", "T"}]
    if bad:
        raise ValueError(f"mix_pattern contains invalid tokens: {bad}")
    return tokens


class MaBertConfig(PretrainedConfig):
    """
    Configuration matching the MaBERT paper architecture.

    Defaults follow Appendix B for the final model:
    - 12 layers with MMTMMTMMTMMT interleaving
    - unidirectional Mamba2 blocks
    - d_state=16, d_conv=4, expand=2
    - BERT-base hidden size and attention dimensions
    - two-stage padding-safe masking enabled
    """

    model_type = "mabert"

    def __init__(
        self,
        vocab_size: int = 30522,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        hidden_act: str = "gelu",
        hidden_dropout_prob: float = 0.1,
        attention_probs_dropout_prob: float = 0.1,
        classifier_dropout: Optional[float] = None,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-12,
        pad_token_id: int = 0,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        mix_pattern: Optional[Union[str, Iterable[str]]] = None,
        use_padding_safe_masking: bool = True,
        tie_word_embeddings: bool = True,
        num_labels: int = 2,
        **kwargs,
    ) -> None:
        super().__init__(
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.intermediate_size = int(intermediate_size)
        self.hidden_act = str(hidden_act)
        self.hidden_dropout_prob = float(hidden_dropout_prob)
        self.attention_probs_dropout_prob = float(attention_probs_dropout_prob)
        self.classifier_dropout = (
            float(classifier_dropout) if classifier_dropout is not None else float(hidden_dropout_prob)
        )
        self.max_position_embeddings = int(max_position_embeddings)
        self.type_vocab_size = int(type_vocab_size)
        self.initializer_range = float(initializer_range)
        self.layer_norm_eps = float(layer_norm_eps)

        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.mix_pattern = "".join(_parse_mix_pattern(mix_pattern, self.num_hidden_layers))

        # The paper final model uses unidirectional Mamba scans in hybrid stacks.
        self.mamba_bidirectional = False
        self.mamba_core = "mamba2"

        # Paper final model applies both pre-core and post-block padding-safe masking.
        self.use_padding_safe_masking = bool(use_padding_safe_masking)
        self.use_padding_safe_masking_in = bool(use_padding_safe_masking)
        self.use_padding_safe_masking_out = bool(use_padding_safe_masking)

        self.num_labels = int(num_labels)
        self.is_decoder = False
        self.add_cross_attention = False

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")

    @property
    def mix_tokens(self) -> List[str]:
        return _parse_mix_pattern(self.mix_pattern, self.num_hidden_layers)

    @property
    def mix_pattern_str(self) -> str:
        return "".join(self.mix_tokens)
