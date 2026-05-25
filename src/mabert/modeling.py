# -*- coding: utf-8 -*-
"""Top-level MaBERT model classes."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from transformers.modeling_outputs import BaseModelOutput, MaskedLMOutput, SequenceClassifierOutput

from .configuration import MaBertConfig
from .embeddings import MaBertEmbeddings
from .encoder import MaBertEncoder
from .pretrained import MaBertPreTrainedModel


class MaBertModel(MaBertPreTrainedModel):
    """Shared MaBERT encoder backbone."""

    def __init__(self, config: MaBertConfig) -> None:
        super().__init__(config)
        self.embeddings = MaBertEmbeddings(config)
        self.encoder = MaBertEncoder(config)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embeddings.word_embeddings = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple[torch.Tensor], BaseModelOutput]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None:
            input_shape = input_ids.shape
            device = input_ids.device
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.shape[:-1]
            device = inputs_embeds.device
        else:
            raise ValueError("You must provide input_ids or inputs_embeds.")

        if attention_mask is None:
            attention_mask = torch.ones(input_shape, dtype=torch.long, device=device)
        elif attention_mask.dtype != torch.long:
            attention_mask = (attention_mask > 0).long()

        embedding_output = self.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
        )
        sequence_output = self.encoder(embedding_output, attention_mask=attention_mask)

        if not return_dict:
            return (sequence_output,)
        return BaseModelOutput(last_hidden_state=sequence_output)


class MaBertForMaskedLM(MaBertPreTrainedModel):
    """MaBERT with the token-level MLM head used during pretraining."""

    def __init__(self, config: MaBertConfig) -> None:
        super().__init__(config)
        self.mabert = MaBertModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
        if config.tie_word_embeddings:
            self.tie_weights()

    def get_input_embeddings(self) -> nn.Module:
        return self.mabert.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.mabert.set_input_embeddings(value)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple[torch.Tensor], MaskedLMOutput]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        outputs = self.mabert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
        )
        logits = self.lm_head(outputs.last_hidden_state)

        loss = None
        if labels is not None:
            loss = CrossEntropyLoss(ignore_index=-100)(logits.view(-1, logits.size(-1)), labels.view(-1))

        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        return MaskedLMOutput(loss=loss, logits=logits)


class MaBertForSequenceClassification(MaBertPreTrainedModel):
    """MaBERT with the paper's CLS-based classification head."""

    def __init__(self, config: MaBertConfig) -> None:
        super().__init__(config)
        self.num_labels = config.num_labels
        self.mabert = MaBertModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.mabert.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.mabert.set_input_embeddings(value)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple[torch.Tensor], SequenceClassifierOutput]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        outputs = self.mabert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
        )

        cls_representation = outputs.last_hidden_state[:, 0]
        logits = self.classifier(self.dropout(cls_representation))

        loss = None
        if labels is not None:
            loss = CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        return SequenceClassifierOutput(loss=loss, logits=logits)
