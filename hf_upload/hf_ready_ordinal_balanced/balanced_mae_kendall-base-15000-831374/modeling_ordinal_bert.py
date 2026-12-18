"""Standalone cumulative ordinal BERT head for the staged Hugging Face models."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel, BertPreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


class BertForOrdinalRegression(BertPreTrainedModel):
    """Return K-1 cumulative logits for sentiment labels 1 through K.

    Expected score = 1 + sum(sigmoid(logits)). These logits are not nominal
    class logits and must not be decoded with softmax or argmax.
    Parameter names and forward calculations match model_trainer.py.
    """

    config_class = BertConfig
    accepts_loss_kwargs = False

    def __init__(self, config):
        super().__init__(config)
        self.num_classes = config.num_labels
        if self.num_classes < 2:
            raise ValueError("num_labels must be at least 2.")
        self.bert = BertModel(config)
        dropout = (config.classifier_dropout if config.classifier_dropout is not None
                   else config.hidden_dropout_prob)
        self.dropout = nn.Dropout(dropout)
        self.sentiment_score = nn.Linear(config.hidden_size, 1)
        self.first_threshold = nn.Parameter(torch.tensor(-2.0))
        self.threshold_deltas = nn.Parameter(torch.zeros(self.num_classes - 2))
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, BertForOrdinalRegression):
            nn.init.constant_(module.first_threshold, -2.0)
            nn.init.zeros_(module.threshold_deltas)

    def get_ordered_thresholds(self):
        if self.num_classes == 2:
            return self.first_threshold.reshape(1)
        remaining = self.first_threshold + torch.cumsum(F.softplus(self.threshold_deltas), dim=0)
        return torch.cat([self.first_threshold.reshape(1), remaining])

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None,
                labels=None, **kwargs):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                            token_type_ids=token_type_ids, return_dict=True)
        latent_score = self.sentiment_score(self.dropout(outputs.pooler_output))
        logits = latent_score - self.get_ordered_thresholds().unsqueeze(0)
        loss = None
        if labels is not None:
            labels = labels.long()
            levels = torch.arange(1, self.num_classes, device=labels.device).unsqueeze(0)
            targets = (labels.unsqueeze(1) > levels).float()
            loss = F.binary_cross_entropy_with_logits(logits, targets)
        return SequenceClassifierOutput(loss=loss, logits=logits,
                                        hidden_states=outputs.hidden_states,
                                        attentions=outputs.attentions)
