"""Multiclass BERT with cross-entropy loss and the shared training workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertPreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput

from model_trainer import ModelTrainer as _BaseModelTrainer


class BertForMulticlassClassification(BertPreTrainedModel):
    """Predict K independent class logits; input sentiment labels are 1..K."""

    accepts_loss_kwargs = False

    def __init__(self, config):
        super().__init__(config)
        if config.num_labels < 2:
            raise ValueError("num_labels must be at least 2.")
        self.num_labels = config.num_labels
        config.problem_type = "single_label_classification"
        config.id2label = {index: str(index + 1) for index in range(self.num_labels)}
        config.label2id = {label: index for index, label in config.id2label.items()}
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        self.classifier = nn.Linear(config.hidden_size, self.num_labels)
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        **kwargs,
    ):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        logits = self.classifier(self.dropout(outputs.pooler_output))
        loss = None
        if labels is not None:
            # Cross-entropy uses 0..K-1 internally; datasets stay on the 1..K scale.
            loss = F.cross_entropy(
                logits.view(-1, self.num_labels), labels.long().view(-1) - 1
            )
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class ModelTrainer(_BaseModelTrainer):
    """Regular classification with the ordinal trainer's splits, metrics and logs.

    MAE/RMSE and classification metrics use the argmax class on the original
    1..num_classes scale. The default best-checkpoint metric remains MAE.
    Inherited training.log records start/finish datetimes and elapsed seconds.
    train() also displays and saves live training/validation loss curves by default.
    """

    model_class = BertForMulticlassClassification

    def __init__(
        self,
        base_model: str,
        dataset: str | Path | pd.DataFrame,
        num_classes: int = 10,
        max_len: int = 256,
        output_dir: str | Path = "bert_sentiment_classifier",
        seed: int = 1111,
    ) -> None:
        super().__init__(base_model, dataset, num_classes, max_len, output_dir, seed)

    def logits_to_predictions(
        self, logits: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        integer_predictions = np.argmax(np.asarray(logits), axis=-1).astype(int) + 1
        return integer_predictions.astype(float), integer_predictions
