"""BERT with a single regression output, MAE loss and shared epoch logging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertPreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput

from model_trainer import ModelTrainer as _BaseModelTrainer


class BertForMAERegression(BertPreTrainedModel):
    """Predict a raw sentiment score with a linear head and mean absolute error."""

    accepts_loss_kwargs = False

    def __init__(self, config):
        super().__init__(config)
        if config.num_labels != 1:
            raise ValueError("MAE regression requires num_labels=1.")
        config.problem_type = "regression"
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        self.regressor = nn.Linear(config.hidden_size, 1)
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
        logits = self.regressor(self.dropout(outputs.pooler_output))
        loss = None
        if labels is not None:
            loss = F.l1_loss(
                logits.view(-1), labels.to(dtype=logits.dtype).view(-1)
            )
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class ModelTrainer(_BaseModelTrainer):
    """MAE regression on the same integer-labeled data and stratified splits.

    num_classes controls the sentiment label range (1..num_classes); the head
    always has one output. MAE/RMSE/Spearman use raw, unbounded predictions.
    Accuracy/kappa/within-one use rounded predictions clipped to that range.
    Inherited training.log records start/finish datetimes and elapsed seconds.
    train() also displays and saves live training/validation loss curves by default.
    """

    model_class = BertForMAERegression

    def __init__(
        self,
        base_model: str,
        dataset: str | Path | pd.DataFrame,
        num_classes: int = 10,
        max_len: int = 256,
        output_dir: str | Path = "bert_sentiment_regression_mae",
        seed: int = 1111,
    ) -> None:
        super().__init__(base_model, dataset, num_classes, max_len, output_dir, seed)

    def _model_init_kwargs(self) -> dict:
        return {"num_labels": 1, "problem_type": "regression"}

    def logits_to_predictions(
        self, logits: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        scores = np.asarray(logits).reshape(-1)
        integer_predictions = np.clip(
            np.rint(scores), 1, self.num_classes
        ).astype(int)
        return scores, integer_predictions
