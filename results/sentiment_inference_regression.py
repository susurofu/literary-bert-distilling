"""Batched inference for the BERT sentiment regressor trained with MAE loss."""

from __future__ import annotations

import numpy as np

from model_trainer_regression import BertForMAERegression
from sentiment_inference import _BertInference


class RegressionBertInference(_BertInference[float]):
    """Return raw continuous sentiment scores without rounding or clipping.

    Takes the same model_path, max_len, batch_size and device arguments as
    OrdinalBertInference. The model directory must contain the regression
    checkpoint and tokenizer saved by its ModelTrainer. Scores can fall outside
    the training label range because the head has no bounding activation.

    >>> predictor = RegressionBertInference("bert_sentiment_regression_mae/best_model")
    >>> scores = predictor.predict(
    ...     ["A wonderful day!", "A terrible experience."],
    ...     output_file="results/regression_predictions.json",
    ... )

    JSON records contain sentence and floating-point sentiment_score fields.
    """

    model_class = BertForMAERegression
    prediction_type = float
    json_prediction_key = "sentiment_score"

    def _decode_logits(self, logits: np.ndarray) -> list[float]:
        return logits.reshape(-1).astype(float).tolist()
