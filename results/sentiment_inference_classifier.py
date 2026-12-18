"""Batched inference for the cross-entropy BERT sentiment classifier."""

from __future__ import annotations

import numpy as np

from model_trainer_classifier import BertForMulticlassClassification
from sentiment_inference import _BertInference


class ClassifierBertInference(_BertInference[int]):
    """Return argmax sentiment labels on the original 1..num_classes scale.

    Takes the same model_path, max_len, batch_size and device arguments as
    OrdinalBertInference. The model directory must contain the classifier
    checkpoint and tokenizer saved by its ModelTrainer.

    >>> predictor = ClassifierBertInference("bert_sentiment_classifier/best_model")
    >>> labels = predictor.predict(
    ...     ["A wonderful day!", "A terrible experience."],
    ...     output_file="results/classifier_predictions.json",
    ... )

    JSON records contain sentence and integer sentiment_label fields.
    """

    model_class = BertForMulticlassClassification
    prediction_type = int
    json_prediction_key = "sentiment_label"

    def _decode_logits(self, logits: np.ndarray) -> list[int]:
        return (np.argmax(logits, axis=-1) + 1).tolist()
