# class for model training 

from __future__ import annotations

from pathlib import Path
import json
import random
from time import perf_counter

from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets import Dataset
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    BertModel,
    BertPreTrainedModel,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.modeling_outputs import SequenceClassifierOutput


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _EpochLoggingTrainer(Trainer):
    """Collect a sample-weighted training loss without an extra training pass."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        batch_size = inputs["labels"].shape[0] if model.training else 0
        result = super().compute_loss(
            model, inputs, return_outputs=return_outputs, **kwargs
        )
        if model.training:
            loss = result[0] if return_outputs else result
            self.epoch_loss_sum += loss.detach().float() * batch_size
            self.epoch_sample_count += batch_size
        return result


class _EpochLoggingCallback(TrainerCallback):
    def __init__(self, owner, evaluate_test):
        self.owner = owner
        self.evaluate_test = evaluate_test
        self.pending_epoch = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.started_at = perf_counter()
        self.owner._append_training_log("Training started")

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.epoch_started_at = perf_counter()
        trainer = self.owner.trainer
        trainer.epoch_loss_sum = torch.zeros((), device=args.device, dtype=torch.float32)
        trainer.epoch_sample_count = 0

    def on_epoch_end(self, args, state, control, **kwargs):
        trainer = self.owner.trainer
        totals = torch.stack([
            trainer.epoch_loss_sum,
            trainer.epoch_loss_sum.new_tensor(trainer.epoch_sample_count),
        ])
        totals = trainer.accelerator.reduce(totals, reduction="sum").tolist()
        self.pending_epoch = {
            "epoch": float(state.epoch),
            "step": state.global_step,
            "training_loss": totals[0] / totals[1] if totals[1] else None,
            "epoch_training_seconds": perf_counter() - self.epoch_started_at,
        }
        # Always evaluate and checkpoint epoch boundaries, even with step schedules.
        control.should_log = True
        control.should_evaluate = True
        control.should_save = True
        return control

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if self.pending_epoch is None:
            return
        trainer = self.owner.trainer
        record = self.pending_epoch
        record["validation"] = dict(metrics)
        if self.evaluate_test:
            # predict() avoids recursively invoking evaluation/early-stopping callbacks.
            results = trainer.predict(self.owner.test_dataset, metric_key_prefix="test")
            record["test"] = dict(results.metrics)
        record["epoch_seconds"] = perf_counter() - self.epoch_started_at
        record["elapsed_training_seconds"] = perf_counter() - self.started_at
        self.owner.training_history.append(record)
        self.pending_epoch = None
        trainer.log({
            key: value for key, value in record.items()
            if key not in ("validation", "test", "step")
        } | record["validation"] | record.get("test", {}))
        if state.is_world_process_zero:
            print(f"\nEpoch {record['epoch']:g} details: {json.dumps(record)}")
        self.owner.total_training_seconds = record["elapsed_training_seconds"]
        self.owner._save_training_details()

    def on_save(self, args, state, control, **kwargs):
        self.owner._save_training_details(
            Path(args.output_dir) / f"checkpoint-{state.global_step}"
        )

    def on_train_end(self, args, state, control, **kwargs):
        self.owner.total_training_seconds = perf_counter() - self.started_at
        self.owner._append_training_log(
            f"Training finished | elapsed_seconds={self.owner.total_training_seconds:.2f}"
        )
        self.owner._save_training_details()
        self.owner.trainer.log({
            "total_training_seconds": self.owner.total_training_seconds
        })
        if state.is_world_process_zero:
            print(f"\nTotal training time: {self.owner.total_training_seconds:.2f} seconds")


class _LossPlotCallback(TrainerCallback):
    """Refresh one notebook plot alongside Trainer's existing metrics table."""

    def __init__(self, owner):
        self.owner = owner
        self.rows_by_step = {}
        self.display_handle = None
        self.display = None
        self.active = False

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
        except ImportError as exc:
            raise ImportError(
                "Loss plotting requires matplotlib. Install it or use train(plot_losses=False)."
            ) from exc

        # Use a non-interactive canvas so scripts never open a blocking GUI window.
        self.figure = Figure(figsize=(8, 4.5))
        FigureCanvasAgg(self.figure)
        self.axes = self.figure.subplots()
        self.owner.loss_plot_path = Path(args.output_dir) / "loss_curve.png"
        self.owner.loss_plot_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from IPython import get_ipython
        except ImportError:
            pass
        else:
            shell = get_ipython()
            if shell is not None and getattr(shell, "kernel", None) is not None:
                from IPython.display import Image, display

                self.image = Image
                self.display = display
        self.active = True

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not self.active or not state.is_world_process_zero or not logs:
            return
        row = self.rows_by_step.get(state.global_step)
        values = {}
        training_loss = logs.get("loss")
        if training_loss is None and (row is None or "training_loss" not in row):
            training_loss = logs.get("training_loss")
        if training_loss is not None:
            values["training_loss"] = float(training_loss)
        if logs.get("eval_loss") is not None:
            values["validation_loss"] = float(logs["eval_loss"])
        if not values:
            return

        if row is None:
            row = {"step": state.global_step, "epoch": float(state.epoch or 0)}
            self.rows_by_step[state.global_step] = row
            self.owner.loss_history.append(row)
        if all(row.get(key) == value for key, value in values.items()):
            return
        row.update(values)
        self._redraw()

    def _redraw(self):
        self.axes.clear()
        for key, label in (
            ("training_loss", "Training loss"),
            ("validation_loss", "Validation loss"),
        ):
            points = [row for row in self.owner.loss_history if key in row]
            if points:
                self.axes.plot(
                    [row["step"] for row in points],
                    [row[key] for row in points],
                    marker="o", markersize=4, label=label,
                )
        self.axes.set(
            title=f"{self.owner.model_class.__name__}: loss during training",
            xlabel="Training step", ylabel="Loss",
            xlim=(0, max(1, self.owner.loss_history[-1]["step"]) * 1.03),
        )
        self.axes.grid(alpha=0.25)
        self.axes.legend()
        self.figure.tight_layout()
        self.figure.savefig(self.owner.loss_plot_path, dpi=120)
        if self.display is not None:
            image = self.image(filename=str(self.owner.loss_plot_path))
            if self.display_handle is None:
                self.display_handle = self.display(image, display_id=True)
            else:
                self.display_handle.update(image)

    def on_train_end(self, args, state, control, **kwargs):
        self.active = False
        if state.is_world_process_zero:
            self.figure.clear()
            if self.owner.loss_history:
                print(f"\nLoss plot saved to: {self.owner.loss_plot_path}")


class BertForOrdinalRegression(BertPreTrainedModel):
    """
    BERT with a cumulative ordinal regression head.

    For 9-ordered classes, the model learns 8 probabilities:

        P(y > 1)
        P(y > 2)
        .
        P(y > 8)

    """

    # The loss is a batch mean; Trainer must scale it for gradient accumulation.
    accepts_loss_kwargs = False

    def __init__(self, config):
        super().__init__(config)

        self.num_classes = config.num_labels

        if self.num_classes < 2:
            raise ValueError("num_labels must be at least 2.")

        self.bert = BertModel(config)

        dropout_probability = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )

        self.dropout = nn.Dropout(dropout_probability)

        #0ne latent sentiment score for every sentence.
        self.sentiment_score = nn.Linear(
            config.hidden_size,
            1,
        )

        #k - 1 thresholds for K ordinal classes.
        self.first_threshold = nn.Parameter(torch.tensor(-2.0))

        self.threshold_deltas = nn.Parameter(torch.zeros(self.num_classes - 2))
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)

        if isinstance(module, BertForOrdinalRegression):
            nn.init.constant_(module.first_threshold, -2.0)
            nn.init.zeros_(module.threshold_deltas)

    def get_ordered_thresholds(self) -> torch.Tensor:
        """
        construct monotonically increasing thresholds.

        note: softplus(delta) is always positive, so every subsequent threshold is greater than the preceding threshold.
        """

        if self.num_classes == 2:
            return self.first_threshold.reshape(1)

        positive_deltas = F.softplus(self.threshold_deltas)

        remaining_thresholds = (self.first_threshold + torch.cumsum(positive_deltas, dim=0))

        return torch.cat([self.first_threshold.reshape(1),remaining_thresholds,])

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

        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)

        # shape: [batch_size, 1]
        latent_score = self.sentiment_score(pooled_output)

        # shape: [8] in the current case
        thresholds = self.get_ordered_thresholds()

        # shape: [batch_size, 8]
        # higher latent sentiment means that more thresholds
        # are likely to be crossed.
        logits = latent_score - thresholds.unsqueeze(0)

        loss = None

        if labels is not None:
            labels = labels.long()

            # [1, 2, ..., 8] 1 of 10 is guaranteed anywhere
            levels = torch.arange(
                1,
                self.num_classes,
                device=labels.device,
            ).unsqueeze(0)


            # e.g. label 7 -> [1, 1, 1, 1, 1, 1, 0, 0]
            ordinal_targets = (labels.unsqueeze(1) > levels).float()

            loss = F.binary_cross_entropy_with_logits(logits,ordinal_targets)

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class ModelTrainer:
    """

    Param

    base_model : str
        HF model identifier or local BERT checkpoint directory.
    dataset : str or Path or pd.DataFrame
    num_classes : int def 10
    max_len : int def 256
    output_dir : str or Path
    seed : int def 1111

    run: read_validate_data -> set_training_parameters ->
    tokenize_dataset -> train -> evaluate -> save_best_models
    """

    model_class = BertForOrdinalRegression

    def __init__(
        self,
        base_model: str,
        dataset: str | Path | pd.DataFrame,
        num_classes: int = 10,
        max_len: int = 256,
        output_dir: str | Path = "bert_sentiment_ordinal",
        seed: int = 1111,
    ) -> None:
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        if max_len < 1:
            raise ValueError("max_len must be a positive integer.")

        self.base_model = base_model
        self.dataset = dataset
        self.num_classes = num_classes
        self.max_len = max_len
        self.output_dir = str(output_dir)
        self.seed = seed

        self.df: pd.DataFrame | None = None
        self.train_df: pd.DataFrame | None = None
        self.validation_df: pd.DataFrame | None = None
        self.test_df: pd.DataFrame | None = None

        self.tokenizer = None
        self.train_dataset: Dataset | None = None
        self.validation_dataset: Dataset | None = None
        self.test_dataset: Dataset | None = None
        self.data_collator = None

        self.model: BertPreTrainedModel | None = None
        self.training_arguments: TrainingArguments | None = None
        self.trainer: Trainer | None = None
        self.test_results: dict | None = None
        self.checkpoint_results: pd.DataFrame | None = None
        self.training_history: list[dict] = []
        self.total_training_seconds: float | None = None
        self.loss_history: list[dict] = []
        self.loss_plot_path: Path | None = None

        self.early_stopping_patience = 4
        self._training_settings: dict = {}
        set_seed(self.seed)

    def read_validate_data(self) -> pd.DataFrame:
        if isinstance(self.dataset, pd.DataFrame):
            df = self.dataset.copy()
        else:
            df = pd.read_csv(self.dataset)

        df.rename(columns={"Sentence": "text", "Sentiment_score": "label"}, inplace=True)

        required_columns = {"text", "label"}
        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

        df = df[["text", "label"]].copy()
        df = df.dropna(subset=["text", "label"])
        df["text"] = df["text"].astype(str).str.strip()
        df = df[df["text"] != ""]
        df["label"] = pd.to_numeric(df["label"], errors="raise")

        if not np.all(df["label"] == np.floor(df["label"])):
            raise ValueError(f"Expected integer sentiment labels from 1 to {self.num_classes}.")
        df["label"] = df["label"].astype(int)

        if not df["label"].between(1, self.num_classes).all():
            invalid = sorted(df.loc[
                ~df["label"].between(1, self.num_classes), "label"
            ].unique())
            raise ValueError(
                f"Labels must be between 1 and {self.num_classes}. "
                f"Invalid labels: {invalid}"
            )

        df = df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
        self.df = df
        # clear downstream representations if data are read again.
        self.train_df = self.validation_df = self.test_df = None
        self.train_dataset = self.validation_dataset = self.test_dataset = None
        self.trainer = None
        self.test_results = None
        self.checkpoint_results = None

        print("Number of observations:", len(df))
        print("\nLabel distribution:")
        print(df["label"].value_counts().sort_index())
        return df

    def split_dataset(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """80/10/10 stratified split, with the same random seed."""
        if self.df is None:
            self.read_validate_data()

        train_df, temporary_df = train_test_split(
            self.df,
            test_size=0.20,
            random_state=self.seed,
            stratify=self.df["label"],
        )
        validation_df, test_df = train_test_split(
            temporary_df,
            test_size=0.50,
            random_state=self.seed,
            stratify=temporary_df["label"],
        )

        self.train_df = train_df
        self.validation_df = validation_df
        self.test_df = test_df
        self.train_dataset = self.validation_dataset = self.test_dataset = None

        print("\nSplit sizes:")
        print("Train:", len(train_df))
        print("Validation:", len(validation_df))
        print("Test:", len(test_df))
        return train_df, validation_df, test_df

    def set_training_parameters(
        self,
        *,
        early_stopping_patience: int | None = None,
        **training_overrides,
    ) -> TrainingArguments:

        if self.train_df is None:
            self.split_dataset()

        if early_stopping_patience is not None:
            if early_stopping_patience < 1:
                raise ValueError("early_stopping_patience must be >= 1")
            self.early_stopping_patience = early_stopping_patience

        defaults = dict(
            output_dir=self.output_dir,
            learning_rate=2e-5,
            weight_decay=0.01,
            warmup_steps=0.10,
            num_train_epochs=3,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            gradient_accumulation_steps=1,
            eval_strategy="steps",
            save_strategy="steps",
            logging_strategy="steps",
            eval_steps = 100,
            save_steps = 100,
            logging_steps=100,
            load_best_model_at_end=True,
            metric_for_best_model="mae",
            greater_is_better=False,
            save_total_limit=10,
            fp16=torch.cuda.is_available(),
            report_to="none",
            seed=self.seed,
            data_seed=self.seed,
        )
        defaults.update(self._training_settings)
        defaults.update(training_overrides)
        self.training_arguments = TrainingArguments(**defaults)
        self._training_settings = defaults
        return self.training_arguments

    def tokenize_dataset(self) -> tuple[Dataset, Dataset, Dataset]:
        if self.train_df is None:
            self.split_dataset()

        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)

        def tokenize_batch(batch: dict) -> dict:
            return self.tokenizer(
                batch["text"],
                truncation=True,
                max_length=self.max_len,
            )

        def make_dataset(frame: pd.DataFrame) -> Dataset:
            dataset = Dataset.from_pandas(
                frame.reset_index(drop=True),
                preserve_index=False,
            )
            dataset = dataset.rename_column("label", "labels")
            dataset = dataset.map(
                tokenize_batch,
                batched=True,
                remove_columns=["text"],
            )
            return dataset

        self.train_dataset = make_dataset(self.train_df)
        self.validation_dataset = make_dataset(self.validation_df)
        self.test_dataset = make_dataset(self.test_df)
        self.data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        return self.train_dataset, self.validation_dataset, self.test_dataset


    def logits_to_predictions(
        self, logits: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Original cumulative probability -> expected score -> integer score."""
        cumulative_probabilities = expit(logits)
        expected_scores = 1.0 + cumulative_probabilities.sum(axis=1)
        integer_predictions = np.rint(expected_scores)
        integer_predictions = np.clip(
            integer_predictions, 1, self.num_classes
        ).astype(int)
        return expected_scores, integer_predictions

    def compute_metrics(self, eval_prediction) -> dict[str, float]:
        logits, labels = eval_prediction
        labels = np.asarray(labels).astype(int)
        expected_scores, integer_predictions = self.logits_to_predictions(logits)

        mae = mean_absolute_error(labels, expected_scores)
        rmse = np.sqrt(mean_squared_error(labels, expected_scores))
        exact_accuracy = accuracy_score(labels, integer_predictions)
        within_one = np.mean(np.abs(integer_predictions - labels) <= 1)
        quadratic_kappa = cohen_kappa_score(
            labels, integer_predictions, weights="quadratic"
        )
        spearman_result = spearmanr(labels, expected_scores)
        spearman_correlation = float(spearman_result.statistic)
        if np.isnan(spearman_correlation):
            spearman_correlation = 0.0

        return {
            "mae": float(mae),
            "rmse": float(rmse),
            "accuracy": float(exact_accuracy),
            "within_1": float(within_one),
            "quadratic_kappa": float(quadratic_kappa),
            "spearman": spearman_correlation,
        }

    def _model_init_kwargs(self) -> dict:
        """Model configuration shared by initial training and saved checkpoints."""
        return {"num_labels": self.num_classes}

    def train(
        self,
        *,
        eval_steps: int | None = None,
        save_steps: int | None = None,
        eval_strategy: str | None = None,
        save_strategy: str | None = None,
        resume_from_checkpoint: str | bool | None = None,
        evaluate_test: bool = True,
        plot_losses: bool = True,
    ):
        """Train with epoch checkpoints and training_details.json histories.

        Each epoch records mean training loss, validation metrics, and (when
        evaluate_test=True) test metrics. Times are wall-clock seconds for this
        call, including in-training evaluation; resumed epochs may be partial.
        Existing step-based evaluation and checkpoint schedules still apply.
        Start/finish timestamps and elapsed seconds are appended to training.log.
        By default a live training/validation loss plot updates alongside the
        notebook metrics table and is saved as loss_curve.png. Set plot_losses=False
        to disable it. The plot uses the configured logging/evaluation intervals.
        """

        # do not replace the hyperparameters previously set by the caller.
        overrides = {}
        if eval_steps is not None:
            overrides["eval_steps"] = eval_steps
        if save_steps is not None:
            overrides["save_steps"] = save_steps
        if eval_strategy is not None:
            overrides["eval_strategy"] = eval_strategy
        if save_strategy is not None:
            overrides["save_strategy"] = save_strategy

        if self.training_arguments is None or overrides:
            self.set_training_parameters(**overrides)
        if self.train_dataset is None:
            self.tokenize_dataset()

        self.training_history = []
        self.total_training_seconds = None
        self.loss_history = []
        self.loss_plot_path = None
        self._resume_from_checkpoint = resume_from_checkpoint
        self.model = self.model_class.from_pretrained(
            self.base_model,
            **self._model_init_kwargs(),
        )
        callbacks = [
            EarlyStoppingCallback(
                early_stopping_patience=self.early_stopping_patience
            ),
            _EpochLoggingCallback(self, evaluate_test=evaluate_test),
        ]
        if plot_losses:
            callbacks.append(_LossPlotCallback(self))
        self.trainer = _EpochLoggingTrainer(
            model=self.model,
            args=self.training_arguments,
            train_dataset=self.train_dataset,
            eval_dataset=self.validation_dataset,
            processing_class=self.tokenizer,
            data_collator=self.data_collator,
            compute_metrics=self.compute_metrics,
            callbacks=callbacks,
        )
        train_result = self.trainer.train(
            resume_from_checkpoint=resume_from_checkpoint
        )

        if evaluate_test:
            self.evaluate(split="test")
        return train_result

    def _append_training_log(self, message: str) -> None:
        """Append a timestamped event to the run's separate plain-text log."""
        if self.trainer is None or not self.trainer.is_world_process_zero():
            return
        destination = Path(self.training_arguments.output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        with (destination / "training.log").open("a", encoding="utf-8") as log_file:
            log_file.write(
                f"{timestamp} | {self.base_model} | {self.model_class.__name__} | {message}\n"
            )

    def _save_training_details(self, destination: str | Path | None = None) -> None:
        """Save history for this train() call; times include in-training evaluation."""
        if self.trainer is None or not self.trainer.is_world_process_zero():
            return
        destination = Path(
            destination if destination is not None else self.training_arguments.output_dir
        )
        destination.mkdir(parents=True, exist_ok=True)
        details = {
            "base_model": self.base_model,
            "model_class": self.model_class.__name__,
            "started_from_checkpoint": self._resume_from_checkpoint,
            "total_training_seconds": self.total_training_seconds,
            "epochs": self.training_history,
            "training_arguments": self.training_arguments.to_dict(),
        }
        (destination / "training_details.json").write_text(
            json.dumps(details, indent=2, default=str) + "\n", encoding="utf-8"
        )

    def evaluate(self, split: str = "test") -> dict[str, float]:
        """Evaluate the best loaded model on 'test' or 'validation'."""
        if self.trainer is None:
            raise RuntimeError("Train the model before calling evaluate().")
        if split not in ("test", "validation"):
            raise ValueError("split must be 'test' or 'validation'.")
        if self.test_dataset is None:
            self.tokenize_dataset()

        dataset = self.test_dataset if split == "test" else self.validation_dataset
        results = self.trainer.evaluate(dataset, metric_key_prefix=split)
        if split == "test":
            self.test_results = results
        print(f"\n{split.capitalize()} results:")
        for metric_name, metric_value in results.items():
            print(f"{metric_name}: {metric_value}")
        return results

    def evaluate_interim_models(
        self, split: str = "validation"
    ) -> pd.DataFrame:
        if self.training_arguments is None:
            self.set_training_parameters()
        if self.validation_dataset is None:
            self.tokenize_dataset()
        if split not in ("validation", "test"):
            raise ValueError("split must be 'validation' or 'test'.")

        checkpoints = sorted(
            (p for p in Path(self.output_dir).glob("checkpoint-*")
             if p.is_dir() and p.name.rsplit("-", 1)[-1].isdigit()
             and self._checkpoint_weight_files(p)),
            key=lambda p: int(p.name.rsplit("-", 1)[-1]),
        )
        if not checkpoints:
            raise FileNotFoundError(
                f"No checkpoints with model weights found in {self.output_dir!r}. "
                "Evaluate interim models before save_best_models(), or save with "
                "cleanup_checkpoints=False."
            )

        dataset = (self.validation_dataset if split == "validation" else self.test_dataset)
        rows = []
        best_checkpoint = (self.trainer.state.best_model_checkpoint if self.trainer is not None else None)

        for checkpoint in checkpoints:
            checkpoint_model = self.model_class.from_pretrained(str(checkpoint))
            checkpoint_trainer = Trainer(
                model=checkpoint_model,
                args=self.training_arguments,
                eval_dataset=dataset,
                processing_class=self.tokenizer,
                data_collator=self.data_collator,
                compute_metrics=self.compute_metrics,
            )
            metrics = checkpoint_trainer.evaluate(dataset, metric_key_prefix=split)
            rows.append({
                "checkpoint": str(checkpoint),
                "step": int(checkpoint.name.rsplit("-", 1)[-1]),
                "is_best": (
                    Path(best_checkpoint).resolve() == checkpoint.resolve()
                    if best_checkpoint is not None else False
                ),
                **metrics,
            })
            del checkpoint_trainer, checkpoint_model

        self.checkpoint_results = pd.DataFrame(rows)
        return self.checkpoint_results

    @staticmethod
    def _checkpoint_weight_files(directory: Path) -> list[Path]:
        """Standard Trainer weights, including sharded PyTorch/safetensors files."""
        return sorted({
            path
            for pattern in (
                "model.safetensors", "model-*.safetensors",
                "pytorch_model.bin", "pytorch_model-*.bin",
            )
            for path in directory.glob(pattern)
            if path.is_file()
        })

    def _cleanup_checkpoint_weights(self, saved_model_dir: Path) -> None:
        """Keep checkpoint logs/metadata, removing model and optimizer tensors."""
        # Only clean up after a separate model export has completed successfully.
        if not (saved_model_dir / "config.json").is_file() or not self._checkpoint_weight_files(saved_model_dir):
            raise RuntimeError(
                f"Saved model weights/config missing in {saved_model_dir}; "
                "checkpoint cleanup was not performed."
            )
        saved_path = saved_model_dir.resolve()
        removed_count = 0
        removed_bytes = 0
        for checkpoint in Path(self.output_dir).glob("checkpoint-*"):
            if (not checkpoint.is_dir() or checkpoint.is_symlink()
                    or not checkpoint.name.rsplit("-", 1)[-1].isdigit()):
                continue
            # The export may itself live inside a checkpoint directory.
            checkpoint_path = checkpoint.resolve()
            if checkpoint_path == saved_path or checkpoint_path in saved_path.parents:
                continue
            files = self._checkpoint_weight_files(checkpoint)
            files.extend(
                checkpoint / name for name in (
                    "model.safetensors.index.json", "pytorch_model.bin.index.json",
                    "optimizer.pt", "optimizer.bin",
                ) if (checkpoint / name).is_file()
            )
            for path in files:
                size = path.stat().st_size
                path.unlink()
                removed_count += 1
                removed_bytes += size
        message = (
            f"Checkpoint cleanup: removed {removed_count} model/optimizer files "
            f"({removed_bytes / 1024**2:.1f} MiB); kept logs and metadata."
        )
        self._append_training_log(message)
        print(message)

    def save_best_models(
        self,
        best_model_dir: str | Path | None = None,
        *,
        cleanup_checkpoints: bool = True,
    ) -> Path:
        """Export the selected model, then strip temporary checkpoint weights.

        Logs, trainer state, configuration and tokenizer files are retained.
        Set cleanup_checkpoints=False to keep checkpoints for resuming training
        or evaluating interim models after this call.
        """
        if self.trainer is None or self.tokenizer is None:
            raise RuntimeError("Train the model before saving it.")
        destination = Path(
            best_model_dir if best_model_dir is not None
            else Path(self.output_dir) / "best_model"
        )
        self.trainer.save_model(str(destination))
        self.tokenizer.save_pretrained(str(destination))
        self._save_training_details(destination)
        print(f"\nModel saved to: {destination}")
        if cleanup_checkpoints and self.trainer.is_world_process_zero():
            self._cleanup_checkpoint_weights(destination)
        return destination

    save_best_model = save_best_models
