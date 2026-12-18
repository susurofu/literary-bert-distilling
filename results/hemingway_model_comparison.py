"""Seed-level evaluation and Student-t intervals for saved Hemingway predictions.

No model checkpoints are loaded. See model_evaluation.ipynb for the workflow.
"""

from __future__ import annotations

import json
import pickle
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from sentiment_evaluation import SentimentEvaluator


HEADS = ("ordinal", "regression", "classifier")
TRAINING_SIZES = (1000, 5000, 10000, 15000, 20000)
MODELS = ("large", "base", "medium", "small", "mini", "tiny")
SEEDS = (
    903162, 8717, 757386, 624937, 830788,
    736147, 296773, 644061, 958784, 103173,
    915687, 786131, 600110, 831374, 588352,
    589351, 586973, 943538, 986394, 782340,
)
GROUP_COLUMNS = ["head", "training_size", "model"]
METRICS = (
    "MAE", "Pearson r", "Spearman rho", "Kendall tau",
    "Precision (±1)", "Accuracy (±1)", "Mean predicted score",
)


def rounded_classes(scores: np.ndarray) -> np.ndarray:
    """Match training: NumPy round-to-even, then clip to labels 1..10."""
    return np.clip(np.rint(scores), 1, 10).astype(int)


def _evaluation_metrics(reference: np.ndarray, predictions: np.ndarray) -> dict:
    """Calculate metrics on an aligned sentence subset, including empty ones."""
    if len(reference) == 0:
        return {metric: float("nan") for metric in METRICS}
    true_classes = rounded_classes(reference)
    pred_classes = rounded_classes(predictions)
    return {
        "MAE": float(np.mean(np.abs(reference - predictions))),
        "Pearson r": SentimentEvaluator._safe_correlation(reference, predictions, "pearson"),
        "Spearman rho": SentimentEvaluator._safe_correlation(reference, predictions, "spearman"),
        "Kendall tau": SentimentEvaluator._safe_correlation(reference, predictions, "kendall"),
        "Precision (±1)": SentimentEvaluator.precision_within_one(true_classes, pred_classes),
        "Accuracy (±1)": SentimentEvaluator.accuracy_within_one(true_classes, pred_classes),
        "Mean predicted score": float(predictions.mean()),
    }


def evaluate_seed(reference: np.ndarray, predictions: np.ndarray) -> dict:
    """Raw-score errors/correlations; rounded-class tolerance and filtering.

    Precision (±1) is macro tolerance precision over OBSERVED predicted classes,
    using the repository's existing definition. For each predicted class k,
    compute the fraction of its examples with rounded reference within k ± 1;
    then average these fractions equally. This is not average precision (AP).
    Accuracy (±1) weights sentences equally instead.
    """
    reference = SentimentEvaluator._as_scores(reference, "reference")
    predictions = SentimentEvaluator._as_scores(predictions, "predictions")
    if reference.shape != predictions.shape:
        raise ValueError("Reference and predictions must have the same length")
    pred_classes = rounded_classes(predictions)
    classes = np.unique(pred_classes)
    # Match the old evaluator: mask original human averages before rounding.
    non_neutral = (reference < 4) | (reference > 6)
    non_neutral_metrics = _evaluation_metrics(
        reference[non_neutral], predictions[non_neutral]
    )
    return {
        "n_sentences": len(reference),
        "n_sentences_non_neutral": int(non_neutral.sum()),
        "reference_mean": float(reference.mean()),
        **_evaluation_metrics(reference, predictions),
        **{f"{metric} (non-neutral)": value
           for metric, value in non_neutral_metrics.items()},
        "raw_prediction_min": float(predictions.min()),
        "raw_prediction_max": float(predictions.max()),
        "predicted_classes": ",".join(map(str, classes)),
        "n_predicted_classes": len(classes),
        "constant_raw_prediction": bool(np.all(predictions == predictions[0])),
        "neutral_only": bool(np.isin(classes, [4, 5, 6]).all()),
    }


def _load_reference_data(project_dir, reference_file, sentences_file):
    with (project_dir / reference_file).open("rb") as handle:
        reference = SentimentEvaluator._as_scores(pickle.load(handle), "reference")
    if np.any((reference < 1) | (reference > 10)):
        raise ValueError("Human reference scores must be in [1, 10]")
    sentences = json.loads((project_dir / sentences_file).read_text(encoding="utf-8"))
    if (not isinstance(sentences, list) or len(sentences) != len(reference)
            or any(not isinstance(sentence, str) for sentence in sentences)):
        raise ValueError("Reference sentences must be a string list aligned to scores")
    return reference, sentences


def load_baseline_results(
    project_dir: str | Path = ".",
    *,
    teacher_file: str | Path = "sentiment_data/9 - Hemingway, Ernest - The Old Man and the Sea.csv",
    machine_file: str | Path = "machine_arcs.pkl",
    reference_file: str | Path = "human_average_arc.pkl",
    sentences_file: str | Path = "sentiment_data/old_man_and_the_sea_sentences.json",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the teacher and two RoBERTa baselines from the old evaluation.

    RoBERTa arrays use their saved corpus order and are length-checked. Each
    is min-max scaled to 1..10 on the FULL corpus before any sentence masking.
    Teacher sentences are checked for exact alignment and scores are unchanged.
    Each baseline has one fixed prediction set, not 20 training seeds.
    training_size=0 is an internal marker; display copies use the compared size.
    """
    project_dir = Path(project_dir).expanduser().resolve()
    reference, sentences = _load_reference_data(project_dir, reference_file, sentences_file)
    teacher = pd.read_csv(project_dir / teacher_file)
    if not {"Sentence", "Sentiment_score"}.issubset(teacher.columns):
        raise ValueError("Teacher CSV requires Sentence and Sentiment_score columns")
    if teacher["Sentence"].tolist() != sentences:
        raise ValueError("Teacher sentence order/text does not match reference sentences")
    teacher_scores = SentimentEvaluator._as_scores(teacher["Sentiment_score"], "teacher")
    if np.any((teacher_scores < 1) | (teacher_scores > 10)):
        raise ValueError("Teacher scores must be in [1, 10]")
    with (project_dir / machine_file).open("rb") as handle:
        machine = pickle.load(handle)
    predictions = [("Gemma 4 31B (teacher model)", teacher_scores,
                    str(project_dir / teacher_file), "unchanged")]
    for key in ("twt_roberta", "twt_roberta_xlm"):
        scores = SentimentEvaluator._as_scores(machine[key], key)
        if len(scores) != len(reference):
            raise ValueError(f"{key} has {len(scores)} scores; expected {len(reference)}")
        scaled = np.asarray(SentimentEvaluator.linear_scaling_relative(scores))
        predictions.append((key, scaled, str(project_dir / machine_file),
                            "min-max to [1, 10] on full corpus"))

    rows, inventory = [], []
    for model, scores, source, transformation in predictions:
        group = {"head": "baseline", "training_size": 0, "model": model}
        result = evaluate_seed(reference, scores)
        rows.append({**group, "seed": None, "prediction_file": source,
                     "score_transformation": transformation, **result})
        inventory.append({
            **group, "n_expected": 1, "n_available": 1, "n_missing": 0,
            "missing_seeds": "", "n_sentences": result["n_sentences"],
            "n_sentences_non_neutral": result["n_sentences_non_neutral"],
        })
    return pd.DataFrame(rows), pd.DataFrame(inventory)


def load_seed_results(
    project_dir: str | Path = ".",
    *,
    prediction_dir: str | Path = "hemingway_sentiment_from_models",
    reference_file: str | Path = "human_average_arc.pkl",
    sentences_file: str | Path = "sentiment_data/old_man_and_the_sea_sentences.json",
    heads: tuple[str, ...] = HEADS,
    training_sizes: tuple[int, ...] = TRAINING_SIZES,
    models: tuple[str, ...] = MODELS,
    seeds: tuple[int, ...] = SEEDS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-seed metrics and an inventory, including missing groups.

    Every prediction sentence must match the reference sentence at that index.
    Missing files are listed in the inventory; malformed or misaligned files
    raise an error rather than silently changing the evaluation sample. Extra
    seeds for a requested model also raise an error.
    """
    project_dir = Path(project_dir).expanduser().resolve()
    if not heads or not training_sizes or not models or not seeds:
        raise ValueError("Heads, training sizes, models, and seeds must be nonempty")
    for name, values in (("heads", heads), ("training_sizes", training_sizes),
                         ("models", models), ("seeds", seeds)):
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate entries in {name}")
    if set(heads) - set(HEADS):
        raise ValueError(f"Unknown heads: {set(heads) - set(HEADS)}")
    reference, sentences = _load_reference_data(project_dir, reference_file, sentences_file)

    rows, inventory = [], []
    for head, size, model in product(heads, training_sizes, models):
        group = dict(zip(GROUP_COLUMNS, (head, size, model)))
        directory = project_dir / prediction_dir / head / str(size)
        expected_names = {f"{model}-{seed}.json" for seed in seeds}
        unexpected = {p.name for p in directory.glob(f"{model}-*.json")} - expected_names
        if unexpected:
            raise ValueError(f"Unexpected seed files in {directory}: {sorted(unexpected)}")
        missing, found = [], []
        key = "sentiment_score" if head == "regression" else "sentiment_label"
        for seed in seeds:
            path = directory / f"{model}-{seed}.json"
            if not path.is_file():
                missing.append(seed)
                continue
            try:
                records = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(records, list) or len(records) != len(reference):
                    raise ValueError(f"Expected {len(reference)} prediction records")
                for index, (record, sentence) in enumerate(zip(records, sentences)):
                    if record["sentence"] != sentence:
                        raise ValueError(f"Sentence order/text mismatch at row {index}")
                predictions = SentimentEvaluator._as_scores(
                    [record[key] for record in records], "predictions"
                )
                if head != "regression" and (
                    np.any(predictions != np.rint(predictions))
                    or np.any((predictions < 1) | (predictions > 10))
                ):
                    raise ValueError("Classifier/ordinal labels must be integers in [1, 10]")
                result = evaluate_seed(reference, predictions)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Invalid prediction file {path}: {exc}") from exc
            rows.append({**group, "seed": seed, "prediction_file": str(path), **result})
            found.append(seed)
        inventory.append({
            **group, "n_expected": len(seeds), "n_available": len(found),
            "n_missing": len(missing),
            "missing_seeds": ",".join(map(str, missing)),
            "n_sentences": len(reference),
            "n_sentences_non_neutral": int(((reference < 4) | (reference > 6)).sum()),
        })
    columns = [*GROUP_COLUMNS, "seed", "prediction_file", "n_sentences",
               "n_sentences_non_neutral", "reference_mean", *METRICS,
               *(f"{metric} (non-neutral)" for metric in METRICS),
               "raw_prediction_min", "raw_prediction_max",
               "predicted_classes", "n_predicted_classes", "constant_raw_prediction",
               "neutral_only"]
    return pd.DataFrame(rows, columns=columns), pd.DataFrame(inventory)


def mean_confidence_interval(
    values, confidence: float = 0.95
) -> dict[str, float | int]:
    """Student-t CI for the mean across finite seed metrics, using sample SD.

    Correlations undefined for constant score vectors are NaN and omitted only
    from that metric. Zero seeds => no mean/CI; one seed => mean but no CI.
    Endpoints are left untruncated, even for bounded metrics.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    mean = float(values.mean()) if n else float("nan")
    sd = float(values.std(ddof=1)) if n >= 2 else float("nan")
    margin = float(t.ppf((1 + confidence) / 2, df=n - 1) * sd / np.sqrt(n)) if n >= 2 else float("nan")
    return {"n": n, "mean": mean, "sd": sd, "ci_low": mean - margin,
            "ci_high": mean + margin}


def summarize_seed_results(
    per_seed: pd.DataFrame,
    inventory: pd.DataFrame,
    *,
    exclude_neutral_only: bool = False,
    seed_subset: str | None = None,
    sentence_subset: str = "all",
    confidence: float = 0.95,
) -> pd.DataFrame:
    """One row per group/metric; keep empty groups and actual metric counts.

    Filtering removes ONLY runs confined to rounded classes {4, 5, 6}.
    A run may use one, two, or all three of those classes. A constant prediction
    outside this set is retained; its correlations are undefined.
    seed_subset can select "all", "retained", or "excluded" runs. By default
    it follows exclude_neutral_only. n_selected is the number being averaged;
    n_retained/n_excluded describe application of the neutral-only filter.
    sentence_subset="non-neutral" evaluates reference scores <4 or >6, while
    seed eligibility still uses predictions over the complete corpus.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if seed_subset is None:
        seed_subset = "retained" if exclude_neutral_only else "all"
    if seed_subset not in {"all", "retained", "excluded"}:
        raise ValueError("seed_subset must be 'all', 'retained', or 'excluded'")
    if exclude_neutral_only and seed_subset != "retained":
        raise ValueError("exclude_neutral_only conflicts with seed_subset")
    if sentence_subset not in {"all", "non-neutral"}:
        raise ValueError("sentence_subset must be 'all' or 'non-neutral'")
    suffix = " (non-neutral)" if sentence_subset == "non-neutral" else ""
    if any(f"{metric}{suffix}" not in per_seed.columns for metric in METRICS):
        raise ValueError("Sentence-subset metrics are missing; rerun load_seed_results()")
    rows = []
    groups = dict(tuple(per_seed.groupby(GROUP_COLUMNS, sort=False)))
    for info in inventory.to_dict("records"):
        key = tuple(info[column] for column in GROUP_COLUMNS)
        group = groups.get(key, per_seed.iloc[:0])
        neutral = group["neutral_only"].astype(bool)
        selected = {
            "all": group,
            "retained": group.loc[~neutral],
            "excluded": group.loc[neutral],
        }[seed_subset]
        n_excluded = int(neutral.sum()) if seed_subset != "all" else 0
        for metric in METRICS:
            interval = mean_confidence_interval(selected[f"{metric}{suffix}"], confidence)
            rows.append({
                **info, "n_neutral_only": int(neutral.sum()),
                "n_excluded": n_excluded, "n_retained": len(group) - n_excluded,
                "seed_subset": seed_subset, "n_selected": len(selected),
                "sentence_subset": sentence_subset,
                "n_evaluated_sentences": info[
                    "n_sentences_non_neutral" if suffix else "n_sentences"
                ],
                "metric": metric, "confidence": confidence,
                **interval,
                "n_undefined": len(selected) - interval["n"],
            })
    return pd.DataFrame(rows)


def average_metrics_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Numeric seed-averaged evaluation metrics, one row per model group.

    n_seeds is the selected run count. Per-metric n columns expose undefined
    correlations. The optional mean predicted score is omitted here: these
    columns are averages of evaluation metrics, not averages of predictions.
    """
    metrics = [metric for metric in METRICS if metric != "Mean predicted score"]
    groups = summary.drop_duplicates(GROUP_COLUMNS).set_index(GROUP_COLUMNS)
    means = summary.pivot(index=GROUP_COLUMNS, columns="metric", values="mean")
    counts = summary.pivot(index=GROUP_COLUMNS, columns="metric", values="n")
    means = means.reindex(index=groups.index, columns=metrics)
    counts = counts.reindex(index=groups.index, columns=metrics)
    means.columns.name = None
    counts.columns.name = None
    counts = counts.rename(columns={metric: f"{metric} n" for metric in metrics})
    return pd.concat([
        groups[["n_selected", "n_evaluated_sentences"]].rename(
            columns={"n_selected": "n_seeds"}
        ),
        means, counts,
    ], axis=1)


def comparison_table(summary: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    """Wide display table: mean [CI low, CI high] (n=finite seed metrics)."""
    rows = []
    for key, group in summary.groupby(GROUP_COLUMNS, sort=False):
        first = group.iloc[0]
        row = dict(zip(GROUP_COLUMNS, key))
        row.update({column: int(first[column]) for column in (
            "n_expected", "n_available", "n_missing", "n_neutral_only",
            "n_excluded", "n_retained", "n_selected", "n_evaluated_sentences",
        )})
        for record in group.to_dict("records"):
            n = int(record["n"])
            if n == 0:
                value = "undefined (n=0)"
            elif n == 1:
                value = f"{record['mean']:.{digits}f} [CI undefined] (n=1)"
            else:
                value = (f"{record['mean']:.{digits}f} "
                         f"[{record['ci_low']:.{digits}f}, {record['ci_high']:.{digits}f}] "
                         f"(n={n})")
            row[record["metric"]] = value
        rows.append(row)
    return pd.DataFrame(rows).set_index(GROUP_COLUMNS)


def add_baselines_to_table(table: pd.DataFrame, baseline_table: pd.DataFrame) -> pd.DataFrame:
    """Append fixed baseline rows at each compared training size for display.

    Baseline metrics and counts stay unchanged; copying a reference row for
    each size never creates additional seeds or a seed-based confidence interval.
    """
    if list(table.index.names) != GROUP_COLUMNS or list(baseline_table.index.names) != GROUP_COLUMNS:
        raise ValueError("Tables must be indexed by head, training_size, model")
    if (table.index.get_level_values("head") == "baseline").any():
        raise ValueError("Comparison table already contains baseline rows")
    if not (baseline_table.index.get_level_values("head") == "baseline").all():
        raise ValueError("Baseline table must contain only baseline rows")
    blocks = [table]
    for size in table.index.get_level_values("training_size").unique():
        block = baseline_table.reset_index()
        block["training_size"] = size
        blocks.append(block.set_index(GROUP_COLUMNS))
    return pd.concat(blocks)
