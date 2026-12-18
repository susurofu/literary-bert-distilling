# %% [markdown]
# # Compare Hemingway sentiment models over 20 seeds
#
# Compare ordinal, regression, and classifier heads for BERT large, base,
# medium, small, mini, and tiny, separately at training sizes 1,000, 5,000,
# 10,000, 15,000, and 20,000. All use the same 1,923 Hemingway sentences and
# `human_average_arc.pkl` reference used in `evaluation.ipynb`.
#
# Run the cells below in order, or open `model_evaluation.ipynb`.
# This script also runs with `.venv/bin/python model_evaluation.py`.

# %%
import importlib
from pathlib import Path

import pandas as pd
from IPython.display import display

import hemingway_model_comparison

# Pick up helper changes when this cell is rerun in an existing kernel.
importlib.reload(hemingway_model_comparison)

from hemingway_model_comparison import (
    HEADS, MODELS, SEEDS, TRAINING_SIZES,
    add_baselines_to_table, average_metrics_table, comparison_table,
    load_baseline_results, load_seed_results, summarize_seed_results,
)

PROJECT_DIR = Path.cwd()  # Set to the repository directory if needed.
PREDICTION_DIR = "hemingway_sentiment_from_models"
REFERENCE_FILE = "human_average_arc.pkl"
SENTENCES_FILE = "sentiment_data/old_man_and_the_sea_sentences.json"
TEACHER_FILE = "sentiment_data/9 - Hemingway, Ernest - The Old Man and the Sea.csv"
MACHINE_FILE = "machine_arcs.pkl"
OUTPUT_DIR = PROJECT_DIR / "results" / "hemingway_model_comparison"
CONFIDENCE = 0.95

pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 60)

# %% [markdown]
# ## 1. Calculate metrics for each seed and check coverage
#
# MAE, Pearson r, Spearman rho, Kendall tau-b, and mean predicted score use
# original scores. Regression outputs are neither rescaled nor clipped for
# these metrics.
#
# For ±1 metrics, round human averages and predictions with NumPy `rint`
# (ties to even), then clip to [1, 10], matching the training label conversion.
# Accuracy (±1) is the fraction of sentences with absolute label error ≤ 1.
# Precision (±1) follows `SentimentEvaluator`: calculate that fraction within
# each observed predicted class, then average equally across those classes.
# It is macro tolerance precision, rather than average precision (AP).
#
# Each JSON's sentence order and text are checked against the original corpus.
# Missing files are reported; malformed or misaligned files stop evaluation.
# Non-neutral sentence metrics are also computed for every seed, using the
# old evaluation rule: original human reference score <4 or >6.

# %%
per_seed, inventory = load_seed_results(
    PROJECT_DIR,
    prediction_dir=PREDICTION_DIR,
    reference_file=REFERENCE_FILE,
    sentences_file=SENTENCES_FILE,
    heads=HEADS,
    training_sizes=TRAINING_SIZES,
    models=MODELS,
    seeds=SEEDS,
)
print(f"Loaded {len(per_seed):,} runs across {len(inventory)} groups.")
if per_seed.empty:
    raise ValueError("No predictions found; check PROJECT_DIR and PREDICTION_DIR")
print(f"Human reference mean: {per_seed['reference_mean'].iloc[0]:.4f}")
print(f"Non-neutral sentences: {per_seed['n_sentences_non_neutral'].iloc[0]:,} "
      f"of {per_seed['n_sentences'].iloc[0]:,}")
display(inventory.groupby(["head", "training_size"], sort=False)[
    ["n_expected", "n_available", "n_missing"]
].sum())
missing_runs = inventory.loc[inventory["n_missing"] > 0]
if not missing_runs.empty:
    print("Missing runs: summaries use available seeds only.")
    display(missing_runs)

# %% [markdown]
# ## 2. Average evaluation metrics across all 20 seeds
#
# Calculate each metric once per seed, then average the seed metrics within
# each (head, training size, BERT model) group. Do not average predictions
# across seeds before evaluating.
# The numeric averages table has one row per head/training-size/model, with
# columns for mean MAE, Pearson, Spearman, Kendall, precision ±1, and accuracy ±1.
# These are averages of evaluation metrics across seeds. `n_seeds` is the
# selected run count; each metric's n also reports how many values are defined.
#
# The interval is `mean ± t(0.975, n−1) × sample_SD / sqrt(n)` at 95% confidence.
# Here n is the number of finite seed metrics. Constant predictions have
# undefined correlations; they retain their other metrics and are listed in
# the audit below. Each table entry shows its own n. With n=0 the mean and
# interval are undefined; with n=1 only the mean is available. Endpoints are
# not clipped to a metric's range.
#
# These intervals describe variation over training seeds on this fixed
# Hemingway corpus, rather than uncertainty across texts or sentences.
#
# Add the old evaluation baselines: Gemma 4 31B (teacher), twt_roberta, and
# twt_roberta_xlm. Teacher scores are unchanged; each RoBERTa vector is min-max
# scaled to [1, 10] over all 1,923 sentences before selecting any subset.
# Baseline tolerance metrics use the same rounded classes as the trained heads.
# These are fixed prediction sets: n=1 and no seed-based CI. Baseline rows are
# copied into each training-size comparison for reference; they are unaffected
# by the trained-model seed filter. `n_seeds=1` on a baseline means one fixed
# prediction set, with no replicated or synthetic seed runs.

# %%
baseline_results, baseline_inventory = load_baseline_results(
    PROJECT_DIR, teacher_file=TEACHER_FILE, machine_file=MACHINE_FILE,
    reference_file=REFERENCE_FILE, sentences_file=SENTENCES_FILE,
)
baseline_all_summary = summarize_seed_results(
    baseline_results, baseline_inventory, confidence=CONFIDENCE,
)
baseline_non_neutral_summary = summarize_seed_results(
    baseline_results, baseline_inventory, sentence_subset="non-neutral",
    confidence=CONFIDENCE,
)
baseline_all_averages = average_metrics_table(baseline_all_summary)
baseline_non_neutral_averages = average_metrics_table(baseline_non_neutral_summary)
baseline_all_table = comparison_table(baseline_all_summary)
baseline_non_neutral_table = comparison_table(baseline_non_neutral_summary)
print("Teacher and RoBERTa baselines — all sentences:")
display(baseline_all_averages.droplevel("training_size").round(4))
print("Teacher and RoBERTa baselines — non-neutral sentences:")
display(baseline_non_neutral_averages.droplevel("training_size").round(4))

# %%
all_seeds_summary = summarize_seed_results(
    per_seed, inventory, confidence=CONFIDENCE,
)
all_seeds_table = add_baselines_to_table(comparison_table(all_seeds_summary), baseline_all_table)
all_seeds_averages = add_baselines_to_table(average_metrics_table(all_seeds_summary), baseline_all_averages)
print("Mean evaluation metrics across all 20 seeds per model group:")
display(all_seeds_averages.round(4))
print("Seed-averaged metrics with 95% confidence intervals:")
display(all_seeds_table)

# %% [markdown]
# ## 3. Exclude seeds whose predicted classes are confined to 4, 5, and 6
#
# Apply the rule separately to each head/model/training-size/seed run over
# the complete corpus. A run is excluded when **all rounded predictions are
# in {4, 5, 6}**, including runs using two or three of those classes. This is
# broader than a mathematically constant prediction. A constant prediction
# outside that set remains included under this rule.
#
# Regression predictions use the same rounded/clipped classes as the ±1
# metrics. MAE and correlations still use the original regression scores.
# Filtering changes the actual seed count, the sample SD, and the t critical
# value. Groups with no retained seeds remain in the tables with n=0.

# %%
excluded_seeds = per_seed.loc[per_seed["neutral_only"]].copy()
filtered_seeds_summary = summarize_seed_results(
    per_seed, inventory, exclude_neutral_only=True, confidence=CONFIDENCE,
)
filtered_seeds_table = add_baselines_to_table(comparison_table(filtered_seeds_summary), baseline_all_table)
filtered_seeds_averages = add_baselines_to_table(average_metrics_table(filtered_seeds_summary), baseline_all_averages)
print(f"Excluded {len(excluded_seeds):,} of {len(per_seed):,} runs.")
print("Mean evaluation metrics across the remaining seeds per model group:")
display(filtered_seeds_averages.round(4))
print("Remaining-seed averages with 95% confidence intervals:")
display(filtered_seeds_table)

# %% [markdown]
# ## 4. Average evaluation metrics for the excluded seeds themselves
#
# This additional table uses only runs whose rounded predictions are all
# within {4, 5, 6}. Its n_seeds is the excluded count in each model group.
# Correlations of strictly constant original predictions remain undefined.
# A group with no excluded runs has n_seeds=0 and undefined averages/CIs.

# %%
excluded_seeds_summary = summarize_seed_results(
    per_seed, inventory, seed_subset="excluded", confidence=CONFIDENCE,
)
excluded_seeds_averages = average_metrics_table(excluded_seeds_summary)
excluded_seeds_table = comparison_table(excluded_seeds_summary)
print("Mean evaluation metrics across only the excluded seeds:")
display(excluded_seeds_averages.round(4))
print("Excluded-seed averages with 95% confidence intervals:")
display(excluded_seeds_table)

# %% [markdown]
# ## 5. Display average metrics separately for each training size
#
# Each table averages seed-level metrics for each head and BERT model.
# The combined numeric tables and their confidence intervals are also saved.
# All-seed and retained-seed tables also include the three fixed baselines.

# %%
for training_size in TRAINING_SIZES:
    for label, averages in (
        ("averages across all 20 seeds", all_seeds_averages),
        ("averages after excluding 4–6-only runs", filtered_seeds_averages),
        ("averages for excluded runs only", excluded_seeds_averages),
    ):
        print(f"\nTraining size: {training_size:,} — {label}")
        display(averages.xs(training_size, level="training_size").round(4))

# %% [markdown]
# ## 6. Audit exclusions and undefined correlations
#
# Inspect the seed IDs, predicted classes, and original score ranges. The
# full exclusion list is also exported. `constant_raw_prediction` distinguishes
# identical original scores from runs merely confined to neutral classes.

# %%
audit_columns = [
    "head", "training_size", "model", "seed", "predicted_classes",
    "constant_raw_prediction", "raw_prediction_min", "raw_prediction_max",
]
display(excluded_seeds[audit_columns])
undefined_correlations = per_seed.loc[
    per_seed[["Pearson r", "Spearman rho", "Kendall tau"]].isna().any(axis=1)
]
print(f"Runs with undefined correlations: {len(undefined_correlations)}")
display(undefined_correlations[audit_columns])

# %% [markdown]
# ## 7. Evaluate non-neutral sentences for both seed policies
#
# Select sentences with original human reference score **<4 or >6**, exactly
# as in `SentimentEvaluator.compare()`. This includes fractional values such
# as 3.5 and 6.5. The sentence mask is applied before rounding and is identical
# for every model/seed. All six requested metrics, including Kendall tau,
# are recalculated on this subset for each seed, then averaged across seeds.
#
# Compare (1) all 20 seeds and (2) the remaining seeds after the existing
# 4–6-only prediction filter. Seed exclusion still uses the full corpus;
# it is not recalculated on the non-neutral subset. CIs use each metric's
# actual finite seed count. Correlations can become undefined when predictions
# are constant on the subset even if they varied on the complete corpus.

# %%
non_neutral_all_seeds_summary = summarize_seed_results(
    per_seed, inventory, sentence_subset="non-neutral", confidence=CONFIDENCE,
)
non_neutral_filtered_seeds_summary = summarize_seed_results(
    per_seed, inventory, sentence_subset="non-neutral",
    exclude_neutral_only=True, confidence=CONFIDENCE,
)
non_neutral_all_seeds_averages = add_baselines_to_table(
    average_metrics_table(non_neutral_all_seeds_summary), baseline_non_neutral_averages,
)
non_neutral_filtered_seeds_averages = add_baselines_to_table(
    average_metrics_table(non_neutral_filtered_seeds_summary), baseline_non_neutral_averages,
)
non_neutral_all_seeds_table = add_baselines_to_table(
    comparison_table(non_neutral_all_seeds_summary), baseline_non_neutral_table,
)
non_neutral_filtered_seeds_table = add_baselines_to_table(
    comparison_table(non_neutral_filtered_seeds_summary), baseline_non_neutral_table,
)
print("Non-neutral sentences — all-seed averages with 95% CIs:")
display(non_neutral_all_seeds_table)
print("Non-neutral sentences — averages after seed exclusion with 95% CIs:")
display(non_neutral_filtered_seeds_table)

# %%
for training_size in TRAINING_SIZES:
    for label, averages in (
        ("all 20 seeds", non_neutral_all_seeds_averages),
        ("remaining seeds after exclusion", non_neutral_filtered_seeds_averages),
    ):
        print(f"\nNon-neutral sentences, training size: {training_size:,} — {label}")
        display(averages.xs(training_size, level="training_size").round(4))

# %% [markdown]
# ## 8. Save averages, confidence intervals, and seed-level results
#
# The numeric summaries contain mean, sample SD, interval bounds, and actual
# n for each metric, plus expected/available/missing/excluded/retained counts.
# The display tables contain `mean [lower, upper] (n=...)` strings.
# The `*_averages.csv` files contain numeric averages of the six requested
# evaluation metrics across all seeds, remaining seeds, or excluded seeds.
# `non_neutral_*` files contain the equivalent averages, numeric CI summaries,
# and formatted CI tables evaluated only on the non-neutral sentences.
# Fixed baselines are included in the all/retained comparison tables and have
# their own metrics, inventory, and numeric summaries. Seed summaries continue
# to contain only trained models; the baseline summaries are saved separately.

# %%
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
for filename, frame in {
    "seed_metrics.csv": per_seed,
    "seed_inventory.csv": inventory,
    "baseline_metrics.csv": baseline_results,
    "baseline_inventory.csv": baseline_inventory,
    "baseline_all_summary.csv": baseline_all_summary,
    "baseline_non_neutral_summary.csv": baseline_non_neutral_summary,
    "baseline_all_averages.csv": baseline_all_averages.reset_index(),
    "baseline_non_neutral_averages.csv": baseline_non_neutral_averages.reset_index(),
    "excluded_neutral_only_seeds.csv": excluded_seeds,
    "all_seeds_summary.csv": all_seeds_summary,
    "filtered_seeds_summary.csv": filtered_seeds_summary,
    "excluded_seeds_summary.csv": excluded_seeds_summary,
    "all_seeds_table.csv": all_seeds_table.reset_index(),
    "filtered_seeds_table.csv": filtered_seeds_table.reset_index(),
    "excluded_seeds_table.csv": excluded_seeds_table.reset_index(),
    "all_seeds_averages.csv": all_seeds_averages.reset_index(),
    "filtered_seeds_averages.csv": filtered_seeds_averages.reset_index(),
    "excluded_seeds_averages.csv": excluded_seeds_averages.reset_index(),
    "non_neutral_all_seeds_summary.csv": non_neutral_all_seeds_summary,
    "non_neutral_filtered_seeds_summary.csv": non_neutral_filtered_seeds_summary,
    "non_neutral_all_seeds_averages.csv": non_neutral_all_seeds_averages.reset_index(),
    "non_neutral_filtered_seeds_averages.csv": non_neutral_filtered_seeds_averages.reset_index(),
    "non_neutral_all_seeds_table.csv": non_neutral_all_seeds_table.reset_index(),
    "non_neutral_filtered_seeds_table.csv": non_neutral_filtered_seeds_table.reset_index(),
}.items():
    frame.to_csv(OUTPUT_DIR / filename, index=False)
print(f"Saved comparison results to {OUTPUT_DIR}")
