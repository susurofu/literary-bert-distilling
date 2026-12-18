"""Generate publication LaTeX for five BERT backbones at size label 15,000.

Run from the project directory. Main tables use retained seeds after removing
4–6-only runs; --all-seeds-main selects the unfiltered versions instead.
Requires only the existing evaluation CSVs, NumPy, and pandas.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from hemingway_model_comparison import evaluate_seed, summarize_seed_results
from sentiment_evaluation import SentimentEvaluator


BACKBONES = ("large", "base", "medium", "small", "mini")
HEADS = ("ordinal", "classifier", "regression")
METRICS = ("MAE", "Pearson r", "Spearman rho", "Kendall tau", "Precision (±1)", "Accuracy (±1)")
SOURCE_BASELINES = ("Gemma 4 31B (teacher model)", "twt_roberta", "twt_roberta_xlm")
CONSTANT_BASELINE = "Constant neutral (score = 5)"
BASELINES = (*SOURCE_BASELINES, CONSTANT_BASELINE)
BASELINE_LABELS = {
    "Gemma 4 31B (teacher model)": "Gemma 4 31B (teacher)",
    "twt_roberta": r"\texttt{twt\_roberta}",
    "twt_roberta_xlm": r"\texttt{twt\_roberta\_xlm}",
    CONSTANT_BASELINE: r"Constant neutral ($\hat{y}=5$)",
}
MACROS = r"""% Requires \usepackage{booktabs,graphicx} in the preamble.
\providecommand{\modelmetric}[3]{\shortstack{$#1$\\{\scriptsize$[#2,\,#3]$}}}
\providecommand{\modelpoint}[1]{\shortstack{$#1$\\{\scriptsize ---}}}
\providecommand{\modelundefined}{\shortstack{---\\{\scriptsize ---}}}
"""


def constant_baseline_summary(project_dir, *, non_neutral=False):
    """Use identical sentence masks and score conventions to the trained heads."""
    with (project_dir / "human_average_arc.pkl").open("rb") as handle:
        reference = np.asarray(pickle.load(handle), dtype=float)
    metrics = evaluate_seed(reference, np.full(len(reference), 5.0))
    group = {"head": "baseline", "model": CONSTANT_BASELINE, "training_size": 0}
    results = pd.DataFrame([{**group, **metrics}])
    inventory = pd.DataFrame([{
        **group, "n_expected": 1, "n_available": 1, "n_missing": 0, "missing_seeds": "",
        "n_sentences": metrics["n_sentences"],
        "n_sentences_non_neutral": metrics["n_sentences_non_neutral"],
    }])
    summary = summarize_seed_results(
        results, inventory, sentence_subset="non-neutral" if non_neutral else "all",
    )
    return summary.loc[summary.metric.isin(METRICS)].copy()


def constant_baseline_conventions(project_dir):
    """Record the rounding change from the old paper explicitly, for reference."""
    with (project_dir / "human_average_arc.pkl").open("rb") as handle:
        reference = np.asarray(pickle.load(handle), dtype=float)
    result = evaluate_seed(reference, np.full(len(reference), 5.0))
    rows = []
    for non_neutral in (False, True):
        scores = reference[(reference < 4) | (reference > 6)] if non_neutral else reference
        suffix = " (non-neutral)" if non_neutral else ""
        predictions = np.full(len(scores), 5.0)
        rows.append({
            "sentence_subset": "non-neutral" if non_neutral else "all",
            "n_sentences": len(scores), "constant_prediction": 5,
            "MAE": result[f"MAE{suffix}"],
            "rounded_precision_within_one": result[f"Precision (±1){suffix}"],
            "rounded_accuracy_within_one": result[f"Accuracy (±1){suffix}"],
            "original_raw_precision_within_one": SentimentEvaluator.precision_within_one(scores, predictions),
            "original_raw_accuracy_within_one": SentimentEvaluator.accuracy_within_one(scores, predictions),
        })
    return pd.DataFrame(rows)


def load_table_data(source_dir, *, non_neutral=False, filtered=False):
    prefix = "non_neutral_" if non_neutral else ""
    policy = "filtered" if filtered else "all"
    frame = pd.read_csv(source_dir / f"{prefix}{policy}_seeds_summary.csv")
    trained = frame.loc[
        frame.training_size.eq(15000) & frame.model.isin(BACKBONES)
        & frame["head"].isin(HEADS) & frame.metric.isin(METRICS)
    ].copy()
    expected = {(head, model, metric) for head in HEADS for model in BACKBONES for metric in METRICS}
    observed = set(trained[["head", "model", "metric"]].itertuples(index=False, name=None))
    if observed != expected or len(trained) != len(expected):
        raise ValueError("Missing or duplicated trained-model metrics for the 15,000 case")
    if not trained["n"].eq(trained.n_selected).all():
        raise ValueError("Metric counts differ from selected seed counts; table needs per-metric n")
    if not np.isfinite(trained[["mean", "ci_low", "ci_high"]]).all().all():
        raise ValueError("Undefined trained-model metric or confidence interval")
    if not np.isclose(trained.confidence, 0.95).all():
        raise ValueError("Expected 95% confidence intervals")
    if not filtered and not trained.n_selected.eq(20).all():
        raise ValueError("The main all-seed table requires all 20 seeds")

    baseline_name = "baseline_non_neutral_summary.csv" if non_neutral else "baseline_all_summary.csv"
    baseline = pd.read_csv(source_dir / baseline_name)
    baseline = baseline.loc[baseline.model.isin(SOURCE_BASELINES) & baseline.metric.isin(METRICS)].copy()
    if len(baseline) != len(SOURCE_BASELINES) * len(METRICS) or baseline.duplicated(["model", "metric"]).any():
        raise ValueError("Missing or duplicated baseline metrics")
    baseline = pd.concat([
        baseline, constant_baseline_summary(source_dir.parent.parent, non_neutral=non_neutral)
    ], ignore_index=True)
    finite = np.isfinite(baseline["mean"])
    if (not baseline.loc[finite, "n"].eq(1).all() or not baseline.loc[~finite, "n"].eq(0).all()
            or not baseline.ci_low.isna().all() or not baseline.ci_high.isna().all()):
        raise ValueError("Baselines must be single fixed prediction sets without seed CIs")
    sentences = 305 if non_neutral else 1923
    if not trained.n_evaluated_sentences.eq(sentences).all() or not baseline.n_evaluated_sentences.eq(sentences).all():
        raise ValueError("Unexpected evaluation sentence count")
    trained["row_type"] = "trained"
    baseline["row_type"] = "fixed baseline"
    combined = pd.concat([trained, baseline], ignore_index=True)
    combined["table_sentence_subset"] = "non-neutral" if non_neutral else "all"
    combined["table_seed_policy"] = "filtered" if filtered else "all"
    return trained, baseline, combined


def render_table(trained, baseline, *, non_neutral=False, filtered=False, label_suffix=""):
    """Mean above CI; bold best displayed mean within each backbone block."""
    group_data = trained.set_index(["model", "head", "metric"])
    baseline_data = baseline.set_index(["model", "metric"])
    rows = []
    for group_index, model in enumerate(BACKBONES):
        if group_index:
            rows.append(r"\midrule")
        best = {}
        for metric in METRICS:
            values = [float(f"{group_data.loc[(model, head, metric), 'mean']:.3f}") for head in HEADS]
            best[metric] = min(values) if metric == "MAE" else max(values)
        for head in HEADS:
            n = int(group_data.loc[(model, head, "MAE"), "n_selected"])
            cells = [f"{model} ({head})", str(n)]
            for metric in METRICS:
                record = group_data.loc[(model, head, metric)]
                value = f"{record['mean']:.3f}"
                if float(value) == best[metric]:
                    value = r"\mathbf{" + value + "}"
                cells.append(r"\modelmetric{" + value + "}{" + f"{record['ci_low']:.3f}"
                             + "}{" + f"{record['ci_high']:.3f}" + "}")
            rows.append(" & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    for name in BASELINES:
        if name == CONSTANT_BASELINE:
            rows.append(r"\midrule")
        cells = [BASELINE_LABELS[name], "---"]
        for metric in METRICS:
            value = baseline_data.loc[(name, metric), "mean"]
            cells.append(r"\modelpoint{" + f"{value:.3f}" + "}" if np.isfinite(value) else r"\modelundefined")
        rows.append(" & ".join(cells) + r" \\")

    scope = (r"non-neutral sentences ($n=305$; original human scores $<4$ or $>6$)"
             if non_neutral else r"all Hemingway sentences ($n=1{,}923$)")
    policy = (r"Trained-model runs whose predictions are confined to rounded classes 4--6 are excluded; "
              r"only large (regression) has $S=19$, and every other trained configuration has $S=20$. "
              if filtered else r"All trained configurations use $S=20$ seeds. ")
    caption = (
        r"Performance at the 15{,}000 training-size label on " + scope + ". "
        + r"Each trained-model cell shows the seed mean above its 95\% Student-$t$ confidence interval. "
        + policy
        + r"Lower MAE and higher other metrics are better. Bold marks the best displayed mean "
          r"among the three heads within each backbone (ties at three decimals share bold); "
          r"it does not indicate statistical significance. Fixed baselines have no seed interval. "
          r"Correlations are undefined for the constant-score-5 baseline. "
          r"MAE and correlations use original scores; $\pm1$ metrics use rounded labels clipped to $[1,10]$. "
          r"RoBERTa scores are min--max scaled to $[1,10]$ over the complete corpus."
    )
    subset_label = "nonneutral" if non_neutral else "overall"
    policy_label = "filtered" if filtered else "allseeds"
    label = f"tab:heads-15000-{subset_label}-{policy_label}{label_suffix}"
    return MACROS + r"""
\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{1.15}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lc*{6}{c}}
\toprule
Backbone (head) & $S$ & MAE $\downarrow$ & Pearson $r$ $\uparrow$ & Spearman $\rho$ $\uparrow$ & Kendall $\tau$ $\uparrow$ & Prec.\ $(\pm1)$ $\uparrow$ & Acc.\ $(\pm1)$ $\uparrow$ \\
\midrule
""" + "\n".join(rows) + "\n" + r"""\bottomrule
\end{tabular}%
}
\caption{""" + caption + "}\n\\label{" + label + "}\n\\end{table*}\n"


def write_tables(project_dir=".", *, filtered_main=True):
    project_dir = Path(project_dir).resolve()
    source_dir = project_dir / "results" / "hemingway_model_comparison"
    output_dir = project_dir / "results" / "preprint_tables_15000"
    output_dir.mkdir(parents=True, exist_ok=True)
    tex, data = {}, []
    for filtered in (False, True):
        policy = "filtered" if filtered else "all_seeds"
        for non_neutral in (False, True):
            scope = "non_neutral" if non_neutral else "overall"
            trained, baseline, combined = load_table_data(
                source_dir, non_neutral=non_neutral, filtered=filtered,
            )
            content = render_table(trained, baseline, non_neutral=non_neutral, filtered=filtered)
            tex[filtered, non_neutral] = content
            (output_dir / f"table_15000_{scope}_{policy}.tex").write_text(content, encoding="utf-8")
            data.append(combined)
    for non_neutral in (False, True):
        scope = "non_neutral" if non_neutral else "overall"
        (output_dir / f"table_15000_{scope}.tex").write_text(tex[filtered_main, non_neutral], encoding="utf-8")
    combined_tex = tex[filtered_main, False] + "\n\n" + tex[filtered_main, True]
    (output_dir / "tables_15000.tex").write_text(combined_tex, encoding="utf-8")
    (output_dir / "preview_15000.tex").write_text(r"""\documentclass[10pt,twocolumn]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage{booktabs,graphicx}
\begin{document}
\input{tables_15000.tex}
\end{document}
""", encoding="utf-8")
    pd.concat(data, ignore_index=True).to_csv(output_dir / "table_data_15000.csv", index=False)
    constant_baseline_conventions(project_dir).to_csv(
        output_dir / "constant_prediction_metrics.csv", index=False,
    )
    main_policy = "filtered seeds" if filtered_main else "all 20 seeds"
    (output_dir / "README.md").write_text(f"""# Preprint tables: training-size label 15,000

Main tables use **{main_policy}** and five backbones: large, base, medium,
small, and mini. Each block orders heads as ordinal, classifier, regression.
The teacher and both RoBERTa models appear as fixed baselines. A separate final
block gives the constant-neutral predictor (score 5 for every sentence).

- `table_15000_overall.tex`: all 1,923 sentences.
- `table_15000_non_neutral.tex`: the 305 sentences with original human score <4 or >6.
- `tables_15000.tex`: both main tables, self-contained and ready for inclusion.
- `*_all_seeds.tex` and `*_filtered.tex`: explicitly named policy variants.
- `table_data_15000.csv`: unrounded source values, intervals, and counts for all four variants.
- `constant_prediction_metrics.csv`: constant-score-5 metrics under current rounded
  tolerance rules and the original paper's raw-score tolerance rules.

Add `\\usepackage{{booktabs,graphicx}}` to the preamble. Copy `tables_15000.tex`
into your paper project and use `\\input{{tables_15000.tex}}`. These are
`table*` environments for a two-column preprint. For a one-column paper,
change `table*` to `table` (including the closing environment).

Mean values are shown above 95% confidence intervals. Bold marks best means
within each backbone at the displayed precision; it is not a significance test.
Precision/accuracy are on the 0–1 scale and use rounded/clipped ±1 labels.
RoBERTa scores use the original full-corpus min–max scaling to 1–10.
The fixed baseline rows have no interval across training seeds.
Pearson, Spearman, and Kendall are undefined for constant predictions and are
shown as dashes, never as zero.

With the current rounded-label ±1 convention, constant-score-5 accuracy is
0.916797 overall and 0.475410 on non-neutral sentences. With the original
paper's raw-score ±1 convention, these values are 0.841394 and 0.000000.
The non-neutral mask uses original human scores <4 or >6; scores such as 3.5
and 6.5 are retained in this subset but round to 4 and 6, within one of 5.
MAE is unchanged by this tolerance-metric convention.

At this size, filtering changes only large (regression), from 20 to 19 seeds.
Thus the all-seed and filtered tables are not identical for that row.
Different heads use their saved training configurations; these are not labeled
as a comparison under identical optimization settings.

To compile a standalone preview if LaTeX is installed:

```sh
cd results/preprint_tables_15000
pdflatex -interaction=nonstopmode -halt-on-error preview_15000.tex
```

Regenerate from the project directory:

```sh
.venv/bin/python prepare_preprint_tables_15000.py
# Or use --all-seeds-main for unfiltered main tables.
```
""", encoding="utf-8")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--all-seeds-main", action="store_true")
    policy.add_argument("--filtered-main", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    print(write_tables(filtered_main=not args.all_seeds_main))
