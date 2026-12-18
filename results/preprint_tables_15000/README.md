# Preprint tables: training-size label 15,000

Main tables use **filtered seeds** and five backbones: large, base, medium,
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

Add `\usepackage{booktabs,graphicx}` to the preamble. Copy `tables_15000.tex`
into your paper project and use `\input{tables_15000.tex}`. These are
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
