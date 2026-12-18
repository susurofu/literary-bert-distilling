---
language: "en"
library_name: "transformers"
base_model: "google/bert_uncased_L-2_H-128_A-2"
tags: ["bert", "ordinal-regression", "sentiment-analysis", "literature", "custom_code"]
---

# Literary ordinal BERT-tiny — balanced_mae_kendall

A BERT-tiny model with a cumulative ordinal regression head,
trained using LLM-generated literary sentiment annotations on the 1–10 scale.
Scores 1–3 are negative, 4–6 near-neutral, and 7–10 positive.

## Selection and evaluation

Selected as the **equal-weight MAE/Kendall compromise for BERT-tiny**
across its eligible training-size labels and individual seeds.

Within this backbone's 82 eligible runs,
normalize MAE as `(MAE - min_MAE) / (max_MAE - min_MAE)` and Kendall cost as
`(max_tau - tau) / (max_tau - min_tau)`. Choose the smallest
`sqrt(0.5 * MAE_cost**2 + 0.5 * Kendall_cost**2)`.
A constant metric contributes zero. No eligible checkpoint improves one
metric without worsening the other for this selected model.

- Normalized MAE cost: 0.027990
- Normalized Kendall cost: 0.090891
- Distance from the normalized ideal (lower is better): 0.067248

Runs whose rounded predictions were confined to classes 4, 5, and 6 were
excluded.

- Backbone: `google/bert_uncased_L-2_H-128_A-2`
- Experiment training-size label: 20,000
- Training seed: 943538
- Evaluation: Hemingway's *The Old Man and the Sea*, averaged human annotations.
- All sentences: 1,923; non-neutral: 305.
- Non-neutral means original human score <4 or >6, before rounding.

| Metric | All sentences | Non-neutral sentences |
|---|---:|---:|
| MAE | 0.671867 | 1.070492 |
| Pearson r | 0.551641 | 0.752433 |
| Spearman rho | 0.485790 | 0.742896 |
| Kendall tau | 0.419993 | 0.606427 |
| Precision (±1) | 0.733390 | 0.754970 |
| Accuracy (±1) | 0.879355 | 0.754098 |

These are scores for this individual checkpoint, not averages over 20 seeds.
The Hemingway corpus was used to select this release candidate; these figures
are selection-set results rather than a fresh held-out evaluation. Evaluation
on additional literary works is needed to assess broader generalization.
MAE and correlations use original scores. ±1 metrics round scores using NumPy
ties-to-even and clip to [1,10]. Precision ±1 averages tolerance precision
equally across observed predicted classes.

## Usage

The bundled custom code implements the trained ordinal head. Review it before
enabling `trust_remote_code`. The output has **nine cumulative logits**, so
ordinary softmax/argmax sentiment-classification decoding is inappropriate.

```python
import numpy as np
import torch
from scipy.special import expit
from transformers import AutoModel, AutoTokenizer

model_id = 'susurofu/literary-bert-ordinal-tiny-balanced'  # Or the path to this local folder.
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModel.from_pretrained(model_id, trust_remote_code=True).eval()
texts = ["A wonderful day!", "A terrible loss."]
inputs = tokenizer(texts, padding=True, truncation=True, max_length=256,
                   return_tensors="pt")
with torch.inference_mode():
    logits = model(**inputs).logits.cpu().numpy()
scores = 1.0 + expit(logits).sum(axis=1)
labels = np.clip(np.rint(scores), 1, model.config.num_labels).astype(int)
print(scores, labels)
```

The published evaluation uses the rounded labels, matching the saved inference
outputs. Continuous expected scores are also available through this decoding.

## Provenance

- [Research paper](https://arxiv.org/abs/2611.02985)
- [Project](https://github.com/susurofu/literary-bert-distilling)
- `selection.json`: selection rules, individual metrics, source provenance.
- `training_configuration.json`: selected non-secret training arguments.
- `export_manifest.json`: file hashes and tested library versions.
