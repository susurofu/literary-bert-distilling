---
language: "en"
library_name: "transformers"
base_model: "google-bert/bert-large-uncased"
tags: ["bert", "ordinal-regression", "sentiment-analysis", "literature", "custom_code"]
---

# Literary ordinal BERT — best_kendall_tau

A BERT-large model with a cumulative ordinal regression head,
trained using LLM-generated literary sentiment annotations on the 1–10 scale.
Scores 1–3 are negative, 4–6 near-neutral, and 7–10 positive.

## Selection and evaluation

Selected by **maximum Kendall tau-b**
across saved ordinal backbones, training-size labels, and individual seeds.
Runs whose rounded predictions were confined to classes 4, 5, and 6 were
excluded.

- Backbone: `google-bert/bert-large-uncased`
- Experiment training-size label: 15,000
- Training seed: 958784
- Evaluation: Hemingway's *The Old Man and the Sea*, averaged human annotations.
- All sentences: 1,923; non-neutral: 305.
- Non-neutral means original human score <4 or >6, before rounding.

| Metric | All sentences | Non-neutral sentences |
|---|---:|---:|
| MAE | 0.750390 | 0.978689 |
| Pearson r | 0.716545 | 0.882673 |
| Spearman rho | 0.687938 | 0.814752 |
| Kendall tau | 0.599620 | 0.669121 |
| Precision (±1) | 0.573312 | 0.649117 |
| Accuracy (±1) | 0.835153 | 0.721311 |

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

model_id = 'susurofu/literary-bert-ordinal-best-kendall-tau'  # Or the path to this local folder.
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
