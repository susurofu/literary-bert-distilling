"""Select ordinal checkpoints and stage standalone Hugging Face folders.

All operations are local. No Hub authentication, repository creation, or upload.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from hemingway_model_comparison import METRICS, MODELS, load_seed_results


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _write_json(path, value):
    Path(path).write_text(json.dumps(_json_value(value), indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weight_files(checkpoint):
    if (checkpoint / "model.safetensors").is_file():
        return [checkpoint / "model.safetensors"]
    index = checkpoint / "model.safetensors.index.json"
    if not index.is_file():
        raise ValueError("Missing safetensors weights")
    mapping = json.loads(index.read_text())["weight_map"]
    names = sorted(set(mapping.values()))
    if not names or any(Path(name).name != name for name in names):
        raise ValueError("Invalid weight shard filenames")
    files = [index, *(checkpoint / name for name in names)]
    if any(not path.is_file() for path in files):
        raise ValueError("Missing safetensors shard")
    return files


def inspect_ordinal_checkpoint(checkpoint):
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("architectures") != ["BertForOrdinalRegression"]:
        raise ValueError("Checkpoint is not BertForOrdinalRegression")
    if config.get("model_type") != "bert":
        raise ValueError("Checkpoint is not a BERT model")
    if len(config.get("id2label", {})) != 10:
        raise ValueError("Expected ten sentiment levels")
    _weight_files(checkpoint)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not (checkpoint / name).is_file():
            raise ValueError(f"Missing {name}")
    return config


def collect_ordinal_candidates(project_dir="."):
    """Recalculate individual-run metrics; inspect only saved ordinal models."""
    project_dir = Path(project_dir).expanduser().resolve()
    candidates, inventory = load_seed_results(project_dir, heads=("ordinal",))
    checkpoints, problems = [], []
    for row in candidates.to_dict("records"):
        checkpoint = (project_dir / "best_models" / "ordinal" / str(row["training_size"])
                      / f"{row['model']}-{row['seed']}")
        checkpoints.append(str(checkpoint))
        try:
            inspect_ordinal_checkpoint(checkpoint)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            problems.append(str(exc))
        else:
            problems.append("")
    candidates["checkpoint"] = checkpoints
    candidates["artifact_problem"] = problems
    return candidates, inventory


def _candidate_audit(candidates, exclude_neutral_only):
    candidates = candidates.loc[candidates["head"].eq("ordinal")].copy()
    if not pd.api.types.is_bool_dtype(candidates["neutral_only"]):
        raise ValueError("neutral_only must contain booleans; use collect_ordinal_candidates()")
    candidates["exclusion_reason"] = candidates["artifact_problem"].fillna("")
    if exclude_neutral_only:
        neutral = candidates["neutral_only"]
        candidates.loc[neutral, "exclusion_reason"] = (
            candidates.loc[neutral, "exclusion_reason"].map(
                lambda value: (value + "; " if value else "") + "predictions confined to classes 4,5,6"
            )
        )
    return candidates


def select_ordinal_winners(candidates, *, exclude_neutral_only=True):
    """Two OVERALL individual-run winners, evaluated on ALL sentences.

    MAE ties use higher Kendall tau, then size/model/seed for determinism.
    Kendall ties use lower MAE, then size/model/seed. Missing or incompatible
    checkpoints and 4–6-only predictions (by default) are ineligible.
    """
    candidates = _candidate_audit(candidates, exclude_neutral_only)
    eligible = candidates.loc[candidates["exclusion_reason"].eq("")]
    selections = []
    for criterion, columns, ascending in (
        ("best_mae", ["MAE", "Kendall tau", "training_size", "model", "seed"],
         [True, False, True, True, True]),
        ("best_kendall_tau", ["Kendall tau", "MAE", "training_size", "model", "seed"],
         [False, True, True, True, True]),
    ):
        primary = eligible.loc[np.isfinite(eligible[columns[0]].to_numpy(dtype=float))]
        if primary.empty:
            raise ValueError(f"No eligible saved ordinal model for {criterion}")
        winner = primary.sort_values(columns, ascending=ascending, na_position="last").iloc[0]
        selections.append({**winner.to_dict(), "criterion": criterion,
                           "selection_sentence_subset": "all",
                           "exclude_neutral_only": exclude_neutral_only})
    return pd.DataFrame(selections), candidates


def select_balanced_ordinal_models(candidates, *, exclude_neutral_only=True, models=MODELS):
    """One equal-weight MAE/Kendall compromise per requested ordinal backbone.

    Within each backbone, use all compatible, finite, eligible runs over all
    training-size labels and seeds. Cost_MAE = (MAE-min)/(max-min);
    cost_tau = (max_tau-tau)/(max_tau-min_tau). Minimize
    sqrt(0.5*cost_MAE**2 + 0.5*cost_tau**2), the distance from the ideal (0,0).
    A constant metric contributes zero cost. Ties prefer lower MAE, higher
    Kendall, smaller training-size label, and smaller seed, in that order.
    """
    if not models or len(set(models)) != len(models) or set(models) - set(MODELS):
        raise ValueError("models must be distinct supported BERT backbones")
    audit = _candidate_audit(candidates, exclude_neutral_only)
    audit = audit.loc[audit["model"].isin(models)].copy().reset_index(drop=True)
    finite = np.isfinite(audit["MAE"].to_numpy(dtype=float)) & np.isfinite(
        audit["Kendall tau"].to_numpy(dtype=float)
    )
    audit.loc[~finite, "exclusion_reason"] = audit.loc[~finite, "exclusion_reason"].map(
        lambda value: (value + "; " if value else "") + "MAE or Kendall tau is undefined"
    )
    fields = (
        "normalized_mae_cost", "normalized_kendall_cost", "balance_distance",
        "normalization_mae_min", "normalization_mae_max",
        "normalization_kendall_min", "normalization_kendall_max",
        "n_eligible_for_backbone",
    )
    for field in fields:
        audit[field] = np.nan
    audit["pareto_optimal"] = pd.Series(pd.NA, index=audit.index, dtype="boolean")
    winners = []
    for model in models:
        indices = audit.index[audit["model"].eq(model) & audit["exclusion_reason"].eq("")]
        if not len(indices):
            raise ValueError(f"No eligible saved ordinal model for backbone {model}")
        group = audit.loc[indices]
        mae = group["MAE"].to_numpy(dtype=float)
        tau = group["Kendall tau"].to_numpy(dtype=float)
        mae_min, mae_max = float(mae.min()), float(mae.max())
        tau_min, tau_max = float(tau.min()), float(tau.max())
        mae_cost = (mae - mae_min) / (mae_max - mae_min) if mae_max > mae_min else np.zeros(len(mae))
        tau_cost = (tau_max - tau) / (tau_max - tau_min) if tau_max > tau_min else np.zeros(len(tau))
        audit.loc[indices, "normalized_mae_cost"] = mae_cost
        audit.loc[indices, "normalized_kendall_cost"] = tau_cost
        audit.loc[indices, "balance_distance"] = np.sqrt(0.5 * mae_cost**2 + 0.5 * tau_cost**2)
        for field, value in (
            ("normalization_mae_min", mae_min), ("normalization_mae_max", mae_max),
            ("normalization_kendall_min", tau_min), ("normalization_kendall_max", tau_max),
            ("n_eligible_for_backbone", len(group)),
        ):
            audit.loc[indices, field] = value
        # Row i is dominated if another candidate j is at least as good on
        # both metrics and strictly better on one. Costs never select that row.
        dominates = ((mae[None, :] <= mae[:, None]) & (tau[None, :] >= tau[:, None])
                     & ((mae[None, :] < mae[:, None]) | (tau[None, :] > tau[:, None])))
        audit.loc[indices, "pareto_optimal"] = ~dominates.any(axis=1)
        winner = audit.loc[indices].sort_values(
            ["balance_distance", "MAE", "Kendall tau", "training_size", "seed"],
            ascending=[True, True, False, True, True],
        ).iloc[0]
        if not winner["pareto_optimal"]:
            raise AssertionError("Selected balanced model is dominated")
        winners.append({
            **winner.to_dict(), "criterion": "balanced_mae_kendall",
            "selection_sentence_subset": "all", "exclude_neutral_only": exclude_neutral_only,
            "mae_weight": 0.5, "kendall_weight": 0.5,
            "balance_formula": "sqrt(0.5*normalized_mae_cost^2 + 0.5*normalized_kendall_cost^2)",
            "selection_scope": "individual ordinal runs within this backbone across sizes and seeds",
            "tie_breaking": "distance ascending, MAE ascending, Kendall descending, size ascending, seed ascending",
        })
    return pd.DataFrame(winners), audit


def _model_card(winner, base_model, repo_id, license_id):
    metadata = {
        "language": "en", "library_name": "transformers", "base_model": base_model,
        "tags": ["bert", "ordinal-regression", "sentiment-analysis", "literature", "custom_code"],
    }
    if license_id:
        metadata["license"] = license_id
    header = "\n".join(f"{key}: {json.dumps(value)}" for key, value in metadata.items())
    rows = []
    for metric in METRICS:
        if metric == "Mean predicted score":
            continue
        full, non = winner[metric], winner[f"{metric} (non-neutral)"]
        render = lambda value: f"{value:.6f}" if np.isfinite(value) else "undefined"
        rows.append(f"| {metric} | {render(full)} | {render(non)} |")
    if winner["criterion"] == "balanced_mae_kendall":
        selection_description = f'''Selected as the **equal-weight MAE/Kendall compromise for BERT-{winner['model']}**
across its eligible training-size labels and individual seeds.

Within this backbone's {int(winner['n_eligible_for_backbone'])} eligible runs,
normalize MAE as `(MAE - min_MAE) / (max_MAE - min_MAE)` and Kendall cost as
`(max_tau - tau) / (max_tau - min_tau)`. Choose the smallest
`sqrt(0.5 * MAE_cost**2 + 0.5 * Kendall_cost**2)`.
A constant metric contributes zero. No eligible checkpoint improves one
metric without worsening the other for this selected model.

- Normalized MAE cost: {winner['normalized_mae_cost']:.6f}
- Normalized Kendall cost: {winner['normalized_kendall_cost']:.6f}
- Distance from the normalized ideal (lower is better): {winner['balance_distance']:.6f}
'''
    else:
        objective = "minimum MAE" if winner["criterion"] == "best_mae" else "maximum Kendall tau-b"
        selection_description = f"Selected by **{objective}** across saved ordinal backbones, training-size labels, and individual seeds.\n"
    return f'''---
{header}
---

# Literary ordinal BERT-{winner['model']} — {winner['criterion']}

A BERT-{winner['model']} model with a cumulative ordinal regression head,
trained using LLM-generated literary sentiment annotations on the 1–10 scale.
Scores 1–3 are negative, 4–6 near-neutral, and 7–10 positive.

## Selection and evaluation

{selection_description}
Runs whose rounded predictions were confined to classes 4, 5, and 6 were
{'excluded' if winner['exclude_neutral_only'] else 'included'}.

- Backbone: `{base_model}`
- Experiment training-size label: {winner['training_size']:,}
- Training seed: {winner['seed']}
- Evaluation: Hemingway's *The Old Man and the Sea*, averaged human annotations.
- All sentences: {winner['n_sentences']:,}; non-neutral: {winner['n_sentences_non_neutral']:,}.
- Non-neutral means original human score <4 or >6, before rounding.

| Metric | All sentences | Non-neutral sentences |
|---|---:|---:|
{chr(10).join(rows)}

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

model_id = {repo_id!r}  # Or the path to this local folder.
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
'''


def stage_ordinal_winner(winner, output_dir, *, project_dir=".",
                         hf_namespace="susurofu", license_id=None):
    """Copy upload assets without changing source checkpoints or uploading.

    Existing folders are reused only if their selection and file hashes match.
    """
    winner = dict(winner)
    if winner["head"] != "ordinal" or winner["model"] not in MODELS:
        raise ValueError("Only ordinal checkpoints can be staged")
    project_dir = Path(project_dir).expanduser().resolve()
    checkpoint = Path(winner["checkpoint"]).resolve()
    expected = (project_dir / "best_models" / "ordinal" / str(winner["training_size"])
                / f"{winner['model']}-{winner['seed']}").resolve()
    if checkpoint != expected:
        raise ValueError("Checkpoint path does not match the selected ordinal run")
    config = inspect_ordinal_checkpoint(checkpoint)
    name = f"{winner['criterion']}-{winner['model']}-{winner['training_size']}-{winner['seed']}"
    destination = Path(output_dir).expanduser().resolve() / name
    if destination.exists():
        manifest = json.loads((destination / "export_manifest.json").read_text())
        for key in ("criterion", "model", "training_size", "seed"):
            if manifest["selection"][key] != _json_value(winner[key]):
                raise ValueError(f"Existing export has a different selection: {destination}")
        for key in (*METRICS, *(f"{metric} (non-neutral)" for metric in METRICS)):
            if manifest["selection"][key] != _json_value(winner[key]):
                raise ValueError(f"Selection metrics changed: {destination}; choose a new output directory")
        for key in ("balance_distance", "normalized_mae_cost", "normalized_kendall_cost",
                    "normalization_mae_min", "normalization_mae_max",
                    "normalization_kendall_min", "normalization_kendall_max",
                    "n_eligible_for_backbone", "mae_weight", "kendall_weight", "balance_formula"):
            if key in winner and manifest["selection"].get(key) != _json_value(winner[key]):
                raise ValueError(f"Selection normalization changed: {destination}; choose a new output directory")
        if manifest["selection"]["source_prediction_sha256"] != sha256_file(winner["prediction_file"]):
            raise ValueError("Source predictions changed; choose a new output directory")
        for source in _weight_files(checkpoint):
            if manifest["source_weight_sha256"].get(source.name) != sha256_file(source):
                raise ValueError("Source weights changed; choose a new output directory")
        for filename, digest in manifest["files_sha256"].items():
            if sha256_file(destination / filename) != digest:
                raise ValueError(f"Existing export changed: {destination / filename}")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ordinal-stage-", dir=destination.parent) as temp:
        staging = Path(temp)
        weight_hashes = {}
        for source in _weight_files(checkpoint):
            shutil.copy2(source, staging / source.name)
            source_hash = sha256_file(source)
            if sha256_file(staging / source.name) != source_hash:
                raise ValueError(f"Copied weights do not match source: {source}")
            weight_hashes[source.name] = source_hash
        for filename in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                         "vocab.txt", "added_tokens.json"):
            if (checkpoint / filename).is_file():
                shutil.copy2(checkpoint / filename, staging / filename)
        tokenizer_config = json.loads((staging / "tokenizer_config.json").read_text())
        tokenizer_config["model_max_length"] = 256
        _write_json(staging / "tokenizer_config.json", tokenizer_config)
        config["auto_map"] = {"AutoModel": "modeling_ordinal_bert.BertForOrdinalRegression"}
        config["ordinal_max_length"] = 256
        config["ordinal_score_range"] = [1, 10]
        _write_json(staging / "config.json", config)
        shutil.copy2(project_dir / "modeling_ordinal_bert.py", staging / "modeling_ordinal_bert.py")

        details_path = checkpoint / "training_details.json"
        details = json.loads(details_path.read_text()) if details_path.is_file() else {}
        arguments = details.get("training_arguments", {})
        safe_keys = (
            "seed", "learning_rate", "num_train_epochs", "per_device_train_batch_size",
            "per_device_eval_batch_size", "gradient_accumulation_steps", "weight_decay",
            "warmup_ratio", "warmup_steps", "max_grad_norm", "lr_scheduler_type",
            "optim", "bf16", "fp16", "metric_for_best_model", "greater_is_better",
            "eval_strategy", "save_strategy", "load_best_model_at_end",
        )
        _write_json(staging / "training_configuration.json", {
            "base_model": details.get("base_model"), "model_class": "BertForOrdinalRegression",
            "reported_training_size": winner["training_size"],
            "max_length": 256,
            "training_arguments": {key: arguments[key] for key in safe_keys if key in arguments},
        })
        selection = {
            key: value for key, value in winner.items()
            if key not in {"checkpoint", "prediction_file", "artifact_problem", "exclusion_reason"}
        }
        selection["source_checkpoint"] = str(checkpoint.relative_to(project_dir))
        selection["source_prediction_file"] = str(Path(winner["prediction_file"]).relative_to(project_dir))
        selection["source_prediction_sha256"] = sha256_file(winner["prediction_file"])
        selection.setdefault("selection_scope", "individual ordinal runs across all backbones, sizes, seeds")
        selection.setdefault("tie_breaking", "other metric, training size, model name, seed")
        _write_json(staging / "selection.json", selection)
        suffix = (f"{winner['model']}-balanced" if winner["criterion"] == "balanced_mae_kendall"
                  else winner['criterion'].replace('_', '-'))
        repo_id = f"{hf_namespace}/literary-bert-ordinal-{suffix}"
        card = _model_card(winner, details.get("base_model", "BERT"), repo_id, license_id)
        (staging / "README.md").write_text(card, encoding="utf-8")
        (staging / "requirements.txt").write_text(
            f"torch\ntransformers=={importlib.metadata.version('transformers')}\n"
            "huggingface-hub>=1.5.0,<2.0\nnumpy\nscipy\nsafetensors\n",
            encoding="utf-8",
        )
        versions = {name: importlib.metadata.version(name) for name in
                    ("torch", "transformers", "numpy", "scipy", "safetensors", "huggingface_hub")}
        hashes = {path.name: sha256_file(path) for path in staging.iterdir() if path.is_file()}
        _write_json(staging / "export_manifest.json", {
            "selection": selection, "suggested_repo_id": repo_id, "uploaded": False,
            "versions": versions, "source_weight_sha256": weight_hashes, "files_sha256": hashes,
        })
        staging.rename(destination)
    return destination


def verify_ordinal_export(destination, checkpoint, *, project_dir=".", dependency_dir=None):
    """Load the standalone AutoModel offline; compare with the original head.

    A fresh process starts outside the project so the staged model must load
    without importing the training repository. Only then import the original
    class to check logits, labels, and strict checkpoint loading.
    """
    destination = Path(destination).resolve()
    checkpoint = Path(checkpoint).resolve()
    project_dir = Path(project_dir).resolve()
    script = r'''
import json,sys
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from transformers import AutoModel,AutoTokenizer
torch.set_num_threads(4)
bundle,source,project=map(Path,sys.argv[1:])
tokenizer=AutoTokenizer.from_pretrained(bundle,local_files_only=True)
model,info=AutoModel.from_pretrained(bundle,trust_remote_code=True,local_files_only=True,
                                   output_loading_info=True)
assert not info.get('missing_keys'),info
assert not info.get('unexpected_keys'),info
assert not info.get('mismatched_keys'),info
model.eval()
inputs=tokenizer(['A wonderful day!','A terrible loss.'],padding=True,truncation=True,
                 max_length=256,return_tensors='pt')
with torch.inference_mode():
 actual=model(**inputs).logits
assert actual.shape==(2,9),actual.shape
sys.path.insert(0,str(project))
from model_trainer import BertForOrdinalRegression
original,old_info=BertForOrdinalRegression.from_pretrained(source,local_files_only=True,
                                                          output_loading_info=True)
assert not old_info.get('missing_keys'),old_info
assert not old_info.get('unexpected_keys'),old_info
assert not old_info.get('mismatched_keys'),old_info
original.eval()
with torch.inference_mode():
 expected=original(**inputs).logits
torch.testing.assert_close(actual,expected,rtol=0,atol=1e-6)
decode=lambda logits:np.clip(np.rint(1+expit(logits.numpy()).sum(axis=1)),1,10).astype(int)
assert np.array_equal(decode(actual),decode(expected))
print('ORDINAL_EXPORT_CHECK='+json.dumps({'offline_auto_model_load':True,
 'missing_keys':sorted(info.get('missing_keys') or []),
 'unexpected_keys':sorted(info.get('unexpected_keys') or []),
 'max_logit_difference':float((actual-expected).abs().max()),
 'sample_labels':decode(actual).tolist(),'matches_original_head':True}))
'''
    with tempfile.TemporaryDirectory(prefix="ordinal-verify-") as tmp:
        env = os.environ.copy()
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "HF_MODULES_CACHE": str(Path(tmp) / "modules"),
                    "PYTHONPATH": str(Path(dependency_dir).resolve()) if dependency_dir else ""})
        result = subprocess.run(
            [sys.executable, "-c", script, str(destination), str(checkpoint), str(project_dir)],
            cwd=tmp, env=env, text=True, capture_output=True, timeout=300,
        )
    if result.returncode:
        raise RuntimeError(f"Export validation failed:\n{result.stdout[-2000:]}\n{result.stderr[-6000:]}")
    lines = [line for line in result.stdout.splitlines() if line.startswith("ORDINAL_EXPORT_CHECK=")]
    if len(lines) != 1:
        raise RuntimeError("No unambiguous validation result returned")
    report = json.loads(lines[0].split("=", 1)[1])
    _write_json(destination / "verification.json", report)
    return report
