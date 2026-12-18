# %% [markdown]
# # Select and stage one balanced ordinal model per BERT backbone
#
# Compare individual saved **ordinal** checkpoints across all six BERT
# backbones, five training-size labels, and 20 seeds. Select one model each
# for large, base, medium, small, mini, and tiny, balancing MAE and Kendall tau-b
# equally on all 1,923 Hemingway sentences. As requested, exclude runs confined
# to predicted classes 4–6. Normalize separately within each backbone.
#
# This notebook prepares local, self-contained model folders for a later upload.
# It performs no authentication or upload. The original checkpoints are kept.
# Selected-checkpoint scores are selection-set results, rather than new
# held-out estimates or 20-seed averages.

# %%
import importlib
import json
from pathlib import Path
import sys

PROJECT_DIR = Path.cwd()
EXPORT_DEPENDENCY_DIR = PROJECT_DIR / ".ordinal_export_deps"
if EXPORT_DEPENDENCY_DIR.is_dir():
    # A project-local Hub 1.x override for the installed Transformers version.
    sys.path.insert(0, str(EXPORT_DEPENDENCY_DIR))

import pandas as pd
from IPython.display import display

import hemingway_model_comparison
import ordinal_model_export

importlib.reload(hemingway_model_comparison)
importlib.reload(ordinal_model_export)

from ordinal_model_export import (
    collect_ordinal_candidates, select_balanced_ordinal_models,
    stage_ordinal_winner, verify_ordinal_export,
)

EXPORT_DIR = PROJECT_DIR / "hf_ready_ordinal_balanced"
EXCLUDE_NEUTRAL_ONLY = True
HF_NAMESPACE = "susurofu"  # Used only to suggest future repository IDs.
MODEL_LICENSE = None  # Set an appropriate Hub license identifier before publishing.

pd.set_option("display.max_columns", None)
print("Model-loading versions:", {
    name: importlib.metadata.version(name) for name in ("transformers", "huggingface_hub")
})

# %% [markdown]
# ## 1. Recalculate metrics and inspect saved ordinal checkpoints
#
# Reuse the evaluation's original human scores, sentence alignment checks,
# rounded class conversion, and 4–6-only seed filter. Validate the saved
# architecture, safetensors weights, and tokenizer for every candidate.
# Classification and ordinary regression heads never enter this selection.

# %%
candidates, inventory = collect_ordinal_candidates(PROJECT_DIR)
winners, candidate_audit = select_balanced_ordinal_models(
    candidates, exclude_neutral_only=EXCLUDE_NEUTRAL_ONLY,
)
print(f"Evaluated {len(candidates)} individual ordinal runs.")
print(f"Neutral-only runs: {int(candidates['neutral_only'].sum())}")
print(f"Eligible saved checkpoints: {int(candidate_audit['exclusion_reason'].eq('').sum())}")
display(inventory.groupby("training_size")[["n_expected", "n_available", "n_missing"]].sum())
artifact_problems = candidate_audit.loc[candidate_audit["artifact_problem"].ne("")]
if not artifact_problems.empty:
    display(artifact_problems[["model", "training_size", "seed", "artifact_problem"]])

# %% [markdown]
# ## 2. Inspect one balanced winner per backbone
#
# Compare individual runs within each backbone across all sizes and seeds.
# MAE cost = (MAE − minimum MAE) / (maximum MAE − minimum MAE).
# Kendall cost = (maximum τ − τ) / (maximum τ − minimum τ).
# Minimize sqrt(0.5 × MAE_cost² + 0.5 × Kendall_cost²), distance to the ideal.
# If a metric is constant, its cost is zero. Equal-distance ties prefer lower
# MAE, higher Kendall, smaller training-size label, and smaller seed.
# A selected model is Pareto-optimal: no eligible run improves one metric
# without worsening the other. The balance is a selection rule, not a claim
# that the selected checkpoint independently optimizes both metrics.
# Non-neutral scores are included for context but do not drive selection.

# %%
display(winners[[
    "criterion", "model", "training_size", "seed", "MAE", "Kendall tau",
    "balance_distance", "normalized_mae_cost", "normalized_kendall_cost",
    "n_eligible_for_backbone", "pareto_optimal",
    "Pearson r", "Spearman rho", "Precision (±1)", "Accuracy (±1)",
    "MAE (non-neutral)", "Kendall tau (non-neutral)",
    "predicted_classes", "checkpoint",
]])
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
winners.to_csv(EXPORT_DIR / "selected_models.csv", index=False)
candidate_audit.to_csv(EXPORT_DIR / "ordinal_candidate_audit.csv", index=False)
inventory.to_csv(EXPORT_DIR / "ordinal_seed_inventory.csv", index=False)

# %% [markdown]
# ## 3. Stage the model folders
#
# Each folder contains unchanged safetensors weights, tokenizer, custom ordinal
# model code and AutoModel mapping, a model card, metrics/provenance, training
# settings, requirements, and file hashes. Checkpoint training_args.bin and
# training-only dependencies are not needed by the standalone model.
#
# Existing matching exports are verified and reused. An edited or incompatible
# export is preserved and reported; set EXPORT_DIR to a new folder if needed.

# %%
staged = []
for winner in winners.to_dict("records"):
    print(f"Staging balanced BERT-{winner['model']}: seed {winner['seed']} ...", flush=True)
    folder = stage_ordinal_winner(
        winner, EXPORT_DIR, project_dir=PROJECT_DIR,
        hf_namespace=HF_NAMESPACE, license_id=MODEL_LICENSE,
    )
    manifest = json.loads((folder / "export_manifest.json").read_text())
    staged.append({
        "criterion": winner["criterion"], "model": winner["model"],
        "training_size": winner["training_size"], "seed": winner["seed"],
        "MAE": winner["MAE"], "Kendall tau": winner["Kendall tau"],
        "balance_distance": winner["balance_distance"],
        "checkpoint": winner["checkpoint"], "folder": str(folder),
        "suggested_repo_id": manifest["suggested_repo_id"],
    })
staged_models = pd.DataFrame(staged)
display(staged_models)
staged_models.to_csv(EXPORT_DIR / "upload_plan.csv", index=False)

# %% [markdown]
# ## 4. Verify standalone loading and exact ordinal-head compatibility
#
# In a fresh offline process outside this repository, load the exported model
# through AutoModel and its bundled custom code. Then load the original
# checkpoint and compare logits and decoded labels on two smoke-test sentences.
# All checkpoint keys must load without missing, unexpected, or mismatched
# parameters. The weight copies have already been checked with SHA-256.
# Large-model verification loads the original and exported model on CPU.

# %%
verification = []
for record in staged:
    print(f"Verifying BERT-{record['model']} ...", flush=True)
    report = verify_ordinal_export(
        record["folder"], record["checkpoint"], project_dir=PROJECT_DIR,
        dependency_dir=EXPORT_DEPENDENCY_DIR if EXPORT_DEPENDENCY_DIR.is_dir() else None,
    )
    verification.append({"model": record["model"], **report})
display(pd.DataFrame(verification))
print(f"Prepared and verified local model folders in {EXPORT_DIR}")

# %% [markdown]
# ## 5. Future Hugging Face upload
#
# The export folders follow Hugging Face's
# [custom-model loading](https://huggingface.co/docs/transformers/en/custom_models)
# and [model-card](https://huggingface.co/docs/huggingface_hub/en/guides/model-cards)
# conventions. Review each README, set license metadata, and choose repository
# names before uploading. Upload each model folder separately; the parent
# folder's local candidate audit is not part of either model repository.
#
# All upload commands below are commented out. Running this notebook stops
# after local preparation and verification.

# %%
# from huggingface_hub import HfApi
# api = HfApi()  # Authenticate separately when ready.
# for record in staged:
#     repo_id = record["suggested_repo_id"]
#     api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=False)
#     api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=record["folder"])
