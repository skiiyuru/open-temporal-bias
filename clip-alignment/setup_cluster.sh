#!/bin/bash
# =====================================================================================
# setup_cluster.sh: one-time setup for the question and knowledge stages (A, A2, A3, B).
#
# Run it ONCE on the login node, from the folder that will hold the project:
#     mkdir -p ~/bias_judge && cd ~/bias_judge      # or any folder with ~80 GB free
#     bash setup_cluster.sh
#
# What it does (every step is skipped if already done, so it is safe to run again,
# e.g. if the login node stops a long download):
#   1. creates a Python virtual environment with pinned versions of torch and transformers
#   2. clones the official ETVA and DSG code and records their exact versions (commits)
#   3. downloads the LLM (Qwen3-32B, about 66 GB) and the dataset (about 30 MB) into this folder,
#      because the GPU nodes may have no internet access
#   4. checks that everything imports
#
# Then submit the job from this same folder:   qsub run_questions.pbs
# =====================================================================================
set -euo pipefail

PROJECT_DIR="$(pwd)"
VENV_DIR="$HOME/venvs/dsg_etva"                 # same layout as the cluster's job template
MODEL_ID="Qwen/Qwen3-32B"
DATASET_ID="skiiyuru/open-temporal-bias-samples"
MODEL_DIR="$PROJECT_DIR/models/${MODEL_ID##*/}"
DATA_DIR="$PROJECT_DIR/data/${DATASET_ID##*/}"

echo "Project folder: $PROJECT_DIR"
echo "Free disk space here (the model needs about 66 GB):"
df -h "$PROJECT_DIR" | tail -n 1

# ---- 1. Python environment ---------------------------------------------------------
# Python 3.11 and CUDA 12.6 from the cluster's modules. torch 2.8.0 is installed from the
# CUDA 12.6 wheel index to match the cluster's CUDA/12.6.0 module. transformers stays below 5,
# the same versions as the Colab notebook, so results are comparable.
module purge
module load Python/3.11.3-GCCcore-12.3.0
module load CUDA/12.6.0

if [ ! -d "$VENV_DIR" ]; then
    python -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu126
python -m pip install "transformers>=4.57.1,<5" accelerate safetensors pandas numpy tqdm
# Exact versions of everything installed, for reproducibility.
python -m pip freeze > "$PROJECT_DIR/requirements.lock.txt"

# ---- 2. Official ETVA and DSG code -------------------------------------------------
mkdir -p "$PROJECT_DIR/third_party"
[ -d "$PROJECT_DIR/third_party/ETVA" ] || git clone -q https://github.com/guankaisi/ETVA.git "$PROJECT_DIR/third_party/ETVA"
[ -d "$PROJECT_DIR/third_party/DSG" ]  || git clone -q https://github.com/j-min/DSG.git      "$PROJECT_DIR/third_party/DSG"
{
    echo "ETVA $(git -C "$PROJECT_DIR/third_party/ETVA" rev-parse HEAD)"
    echo "DSG  $(git -C "$PROJECT_DIR/third_party/DSG" rev-parse HEAD)"
} > "$PROJECT_DIR/third_party/commits.txt"
cat "$PROJECT_DIR/third_party/commits.txt"

# ---- 3. Model and dataset ----------------------------------------------------------
# Downloads resume where they stopped if this script is run again.
MODEL_ID="$MODEL_ID" MODEL_DIR="$MODEL_DIR" DATASET_ID="$DATASET_ID" DATA_DIR="$DATA_DIR" python - <<'PY'
import json, os
from huggingface_hub import snapshot_download, HfApi

model_id, model_dir = os.environ["MODEL_ID"], os.environ["MODEL_DIR"]
dataset_id, data_dir = os.environ["DATASET_ID"], os.environ["DATA_DIR"]
api = HfApi()

# Record the exact model and dataset versions (commit hashes) so a run can be reproduced.
model_sha = api.model_info(model_id).sha
snapshot_download(model_id, revision=model_sha, local_dir=model_dir)
json.dump({"repo_id": model_id, "revision": model_sha}, open(os.path.join(model_dir, "source.json"), "w"), indent=2)
print("Model ready:", model_dir, "revision", model_sha)

data_sha = api.dataset_info(dataset_id).sha
snapshot_download(dataset_id, repo_type="dataset", revision=data_sha, local_dir=data_dir)
json.dump({"repo_id": dataset_id, "revision": data_sha}, open(os.path.join(data_dir, "source.json"), "w"), indent=2)
print("Dataset ready:", data_dir, "revision", data_sha)
PY

# ---- 4. Check that everything imports (no GPU needed for this) ---------------------
PROJECT_DIR="$PROJECT_DIR" DATA_DIR="$DATA_DIR" python - <<'PY'
import os, sys
import torch, transformers, pandas as pd
print("torch", torch.__version__, "(built for CUDA", torch.version.cuda, ") | transformers", transformers.__version__)
sys.path.insert(0, os.path.join(os.environ["PROJECT_DIR"], "third_party", "DSG", "dsg"))
import query_utils, parse_utils          # DSG's question generation and parsers
print("DSG imports OK")
data = os.environ["DATA_DIR"]
clips = pd.read_csv(os.path.join(data, "run2", "clips.csv"))
prompts = pd.read_csv(os.path.join(data, "run2", "prompts.csv"))
present = sum(os.path.exists(os.path.join(data, "run2", p)) for p in clips["path"])
print(f"run2: {len(clips)} clips ({present} video files present), {clips['prompt'].nunique()} unique prompts with a clip, "
      f"{len(prompts)} prompts in prompts.csv")
PY

du -sh "$MODEL_DIR" "$DATA_DIR"
echo "Setup done. Submit the test job from $PROJECT_DIR with:   qsub run_questions.pbs"
