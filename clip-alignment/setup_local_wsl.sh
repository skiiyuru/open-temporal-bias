#!/bin/bash
# =====================================================================================
# setup_local_wsl.sh: environment, judge models and dataset for running stage C on this laptop, in WSL2
# (the local counterpart of setup_judges.sh, which is for the cluster).
#
# Run inside WSL2 (Ubuntu), from this folder:
#     cd /mnt/c/path/to/clip-alignment
#     bash setup_local_wsl.sh HuggingFaceTB/SmolVLM2-2.2B-Instruct
#     bash setup_local_wsl.sh Qwen/Qwen3.5-4B openbmb/MiniCPM-V-4.6        # later, for the other small judges
#
# What it does (each step is skipped if already done, so it is safe to run again):
#   0. checks that WSL2 sees the GPU
#   1. creates ~/venvs/vlm_judges inside WSL (Python 3.11 via uv, as on the cluster) with the cluster's versions:
#      torch 2.8.0 (CUDA 12.6), transformers 5.25.1. For Qwen3.5-4B and MiniCPM-V-4.6 it also installs the fast
#      linear-attention kernels (flash-linear-attention + causal-conv1d), as on the cluster; FAST_KERNELS=0 skips them.
#   2. makes sure the ETVA code is in third_party/ (the judge prompt and settings come from it)
#   3. downloads each judge into ~/models/<name> (inside WSL: much faster to load than from C:), pinned to the
#      revision the cluster used, so the laptop and the cluster run the same weights
#   3b. brings data/<dataset>/ up to the newest dataset version: lists the new clips and changed tables and asks
#      before downloading (UPDATE_DATA=1 updates without asking, UPDATE_DATA=0 only reports). Videos already
#      here are kept as they are.
#   4. checks that torch sees the GPU and that each judge's processor loads
# Venv and models live in the WSL home (~); data, logs and third_party stay in this Windows folder, so the
# results land next to the cluster ones and the viewer notebooks see them.
# =====================================================================================
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
PROJECT_DIR="$(pwd)"
VENV_DIR="${VENV_DIR:-$HOME/venvs/vlm_judges}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
DATASET_ID="${DATASET_ID:-skiiyuruHfOrg/open-temporal-bias-samples}"   # moved from skiiyuru/ (the old name redirects)
step() { echo; echo "=== $(date +%H:%M:%S)  $*"; }

if [ "$#" -gt 0 ]; then JUDGES=("$@"); else JUDGES=("HuggingFaceTB/SmolVLM2-2.2B-Instruct"); fi
echo "Judges: ${JUDGES[*]}"

# ---- 0. GPU ---------------------------------------------------------------------------
step "0. GPU"
if ! command -v nvidia-smi >/dev/null; then
    echo "ERROR: nvidia-smi not found. Run this inside WSL2 with the NVIDIA Windows driver installed"
    echo "(the driver provides /usr/lib/wsl/lib/nvidia-smi; do not install a Linux NVIDIA driver inside WSL)."
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
free -g | head -2

# ---- 1. environment ---------------------------------------------------------------------
step "1. environment $VENV_DIR"
if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
    echo "Installing uv (Python installer and package manager, into ~/.local/bin)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
[ -x "$VENV_DIR/bin/python" ] || uv venv --python 3.11 --seed "$VENV_DIR"
source "$VENV_DIR/bin/activate"
PIP="uv pip install --python $VENV_DIR/bin/python"
step "1. installing packages (a few minutes the first time)"
$PIP "torch==2.8.0" "torchvision==0.23.0" --index-url https://download.pytorch.org/whl/cu126
# same transformers as the cluster runs (run_info.jsonl: 5.25.1); av decodes the clips; num2words for SmolVLM
$PIP "transformers==5.25.1" accelerate safetensors pillow av num2words pandas numpy huggingface_hub
NEEDS_KERNELS=0
printf '%s\n' "${JUDGES[@]}" | grep -qiE 'qwen3\.5|minicpm-v-4\.6' && NEEDS_KERNELS=1
if [ "$NEEDS_KERNELS" = "1" ] && [ "${FAST_KERNELS:-1}" = "1" ]; then
    if ! python -c "import fla, causal_conv1d" 2>/dev/null; then
        export TORCH_CUDA_ARCH_LIST="8.9"     # RTX 4090 Laptop (Ada); the cluster built for 9.0 (H100)
        $PIP ninja packaging wheel setuptools
        # causal-conv1d: the prebuilt wheel from its GitHub release that matches this torch / C++ ABI / Python
        # (v1.7.0 has one for torch 2.8, CUDA 12, Python 3.11); compiling it instead needs the CUDA toolkit (nvcc).
        CC1D_WHEEL="$(python - <<'PYW'
import sys, torch
t = ".".join(torch.__version__.split("+")[0].split(".")[:2])
abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
py = f"cp{sys.version_info.major}{sys.version_info.minor}"
print(f"https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
      f"causal_conv1d-1.7.0+cu12torch{t}cxx11abi{abi}-{py}-{py}-linux_x86_64.whl")
PYW
)"
        echo "causal-conv1d prebuilt wheel: $CC1D_WHEEL"
        if ! { $PIP flash-linear-attention && \
               { $PIP "$CC1D_WHEEL" || MAX_JOBS=4 $PIP causal-conv1d --no-build-isolation; }; }; then
            echo "ERROR: the fast linear-attention kernels could not be installed (see above). Either install the"
            echo "CUDA 12.6 toolkit in WSL (sudo apt install cuda-toolkit-12-6, from NVIDIA's WSL-Ubuntu repository)"
            echo "and run again, or run again with FAST_KERNELS=0 (slower; answers can differ slightly)."
            exit 1
        fi
    fi
    python -c "import fla, causal_conv1d; print('Fast linear-attention kernels: installed (fla', fla.__version__, ')')"
    # flash-linear-attention runs through Triton, which compiles a small C launcher the first time it runs
    if ! command -v gcc >/dev/null; then
        echo "ERROR: no C compiler: Triton (used by the fast kernels) needs one when the judge runs. Install it with"
        echo "    sudo apt update && sudo apt install -y build-essential"
        echo "and run this script again."
        exit 1
    fi
fi
python -m pip freeze > "$PROJECT_DIR/requirements.judges.local.lock.txt"

# ---- 2. ETVA code -----------------------------------------------------------------------
step "2. ETVA code"
mkdir -p third_party
[ -d third_party/ETVA ] || git clone -q https://github.com/guankaisi/ETVA.git third_party/ETVA
echo "ETVA $(git -C third_party/ETVA rev-parse HEAD)"

# ---- 3. judges ----------------------------------------------------------------------------
step "3. judges"
mkdir -p "$MODELS_DIR"
for JUDGE in "${JUDGES[@]}"; do
    JUDGE="$JUDGE" MODEL_DIR="$MODELS_DIR/${JUDGE##*/}" python - <<'PY'
import json, os
from huggingface_hub import snapshot_download
# revisions the cluster runs used (run_info.jsonl, judge_revision), so the laptop runs the same weights
PINNED = {"HuggingFaceTB/SmolVLM2-2.2B-Instruct": "be92141c8d0ceb98596a923c308ac2bbb4a7c466",
          "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
          "openbmb/MiniCPM-V-4.6": "97328f3c2d70c4645b6a35594807eb6932068635"}
repo, target = os.environ["JUDGE"], os.environ["MODEL_DIR"]
source = os.path.join(target, "source.json")
if os.path.exists(source):
    print("Already downloaded:", repo, "->", target, "revision", json.load(open(source))["revision"])
else:
    rev = PINNED.get(repo)
    if rev is None:
        from huggingface_hub import HfApi
        rev = HfApi().model_info(repo).sha
        print(f"{repo} was not run on the cluster: using its newest revision {rev}")
    print("Downloading", repo, "revision", rev, flush=True)
    snapshot_download(repo, revision=rev, local_dir=target)
    json.dump({"repo_id": repo, "revision": rev}, open(source, "w"), indent=2)
    print("Ready:", repo, "->", target)
PY
done

# ---- 3b. dataset ----------------------------------------------------------------------------
step "3b. dataset"
DATA_DIR="$PROJECT_DIR/data/${DATASET_ID##*/}"
[ -t 0 ] && CAN_ASK=1 || CAN_ASK=0
DATASET_ID="$DATASET_ID" DATA_DIR="$DATA_DIR" UPDATE_DATA="${UPDATE_DATA:-ask}" CAN_ASK="$CAN_ASK" python - <<'PY'
import hashlib, json, os, sys
from huggingface_hub import snapshot_download, HfApi
repo, target, mode = os.environ["DATASET_ID"], os.environ["DATA_DIR"], os.environ["UPDATE_DATA"]
source = os.path.join(target, "source.json")
info = HfApi().dataset_info(repo, files_metadata=True)
latest = info.sha

def git_blob(path):   # the id Hugging Face gives to non-LFS files: sha1 of "blob <size>\0<content>"
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

new_videos = [f.rfilename for f in info.siblings
              if f.rfilename.endswith(".mp4") and not os.path.exists(os.path.join(target, f.rfilename))]
tables = [f for f in info.siblings if not f.rfilename.endswith(".mp4")]
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def differs(f):   # large files are stored in Git LFS and identified by sha256; small ones by their git blob id
    path = os.path.join(target, f.rfilename)
    if not os.path.exists(path):
        return True
    if f.lfs is not None:
        lfs_sha = f.lfs["sha256"] if isinstance(f.lfs, dict) else f.lfs.sha256
        return sha256(path) != lfs_sha
    return git_blob(path) != f.blob_id

changed = [f.rfilename for f in tables if differs(f)]
have = (json.load(open(source))["revision"] if os.path.exists(source) else None)
print(f"Newest dataset version: {latest[:10]} ({repo}); here: {have[:10] if have else 'not recorded'}")
print(f"  videos to download: {len(new_videos)}" + "".join(f"\n      {n}" for n in new_videos[:5])
      + ("\n      ..." if len(new_videos) > 5 else ""))
print(f"  tables new or changed: {len(changed)}" + "".join(f"\n      {n}" for n in changed))
if not new_videos and not changed:
    update = False
    print("Dataset up to date.")
elif mode == "1":
    update = True
elif mode == "ask" and os.environ.get("CAN_ASK") == "1":
    print("Download these now (videos already here are kept as they are)? [y/N] ", end="", flush=True)
    with open("/dev/tty") as tty:
        update = tty.readline().strip().lower() in ("y", "yes")
else:
    update = False
    print("Keeping the current files (UPDATE_DATA=1 to update).")
if update:
    snapshot_download(repo, repo_type="dataset", revision=latest, local_dir=target,
                      allow_patterns=new_videos + [f.rfilename for f in tables])
if update or (have is None and not new_videos and not changed):
    json.dump({"repo_id": repo, "revision": latest}, open(source, "w"), indent=2)
    print("Dataset ready:", target, "revision", latest)
import pandas as pd
t = pd.read_csv(os.path.join(target, "run2", "clips.csv"))
present = sum(os.path.exists(os.path.join(target, "run2", p)) for p in t["path"])
print(f"run2: {len(t)} clips ({present} video files present), {t['prompt'].nunique()} captions")
PY

# ---- 4. checks -----------------------------------------------------------------------------------
step "4. checks"
MODELS_DIR="$MODELS_DIR" python - "${JUDGES[@]}" <<'PY'
import os, sys, torch, transformers
from transformers import AutoProcessor
print("torch", torch.__version__, "| transformers", transformers.__version__)
if not torch.cuda.is_available():
    sys.exit("ERROR: torch does not see the GPU")
print("GPU:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
for repo in sys.argv[1:]:
    try:
        AutoProcessor.from_pretrained(os.path.join(os.environ["MODELS_DIR"], repo.split("/")[-1]))
        print("OK  ", repo, "processor loads")
    except Exception as e:
        print("FAIL", repo, type(e).__name__, e)
PY
echo
echo "Done. Next:  BLIND_DESCRIPTION=0 MAX_CLIPS=2 bash run_judge_local.sh   (see run_judge_local.sh)"
