#!/usr/bin/env bash
# Create the chainflow-vla conda env and install the repo (editable, no deps).
# Env lives under /data because / has <15GB free and the torch+cu12 stack needs ~20GB.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/data/navsim/ChainFlow-VLA}"
CONDA_EXE_PATH="${CONDA_EXE_PATH:-/data/conda/bin/conda}"
ENV_PREFIX="${ENV_PREFIX:-/data/conda/envs/chainflow-vla}"
WHEELHOUSE="${WHEELHOUSE:-/data/navsim/wheelhouse}"

export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/data/navsim/pip_cache}"
# files.pythonhosted.org is effectively unreachable from this host (~0 MB/s), so pypi.org must
# not be used as a fallback index — pip would resolve wheels to that host and stall.
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"
export PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple/}"
export PIP_DEFAULT_TIMEOUT=120
export PIP_FIND_LINKS="$WHEELHOUSE"

REQ_NO_PEFT="$(mktemp /tmp/chainflow_req_no_peft.XXXXXX.txt)"
trap 'rm -f "$REQ_NO_PEFT"' EXIT

cd "$REPO_ROOT"

if [ ! -x "$ENV_PREFIX/bin/python" ]; then
  echo "[1/6] creating conda env at $ENV_PREFIX (python 3.9)"
  "$CONDA_EXE_PATH" create -y -p "$ENV_PREFIX" python=3.9 pip=23.3.1
else
  echo "[1/6] conda env $ENV_PREFIX already exists, reusing"
fi

PY="$ENV_PREFIX/bin/python"

# pip's downloader sustains only ~1.4 MB/s here while curl reaches ~20 MB/s to the same
# mirror, and no reachable mirror serves PEP 658 metadata (so pip downloads every full wheel
# just to resolve). Pre-fetching the pinned set out-of-band avoids hours of stalling.
echo "[2/6] pre-fetching pinned wheels into $WHEELHOUSE"
"$PY" tools/fetch_wheelhouse.py requirements.txt "$WHEELHOUSE"

# Install the pinned set from the wheelhouse only. --find-links alone is not enough: pip
# treats local and remote candidates as equivalent and will still download from the index,
# so --no-index is required. --no-deps because the wheelhouse is not a full closure.
echo "[3/6] installing pinned wheels from the wheelhouse (offline)"
"$PY" -m pip install --no-index --no-deps "$WHEELHOUSE"/*.whl

# Second pass over the index picks up the transitive closure (filelock, jinja2, sympy, ...).
# These are small, so pip's slow downloader is tolerable here.
echo "[4/6] installing transitive dependencies from the index"
grep -v "^peft==" requirements.txt > "$REQ_NO_PEFT"
"$PY" -m pip install --find-links="$WHEELHOUSE" --retries 10 -r "$REQ_NO_PEFT"

# requirements.txt pins peft==0.17.0 while lmdeploy==0.7.0 declares peft<=0.11.1. The repo
# comment says the conflict is intentional and ignorable, but the pass above silently
# downgrades peft to 0.11.1, so the pin has to be forced back afterwards.
"$PY" -m pip install --no-index --no-deps "$WHEELHOUSE"/peft-*.whl

echo "[5/6] installing nuplan-devkit and navsim (editable, --no-deps)"
"$PY" -m pip install -e ./nuplan-devkit --no-deps
"$PY" -m pip install -e . --no-deps

# The agent config points image_backbone.model_weights at this local path, and timm would
# otherwise fall back to huggingface.co, which is unreachable here.
echo "[6/6] fetching the DINOv2 image backbone weights"
BACKBONE_DIR="weights/vit_small_patch14_reg4_dinov2.lvd142m"
mkdir -p "$BACKBONE_DIR"
for f in model.safetensors config.json; do
  if [ ! -s "$BACKBONE_DIR/$f" ]; then
    curl -sSL --fail --retry 5 -o "$BACKBONE_DIR/$f" \
      "https://hf-mirror.com/timm/vit_small_patch14_reg4_dinov2.lvd142m/resolve/main/$f"
  fi
done

echo "sanity check"
"$PY" -m pip check || true
"$PY" -c "import navsim, nuplan, torch; print('navsim:', navsim.__file__); print('torch:', torch.__version__, 'cuda_available:', torch.cuda.is_available())"
echo "DONE"
