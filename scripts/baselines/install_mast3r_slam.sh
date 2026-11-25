#!/usr/bin/env bash
# Install the MASt3R-SLAM baseline (https://github.com/rmurai0610/MASt3R-SLAM) with scripts/baselines/mast3r_slam.patch.
#
#   bash scripts/baselines/install_mast3r_slam.sh [REPO_DIR] [VENV_DIR]   # default third_party/MASt3R-SLAM, .venv-mast3r
#
# REPO_DIR: upstream at the pinned commit with the patch applied and the checkpoints in REPO_DIR/checkpoints;
# VENV_DIR: Python 3.11 venv (uv) with torch 2.5.1+cu124 (upstream README), the other packages pinned to
# mast3r_slam_constraints.txt (the environment of the 2026-10 benchmark runs) and lietorch at the commit those runs built.
# run_mast3r_slam.py finds them at the defaults, or through MAST3R_SLAM_DIR / MAST3R_SLAM_PY.  The CUDA extensions
# (curope, lietorch, mast3r_slam_backends) need a CUDA 12.x nvcc: CUDA_HOME if it has one, otherwise a CUDA 12.4
# compiler from the nvidia conda channel (micromamba), deleted after the build.  TORCH_CUDA_ARCH_LIST selects the GPU
# architecture (default: the first visible GPU's).  Needs network and a GPU for the final check.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(realpath -m "${1:-$HERE/../../third_party/MASt3R-SLAM}")
VENV=$(realpath -m "${2:-$HERE/../../.venv-mast3r}")
UV=${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}
MAST3R_SLAM_COMMIT=e6f4e3d   # rmurai0610/MASt3R-SLAM main, 2025-03 ("Update bibtex"); the commit the patch targets
LIETORCH="lietorch @ git+https://github.com/princeton-vl/lietorch.git@e7df86554156b36846008d8ddbcc4d8521a16554"
CKPT=https://download.europe.naverlabs.com/ComputerVision/MASt3R
mkdir -p "$(dirname "$REPO")"
TMP=$(mktemp -d "$(dirname "$REPO")/.mast3r_build.XXXX")
trap 'rm -rf "$TMP"' EXIT
export UV_CACHE_DIR="$TMP/uv_cache"

[ -d "$REPO/.git" ] || git clone -q https://github.com/rmurai0610/MASt3R-SLAM.git "$REPO"
git -C "$REPO" checkout -q "$MAST3R_SLAM_COMMIT"
git -C "$REPO" submodule update --init thirdparty/eigen        # (in3d / pyimgui: the viewer, not needed headless)
if ! git -C "$REPO" diff --quiet HEAD -- main.py || [ -e "$REPO/mast3r_slam/cross_eval.py" ]; then
    git -C "$REPO" checkout -q -- main.py && rm -f "$REPO/mast3r_slam/cross_eval.py" "$REPO/config/cross_eval.yaml"
fi
git -C "$REPO" apply "$HERE/mast3r_slam.patch"

if ! { [ -n "${CUDA_HOME:-}" ] && "$CUDA_HOME/bin/nvcc" --version 2>/dev/null | grep -q "release 12\."; }; then
    mkdir -p "$TMP/mm"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$TMP/mm" bin/micromamba
    MAMBA_ROOT_PREFIX="$TMP/mamba" "$TMP/mm/bin/micromamba" create -q -y -p "$TMP/cuda" -c nvidia/label/cuda-12.4.1 \
        cuda-nvcc cuda-cudart-dev cuda-cccl libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev cuda-nvrtc-dev \
        cuda-nvtx cuda-profiler-api
    export CUDA_HOME="$TMP/cuda"
fi
export PATH="$CUDA_HOME/bin:$PATH" MAX_JOBS=${MAX_JOBS:-16}
[ -x "$VENV/bin/python" ] || "$UV" venv -q -p 3.11 "$VENV"
PY="$VENV/bin/python"
"$UV" pip install -q -p "$PY" torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
    TORCH_CUDA_ARCH_LIST=$("$PY" -c "import torch; print('%d.%d' % torch.cuda.get_device_capability(0))")
    export TORCH_CUDA_ARCH_LIST
fi
C="$HERE/mast3r_slam_constraints.txt"
echo "$LIETORCH" > "$TMP/overrides.txt"
cd "$REPO"
"$UV" pip install -q -p "$PY" -c "$C" setuptools wheel ninja cython numpy
"$UV" pip install -q -p "$PY" -c "$C" --no-build-isolation -e thirdparty/mast3r          # mast3r, dust3r, curope, asmk
"$UV" pip install -q -p "$PY" -c "$C" --override "$TMP/overrides.txt" --no-build-isolation "$LIETORCH"
"$UV" pip install -q -p "$PY" -c "$C" --override "$TMP/overrides.txt" --no-build-isolation -e .   # mast3r_slam_backends
"$UV" pip install -q -p "$PY" -c "$C" scipy pyyaml

mkdir -p checkpoints
for f in MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth \
         MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth \
         MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_codebook.pkl; do
    [ -s "checkpoints/$f" ] || curl -L --fail -s -o "checkpoints/$f" "$CKPT/$f"
done
env -u CUDA_HOME "$PY" -c "import torch, lietorch, mast3r_slam_backends, curope, asmk, mast3r_slam.cross_eval; \
print('MASt3R-SLAM install OK', torch.__version__, torch.cuda.get_device_name(0))"
du -sh "$REPO" "$VENV"
