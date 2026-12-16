#!/usr/bin/env bash
# GPU sessions for HunyuanOCR on sglang: set up the pod, then run a driver.
# Usage: bash run.sh SCRIPTS_SHA            (session 3, driver3.py)
#        DRIVER=driver2.py bash run.sh SCRIPTS_SHA   (session 2)
#        DRIVER=driver.py bash run.sh SCRIPTS_SHA    (session 1)
# Rerun some steps: FORCE=1 DRIVER_STEPS="sgl_orig score" bash run.sh SCRIPTS_SHA
# Safe to start twice: a second copy exits on the lock, and finished setup steps
# and finished driver steps are skipped on a restart.
set -uo pipefail

main() {
  export WORK="${WORK:-/root/hyocr}"
  # The commit under test. SCRIPTS_SHA is its child and only adds this folder.
  export CODE_SHA="${CODE_SHA:-ce5263b40132d98357d545f812590b74bae185b3}"
  export SCRIPTS_SHA="${1:-${SCRIPTS_SHA:-}}"
  local fork_url="${FORK_URL:-https://github.com/weichaohuang1220/sglang.git}"
  if [ -z "$SCRIPTS_SHA" ]; then
    echo "usage: bash run.sh SCRIPTS_SHA"
    exit 2
  fi

  mkdir -p "$WORK"/{logs,results,hf}
  exec 9> "$WORK/.lock"
  if ! flock -n 9; then
    echo "another copy is already running (lock $WORK/.lock); this one exits"
    exit 0
  fi
  cd "$WORK"
  export HF_HOME="$WORK/hf"
  export UV_CACHE_DIR="$WORK/uv-cache"
  export DEBIAN_FRONTEND=noninteractive
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

  step "machine"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  local driver_cuda free_gb
  driver_cuda="$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | grep -o '[0-9.]*$' || true)"
  free_gb="$(df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9')"
  echo "driver_cuda=$driver_cuda free_disk=${free_gb}G"
  echo "cgroup memory limit: $(cat /sys/fs/cgroup/memory.max 2> /dev/null || true)"
  if [ -z "$driver_cuda" ] || [ "${driver_cuda%%.*}" -lt 13 ]; then
    echo "FATAL: the driver supports CUDA '${driver_cuda:-unknown}'; sglang main needs CUDA 13."
    echo "Terminate this pod and deploy one with the CUDA 13.0 filter."
    exit 2
  fi
  if [ "$free_gb" -lt "${MIN_FREE_GB:-40}" ]; then
    echo "FATAL: only ${free_gb}G free under $WORK; about ${MIN_FREE_GB:-40}G is needed (set Container Disk to 100 GB)."
    exit 3
  fi

  step "system packages"
  if [ ! -f "$WORK/.apt_done" ]; then
    apt-get update -qq
    if apt-get install -y -qq --no-install-recommends \
      build-essential cmake perl pkg-config libssl-dev git curl ca-certificates \
      libnuma1 libnuma-dev fonts-dejavu-core fonts-wqy-zenhei > /dev/null; then
      touch "$WORK/.apt_done"
    else
      echo "WARNING: apt-get install failed; continuing with what the image has"
    fi
  fi

  step "CUDA toolkit"
  local cuda_home=""
  for c in "${CUDA_HOME:-/nonexistent}" /usr/local/cuda-13.0 /usr/local/cuda /usr/local/cuda-13*; do
    if [ -x "$c/bin/nvcc" ]; then
      cuda_home="$c"
      break
    fi
  done
  if [ -z "$cuda_home" ]; then
    echo "FATAL: no nvcc under /usr/local/cuda*; use the 'PyTorch 2.15.0 / CUDA 13.0.0' template."
    exit 2
  fi
  {
    echo "export CUDA_HOME=$cuda_home"
    echo "export PATH=$cuda_home/bin:\$HOME/.local/bin:\$HOME/.cargo/bin:\$PATH"
  } > "$WORK/env.sh"
  # shellcheck disable=SC1091
  source "$WORK/env.sh"
  nvcc --version | tail -1

  step "uv and rust"
  if ! command -v uv > /dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  if ! command -v cargo > /dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal
  fi
  uv --version
  cargo --version

  step "source: code $CODE_SHA, scripts $SCRIPTS_SHA"
  # Full clone: the version lookup of the editable install reads the tags.
  if [ ! -f "$WORK/.clone_done" ]; then
    rm -rf "$WORK/sglang"
    git clone --quiet "$fork_url" "$WORK/sglang" || { echo "FATAL: git clone failed"; exit 2; }
    touch "$WORK/.clone_done"
  fi
  local repo="$WORK/sglang"
  for sha in "$CODE_SHA" "$SCRIPTS_SHA"; do
    git -C "$repo" cat-file -e "$sha^{commit}" 2> /dev/null \
      || git -C "$repo" fetch -q origin "$sha" \
      || { echo "FATAL: cannot fetch $sha"; exit 2; }
  done
  git -C "$repo" checkout -q -- . 2> /dev/null || true
  git -C "$repo" checkout -q --detach "$SCRIPTS_SHA" || { echo "FATAL: checkout failed"; exit 2; }
  if ! git -C "$repo" diff --quiet "$CODE_SHA" "$SCRIPTS_SHA" -- python test docs; then
    echo "FATAL: $SCRIPTS_SHA changes more than the scripts folder relative to $CODE_SHA"
    exit 2
  fi
  local scripts="$repo/e2e-hunyuanocr"
  git -C "$repo" log --oneline -2 | cat

  step "python environment (editable install, about 10 minutes the first time)"
  if [ ! -x "$WORK/venv/bin/python" ]; then
    uv venv --python 3.12 --managed-python "$WORK/venv"
  fi
  # shellcheck disable=SC1091
  source "$WORK/venv/bin/activate"
  if [ ! -f "$WORK/.install_done" ]; then
    (cd "$repo" && uv pip install --prerelease=allow -e python pytest rapidfuzz) \
      || { echo "FATAL: install failed"; exit 2; }
    touch "$WORK/.install_done"
  fi
  python - << 'PY' > "$WORK/env.txt" || { echo "FATAL: torch does not see the GPU"; cat "$WORK/env.txt"; exit 2; }
import importlib.metadata as m
import os
import subprocess
import time

import torch


def v(name):
    try:
        return m.version(name)
    except Exception:
        return "-"


gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
    capture_output=True,
    text=True,
).stdout.strip()
print("date", time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
print("gpu", gpu)
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())
names = ("transformers", "sglang", "flashinfer-python", "sglang-kernel", "tokenizers", "pillow")
print(*[f"{n} {v(n)}" for n in names])
print("code", os.environ["CODE_SHA"], "scripts", os.environ["SCRIPTS_SHA"])
assert torch.cuda.device_count() >= 1
PY
  cat "$WORK/env.txt"

  step "model weights"
  if [ ! -s "$WORK/snapshot_path" ]; then
    python - << 'PY' > "$WORK/snapshot_path.tmp" || { echo "FATAL: model download failed"; exit 2; }
from huggingface_hub import snapshot_download

# 1.5 at the top of the repo, the 1.0 release under v1.0/; the DFlash draft is not used.
print(snapshot_download("tencent/HunyuanOCR", ignore_patterns=["dflash/*", "assets/*"]))
PY
    tail -1 "$WORK/snapshot_path.tmp" > "$WORK/snapshot_path"
  fi
  export HY_SNAPSHOT
  HY_SNAPSHOT="$(cat "$WORK/snapshot_path")"
  echo "snapshot: $HY_SNAPSHOT"
  ls "$HY_SNAPSHOT" "$HY_SNAPSHOT/v1.0" 2> /dev/null | tr '\n' ' '
  echo
  du -shL "$HY_SNAPSHOT" | cat

  local driver="${DRIVER:-driver3.py}"
  local summary="SUMMARY3.md"
  if [ "$driver" = "driver.py" ]; then
    summary="SUMMARY.md"
  elif [ "$driver" = "driver2.py" ]; then
    summary="SUMMARY2.md"
  fi
  step "driver $driver"
  if [ "${FORCE:-}" = "1" ] && [ -f "$WORK/results/$summary" ]; then
    # A forced rerun overwrites step results; keep the earlier run beside them.
    local keep
    keep="$WORK/earlier-$(date -u +%H%M%S)"
    mkdir -p "$keep"
    cp -r "$WORK/results" "$WORK/logs" "$keep/"
    echo "earlier results kept in $keep"
  fi
  # shellcheck disable=SC2086
  python "$scripts/$driver" ${DRIVER_STEPS:-all}
  step "done: $WORK/results/$summary"
  cat "$WORK/results/$summary"
  echo
  echo "=== ALL DONE ==="
}

step() {
  echo
  echo "=== [$(date -u +%H:%M:%S) UTC] $* ==="
}

main "$@"
