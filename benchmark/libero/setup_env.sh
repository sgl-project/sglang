#!/usr/bin/env bash
# Build the LIBERO client environment (Python 3.8, OpenPI's pins) under $LIBERO_HOME.
# The SGLang server runs in its own environment; this one only runs the simulator and the client.
#   LIBERO_HOME=~/libero_eval bash benchmark/libero/setup_env.sh
set -euo pipefail
unset PYTHONPATH
H=${LIBERO_HOME:-$HOME/libero_eval}
mkdir -p "$H/src" "$H/assets" "$H/config"
export UV_CACHE_DIR=$H/uv-cache UV_PYTHON_INSTALL_DIR=$H/uv-python
# uv's standalone CPython records clang as its compiler; fall back to gcc for source builds.
command -v clang >/dev/null || export CC=gcc CXX=g++

UV=$H/uv/uv
if [ ! -x "$UV" ]; then
  mkdir -p "$H/uv"
  curl -sfL https://github.com/astral-sh/uv/releases/download/0.5.1/uv-x86_64-unknown-linux-gnu.tar.gz |
    tar -xz -C "$H/uv" --strip-components=1
fi

cd "$H/src"
[ -d LIBERO/.git ] || git clone -q https://github.com/Lifelong-Robot-Learning/LIBERO.git
git -C LIBERO checkout -q f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
[ -d openpi/.git ] || git clone -q --depth 1 --filter=blob:none --sparse https://github.com/Physical-Intelligence/openpi.git
git -C openpi sparse-checkout set packages/openpi-client examples/libero

# LIBERO's dependencies do not build with setuptools>=70 on Python 3.8.
echo "setuptools<70" > "$H/build-constraints.txt"
[ -d "$H/venv" ] || "$UV" venv -q --python 3.8 "$H/venv"
source "$H/venv/bin/activate"
"$UV" pip sync -q openpi/examples/libero/requirements.txt LIBERO/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match \
  --build-constraint "$H/build-constraints.txt"
"$UV" pip install -q -e openpi/packages/openpi-client
"$UV" pip install -q --build-constraint "$H/build-constraints.txt" -e LIBERO
"$UV" pip install -q sentencepiece msgpack requests

# LIBERO prompts for a config path on first import unless this file exists.
cat > "$H/config/config.yaml" <<YAML
benchmark_root: $H/src/LIBERO/libero/libero
bddl_files: $H/src/LIBERO/libero/libero/bddl_files
init_states: $H/src/LIBERO/libero/libero/init_files
datasets: $H/src/LIBERO/libero/datasets
assets: $H/src/LIBERO/libero/libero/assets
YAML

# PaliGemma tokenizer (to build OpenPI-format prompts) and OpenPI's pi05_libero normalization stats.
curl -sfL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model -o "$H/assets/paligemma_tokenizer.model"
curl -sfL https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json \
  -o "$H/assets/pi05_libero_norm_stats.json"

cat > "$H/activate.sh" <<SH
source $H/venv/bin/activate
export PYTHONPATH=$H/src/LIBERO LIBERO_CONFIG_PATH=$H/config LIBERO_ASSETS=$H/assets
export MUJOCO_GL=\${MUJOCO_GL:-egl}
SH
source "$H/activate.sh"
python -c "from libero.libero import benchmark; print('LIBERO OK:', benchmark.get_benchmark_dict()['libero_10']().n_tasks, 'tasks')"
echo "Done. Run 'source $H/activate.sh' before eval_libero.py."
