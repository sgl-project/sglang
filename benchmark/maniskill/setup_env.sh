#!/usr/bin/env bash
# Build the ManiSkill environment that eval_maniskill.py runs in, and a checkpoint
# directory SGLang can serve.
#
#   setup_env.sh <install-dir>
#
# Creates <install-dir>/RLinf (pinned checkout; it defines the task), <install-dir>/venv
# (RLinf's own installer), <install-dir>/assets and <install-dir>/pi05_maniskill_sft, and writes
# <install-dir>/env.sh to source before running the evaluation. Needs uv, git, curl and
# an NVIDIA driver with Vulkan. Re-running skips what is already there.
set -Eeuo pipefail

[[ $# -eq 1 ]] || { echo "usage: $0 <install-dir>" >&2; exit 2; }
mkdir -p "$1"
ROOT="$(cd -- "$1" && pwd -P)"
RLINF_COMMIT=7a150695fb9a8b7750a316a408c0c9c7f76f8d47
CHECKPOINT=RLinf/RLinf-Pi05-ManiSkill-25Main-SFT
CHECKPOINT_REVISION=eb0e2c90726f7f0bdf99e8c9b6656917f0eb5030
ASSETS_REVISION=c23fc1880ed7861686d4f995360101eaee4d18a0
# The SentencePiece model OpenPI itself downloads; the Hugging Face PaliGemma repos are gated.
TOKENIZER=https://storage.googleapis.com/big_vision/paligemma_tokenizer.model

if [[ ! -d "${ROOT}/RLinf/.git" ]]; then
  git init -q "${ROOT}/RLinf"
  git -C "${ROOT}/RLinf" remote add origin https://github.com/RLinf/RLinf.git
  git -C "${ROOT}/RLinf" fetch -q --depth 1 origin "${RLINF_COMMIT}"
  git -C "${ROOT}/RLinf" checkout -q FETCH_HEAD
fi

# RLinf's installer also fetches the simulator's own assets into DOWNLOAD_DIR.
export DOWNLOAD_DIR="${ROOT}/assets"
mkdir -p "${DOWNLOAD_DIR}"
if [[ ! -x "${ROOT}/venv/bin/python" ]]; then
  (cd "${ROOT}/RLinf" &&
    bash requirements/install.sh --no-flash-attn --venv "${ROOT}/venv" embodied --model openpi --env maniskill_libero)
fi
"${ROOT}/venv/bin/hf" download --repo-type dataset RLinf/maniskill_assets \
  --revision "${ASSETS_REVISION}" --local-dir "${ROOT}/assets/rlinf_maniskill_assets" >/dev/null

# SGLang reads a LeRobot-style config next to the OpenPI weights. The horizon of 8
# and the 4 denoising steps are RLinf's evaluation settings for this checkpoint.
# SGLang picks the Pi0.5 pipeline from "pi05" in the path.
CKPT="${ROOT}/pi05_maniskill_sft"
mkdir -p "${CKPT}/tokenizer"
"${ROOT}/venv/bin/hf" download "${CHECKPOINT}" --revision "${CHECKPOINT_REVISION}" \
  --local-dir "${CKPT}/source" >/dev/null
ln -sfn source/model.safetensors "${CKPT}/model.safetensors"
cp "${CKPT}/source/physical-intelligence/maniskill/norm_stats.json" "${CKPT}/norm_stats.json"
[[ -f "${CKPT}/tokenizer/tokenizer.model" ]] ||
  curl -fL --retry 5 -sS -o "${CKPT}/tokenizer/tokenizer.model" "${TOKENIZER}"
echo '{"tokenizer_class": "GemmaTokenizer"}' >"${CKPT}/tokenizer/tokenizer_config.json"
cat >"${CKPT}/policy_preprocessor.json" <<'JSON'
{"name": "policy_preprocessor", "steps": [{"registry_name": "tokenizer_processor", "artifacts": {"tokenizer_name": "tokenizer"}}]}
JSON
cat >"${CKPT}/config.json" <<'JSON'
{
  "type": "pi05",
  "n_obs_steps": 1,
  "input_features": {
    "observation.images.base_0_rgb": {"type": "VISUAL", "shape": [3, 224, 224]},
    "observation.state": {"type": "STATE", "shape": [8]}
  },
  "output_features": {"action": {"type": "ACTION", "shape": [7]}},
  "empty_cameras": 2,
  "paligemma_variant": "gemma_2b",
  "action_expert_variant": "gemma_300m",
  "dtype": "bfloat16",
  "chunk_size": 8,
  "n_action_steps": 5,
  "max_action_dim": 32,
  "max_state_dim": 32,
  "num_inference_steps": 4,
  "min_period": 0.004,
  "max_period": 4.0,
  "image_resolution": [224, 224],
  "tokenizer_max_length": 200
}
JSON

cat >"${ROOT}/env.sh" <<EOF
# HOME holds the SAPIEN and ManiSkill assets RLinf's installer downloaded.
export HOME="${ROOT}/assets"
export MS_ASSET_DIR="${ROOT}/assets/.maniskill"
export MANISKILL_ASSET_DIR="${ROOT}/assets/rlinf_maniskill_assets"
export PYTHONPATH="${ROOT}/RLinf"
source "${ROOT}/venv/bin/activate"
EOF
echo "ManiSkill ready: source ${ROOT}/env.sh; serve ${CKPT}"
