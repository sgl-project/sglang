# YuE2-3B INT8 H128 (AR delta)

Experimental INT8 decode checkpoint for YuE2-3B on AMD Strix Halo (gfx1151).

## What is quantized

- AR decode linears only (`q/k/v/o`, `gate/up/down`), H128 normalized Hadamard rotation
- `lm_head`: **bf16**
- prefill: **bf16**
- keep bf16: `*.v,16.down,17.down,9.down`
- NAR and VAE unchanged; weight/activation int8 block scales
- base: `m-a-p/YuE2-3B` @ `8f24312f187763b9854adeec87e437e2b03bbff1`
- license: CC-BY-NC-4.0 (same as base weights)

## Published artifacts

- Hugging Face model: <https://huggingface.co/yiakwy-xpu-team/YuE2-3B-INT8-H128>
- Listening demo: <https://yiakwy-xpu-ml-framework-team.github.io/AMD-sglang-yue2/>
  (repo: <https://github.com/yiakwy-xpu-ml-framework-team/AMD-sglang-yue2>)

## Results

Warm-server runs, 1024 semantic tokens / 40.96 s audio unless noted:

| run | BF16 exact | INT8 H128 |
|---|---:|---:|
| ODE2, 1024 tokens | 70.38 s | 46.96 s |
| ODE32, 1024 tokens | 80.29 s | 61.12-65.79 s |
| ODE32, 2048 tokens | — | 89.59 s (59 s audio, early EOS) |

Post-topk-update recheck: INT8 ODE2 47.37 s, ODE32 62.1 s; no performance regression.
Audio samples, stem comparisons and per-stage timings are on the demo page.

## Reproduce

Download the base model and delta:

```bash
hf download m-a-p/YuE2-3B \
  --revision 8f24312f187763b9854adeec87e437e2b03bbff1 \
  --local-dir ./YuE2-3B
hf download yiakwy-xpu-team/YuE2-3B-INT8-H128 \
  --local-dir ./YuE2-3B-int8-h128
```

On the development workstation, the local (not committed) helpers in the repo
root are:

```bash
export BASE_MODEL=$PWD/YuE2-3B
export INT8_CHECKPOINT=$PWD/YuE2-3B-int8-h128
export VAE_PATH=/path/to/YuE2-Vae

USE_INT8=1 SGLANG_YUE2_BASE_MODEL=$BASE_MODEL \
  INT8_CHECKPOINT=$INT8_CHECKPOINT VAE_PATH=$VAE_PATH \
  bash start_yue2.sh

bash test_yue2.sh --tokens 1024 --abc 128 --frames 1024 --ode 2 \
  --name int8_ode2_1024
bash test_yue2.sh --tokens 1024 --abc 128 --frames 1024 --ode 32 \
  --name int8_ode32_1024
```

`start_yue2.sh` defaults to `USE_INT8=1`, `SGLANG_YUE2_INT8_LM_HEAD=0`, and
`SGLANG_YUE2_INT8_SCOPE=all`; the delta checkpoint config also records
`scope=ar_linears_only` and `prefill=bf16`.

The NAR fast path uses the ROCm `sgl_kernel` ops built from
`python/sglang/kernels/aot/csrc/elementwise/rocm_norm_rope.hip`; when that
extension is unavailable it falls back to Triton/native ops.

#### Server

<details>
<summary>click to open</summary>

```bash
#!/usr/bin/env bash
# Start the YuE2 audio server with the tuned ROCm config.
#
#   bash start_yue2.sh          # background, waits for /health, logs to /tmp/opencode/yue2/server.log
#   bash start_yue2.sh -f       # foreground (Ctrl-C stops)
#
# Overridable: USE_INT8 INT8_CHECKPOINT BASE_MODEL VAE_PATH PORT HOST
#              SGLANG_YUE2_JIT_GEMV SGLANG_YUE2_EAGER_DECODE LOG PIDFILE
#              SGLANG_YUE2_HSA_IDLE HSA_IDLE_LIB
# USE_INT8=1 (default) -> H128 delta checkpoint; USE_INT8=0 -> bf16 exact.
# SGLANG_YUE2_HSA_IDLE=0 -> use the stock ROCr runtime (idle CPU will spin on
# WSL2; see scripts/amd/strix_halo/README.md).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-$HOME/venvs/sglang-yue2}"
export BASE_MODEL="${BASE_MODEL:-$HOME/models/YuE2-3B}"
export INT8_CHECKPOINT="${INT8_CHECKPOINT:-$HOME/models/yue2-3b}"
export VAE_PATH="${VAE_PATH:-$HOME/models/YuE2-Vae}"
export USE_INT8="${USE_INT8:-1}"

export PORT="${PORT:-30065}"
export HOST="${HOST:-0.0.0.0}"

export CC=/opt/rocm/lib/llvm/bin/clang
export CXX=/opt/rocm/lib/llvm/bin/clang++
export PYTHONPATH="$REPO_ROOT/python"

if [ "${USE_INT8}" = "1" ]; then
    if [ -f "${INT8_CHECKPOINT}/quant_config.json" ] && \
       [ -f "${INT8_CHECKPOINT}/ar_int8.safetensors" ]; then
        export MODEL_PATH="${INT8_CHECKPOINT}"
        export SGLANG_YUE2_BASE_MODEL="${BASE_MODEL}"
        echo "[start_yue2] model=${MODEL_PATH} (INT8 H128 delta, base=${BASE_MODEL})"
    else
        echo "[start_yue2] INT8 checkpoint not found at ${INT8_CHECKPOINT};" \
             "falling back to on-load quantization from ${BASE_MODEL}" >&2
        export MODEL_PATH="${BASE_MODEL}"
        echo "[start_yue2] model=${MODEL_PATH} (bf16 + on-load INT8)"
    fi
    export SGLANG_YUE2_INT8=1
    export SGLANG_YUE2_INT8_SCOPE="${SGLANG_YUE2_INT8_SCOPE:-all}"
    export SGLANG_YUE2_INT8_LM_HEAD="${SGLANG_YUE2_INT8_LM_HEAD:-0}"
    export SGLANG_YUE2_INT8_KEEP_BF16="${SGLANG_YUE2_INT8_KEEP_BF16:-*.v,17.down,9.down,16.down}"
else
    export MODEL_PATH="${BASE_MODEL}"
    export SGLANG_YUE2_INT8=0
    unset SGLANG_YUE2_INT8_SCOPE SGLANG_YUE2_INT8_LM_HEAD SGLANG_YUE2_INT8_KEEP_BF16
    echo "[start_yue2] model=${MODEL_PATH} (bf16 exact)"
fi

# JIT GEMV is independent of INT8: it accelerates bf16/fp16 nn.Linear decode.
# For an INT8 delta, keep-bf16 modules can still use it; quantized linears are
# replaced by their own int8 kernels afterwards.
export SGLANG_YUE2_JIT_GEMV="${SGLANG_YUE2_JIT_GEMV:-1}"
export SGLANG_YUE2_EAGER_DECODE="${SGLANG_YUE2_EAGER_DECODE:-auto}"
export SGLANG_YUE2_FAST_SAMPLER="${SGLANG_YUE2_FAST_SAMPLER:-1}"
# The native small-k sorted topk (B=1, L<=200k, k<=1024) is selected
# automatically by shape in the sampler adapter; no env flag is required.
# Unsupported shapes use the adapter's explicit 3-stage + torch.sort fallback.
export SGLANG_YUE2_NAR_QUERY_CHUNK="${SGLANG_YUE2_NAR_QUERY_CHUNK:-auto}"

# Idle CPU: passive waits so OpenMP pools sleep instead of spinning.  Do not
# clamp OMP_NUM_THREADS here: CPU-side preprocessing/VAE work should keep the
# host parallelism, and the real idle spin was the ROCr runtime above.
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-passive}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-0}"
export KMP_BLOCKTIME="${KMP_BLOCKTIME:-0}"

# ROCm 7.2.4 on WSL2 busy-spins ROCr's AsyncEventsLoop threads (~2 cores per
# GPU process) because /dev/dxg exposes no interrupt-backed HSA events.  AMD
# fixed this in rocm-systems#7898 (merged after 7.2.4); use a locally built
# 7.2.4 runtime with that backoff preloaded so an idle server really idles.
HSA_IDLE_LIB="${HSA_IDLE_LIB:-$REPO_ROOT/scripts/amd/strix_halo/lib/libhsa-runtime64.so.1}"
HSA_PRELOAD=""
if [ "${SGLANG_YUE2_HSA_IDLE:-1}" = "1" ] && [ -f "${HSA_IDLE_LIB}" ]; then
    export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}"
    HSA_PRELOAD="${HSA_IDLE_LIB}"
    echo "[start_yue2] HSA idle-spin fix: ${HSA_IDLE_LIB}"
elif [ "${SGLANG_YUE2_HSA_IDLE:-1}" = "1" ]; then
    echo "[start_yue2] warning: HSA idle-spin fix not found at ${HSA_IDLE_LIB};" \
         "stock ROCr will busy-spin on WSL2 while idle." \
         "Build it with scripts/amd/strix_halo/build_hsa_idle_runtime.sh" >&2
fi

LOG="${LOG:-/tmp/opencode/yue2/server.log}"
PIDFILE="${PIDFILE:-/tmp/opencode/yue2/server.pid}"

mkdir -p "$(dirname "$LOG")" "$(dirname "$PIDFILE")"

if pgrep -f 'sglang serve' >/dev/null 2>&1; then
    echo "a server is already running:"
    pgrep -af 'sglang serve' | head -3
    echo "stop it first: pkill -f 'sglang serve'"
    exit 1
fi

if [ "${1:-}" = "-f" ] || [ "${1:-}" = "--foreground" ]; then
    if [ -n "${HSA_PRELOAD}" ]; then
        exec env LD_PRELOAD="${HSA_PRELOAD}${LD_PRELOAD:+:${LD_PRELOAD}}" \
            bash "$VENV/serve_yue2.sh"
    fi
    exec bash "$VENV/serve_yue2.sh"
fi

if [ -n "${HSA_PRELOAD}" ]; then
    setsid nohup env LD_PRELOAD="${HSA_PRELOAD}${LD_PRELOAD:+:${LD_PRELOAD}}" \
        bash "$VENV/serve_yue2.sh" >"$LOG" 2>&1 </dev/null &
else
    setsid nohup bash "$VENV/serve_yue2.sh" >"$LOG" 2>&1 </dev/null &
fi
echo $! >"$PIDFILE"
echo "starting pid $(cat "$PIDFILE")  log=$LOG"

for i in $(seq 1 300); do
    if curl -sf --max-time 3 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "ready: http://127.0.0.1:${PORT}  (health ok after ~$((i * 2))s)"
        echo "stop:  kill $(cat "$PIDFILE")   # or: pkill -f 'sglang serve'"
        exit 0
    fi
    sleep 2
done
echo "server not healthy after 600s; last log lines:" >&2
tail -n 40 "$LOG" >&2
exit 1
```
</details>


#### Client

<details>
<summary></summary>

```bash
#!/usr/bin/env bash
# End-to-end test for the YuE2 audio server, using exactly the curl flow.
#
#   bash test_yue2.sh                       # 1024 tokens ~= 41 s audio, localhost
#   bash test_yue2.sh --tokens 256          # 256 tokens ~= 10 s audio
#   bash test_yue2.sh --abc-file score.abc --cot melody --name test_1
#   bash test_yue2.sh --instrumental --abc-file score.abc --name test_1
#
# Options:
#   --url URL              server URL (default http://127.0.0.1:30065)
#   --tokens N             semantic token budget (25/s; 4500 ~= 180 s)
#   --abc-tokens N         ABC token budget (default 4096 with --abc-file)
#   --abc-file PATH        ABC score; sets abc in the request
#   --cot MODE             off | melody | full (default full)
#   --style TEXT           override style from --song
#   --style-file PATH      read style from file
#   --lyrics TEXT          override lyrics (use --instrumental for empty)
#   --lyrics-file PATH     read lyrics from file
#   --instrumental         empty lyrics + cot=melody
#   --frames N             vae_core_frames chunk size (default 1024)
#   --seed N --out DIR --name NAME --song JSON --ode N/--odes N
#   --timeout SEC          curl timeout (default 3600)
set -euo pipefail

URL="${URL:-http://127.0.0.1:30065}"
PY="${PY:-$HOME/venvs/sglang-yue2/bin/python}"
OUT="${OUT:-/tmp/yue2/test}"

TOKENS="${TOKENS:-1024}"
ABC_TOKENS="${ABC_TOKENS:-4096}"
FRAMES="${FRAMES:-1024}"
ODE="${ODE:-2}"
SEED="${SEED:-831001}"
COT="${COT:-full}"
ABC_FILE=""
STYLE=""
STYLE_SET=0
LYRICS=""
LYRICS_SET=0
INSTRUMENTAL=0
TIMEOUT="${TIMEOUT:-3600}"
RUN_NAME="${RUN_NAME:-test_1}"
SONG_JSON="${SONG_JSON:-$HOME/workspace/Github/YuE/examples/song.json}"

while [ $# -gt 0 ]; do
    case "$1" in
        --url) URL="$2"; shift 2 ;;
        --tokens) TOKENS="$2"; shift 2 ;;
        --abc-tokens) ABC_TOKENS="$2"; shift 2 ;;
        --abc) ABC_TOKENS="$2"; shift 2 ;;  # backwards-compatible token budget
        --abc-file) ABC_FILE="$2"; shift 2 ;;
        --cot) COT="$2"; shift 2 ;;
        --style) STYLE="$2"; STYLE_SET=1; shift 2 ;;
        --style-file) STYLE="$(cat "$2")"; STYLE_SET=1; shift 2 ;;
        --lyrics) LYRICS="$2"; LYRICS_SET=1; shift 2 ;;
        --lyrics-file) LYRICS="$(cat "$2")"; LYRICS_SET=1; shift 2 ;;
        --instrumental) INSTRUMENTAL=1; COT="melody"; shift ;;
        --frames) FRAMES="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --name) RUN_NAME="$2"; shift 2 ;;
        --song) SONG_JSON="$2"; shift 2 ;;
        --ode|--odes) ODE="$2"; shift 2 ;;
        --timeout) TIMEOUT="$2"; shift 2 ;;
        -h|--help) sed -n '2,29p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [ -n "$ABC_FILE" ] && [ ! -f "$ABC_FILE" ]; then
    echo "ABC file not found: $ABC_FILE" >&2
    exit 2
fi
[ "$INSTRUMENTAL" = "1" ] && { LYRICS=""; LYRICS_SET=1; }

mkdir -p "$OUT"

echo "[1/3] health check: $URL/health"
if ! curl -sf --max-time 5 "$URL/health" >/dev/null; then
    echo "server is not healthy at $URL" >&2
    exit 1
fi

echo "[2/3] POST $URL/v1/audio/generations  (tokens=$TOKENS abc_tokens=$ABC_TOKENS cot=$COT frames=$FRAMES seed=$SEED)"
PAYLOAD="$OUT/payload-$RUN_NAME.json"
RESP="$OUT/response-$RUN_NAME.json"
"$PY" - "$SONG_JSON" "$PAYLOAD" "$OUT" "$RUN_NAME" "$TOKENS" "$ABC_TOKENS" \
    "$FRAMES" "$ODE" "$SEED" "$COT" "$ABC_FILE" "$STYLE_SET" "$STYLE" \
    "$LYRICS_SET" "$LYRICS" <<'PY'
import json
import sys

(
    song_json, payload, out, name, tokens, abc_tokens, frames, ode, seed,
    cot, abc_file, style_set, style, lyrics_set, lyrics,
) = sys.argv[1:16]
song = json.load(open(song_json))
abc = open(abc_file, encoding="utf-8").read() if abc_file else None
if not abc:
    abc = None
p = dict(
    style=style if style_set == "1" else song["style"],
    lyrics=lyrics if lyrics_set == "1" else song["lyrics"],
    cot=cot,
    abc=abc,
    seed=int(seed),
    ode_steps=int(ode),
    semantic_max_tokens=int(tokens),
    abc_max_tokens=int(abc_tokens),
    vae_core_frames=int(frames),
    vae_halo_frames=16,
    output_path=out,
    output_file_name=f"{name}.wav",
)
json.dump(p, open(payload, "w"), ensure_ascii=False)
print(f"payload: {payload}  abc={'yes' if abc else 'no'}")
PY

CODE=$(curl -sS --max-time "$TIMEOUT" -o "$RESP" -w '%{http_code}' \
    -X POST "$URL/v1/audio/generations" \
    -H 'Content-Type: application/json' \
    --data-binary @"$PAYLOAD")
echo "      HTTP $CODE"
if [ "$CODE" != "200" ]; then
    echo "--- response ---" >&2
    cat "$RESP" >&2
    exit 1
fi
"$PY" - "$RESP" <<'PY'
import json
import sys

d = json.load(open(sys.argv[1]))
print({k: d[k] for k in ("id", "inference_time_s", "yue2_nar_fast") if k in d})
PY

echo "[3/3] output"
WAV="$OUT/$RUN_NAME.wav"
"$PY" - "$WAV" <<'PY'
import os
import sys

import numpy as np
from scipy.io import wavfile

path = sys.argv[1]
if not os.path.exists(path):
    print(f"server wrote its output on the server side: {path}")
    raise SystemExit(0)
sr, data = wavfile.read(path)
x = data.astype(np.float64)
print(f"{path}: {x.shape[0] / sr:.2f}s sr={sr} "
      f"rms={float(np.sqrt((x ** 2).mean())):.0f} "
      f"peak={float(np.abs(x).max()):.0f} "
      f"silence={float((np.abs(x) < 1).mean()):.4f}")
PY
```

</details>

## Notes

- Experimental checkpoint, not a production replacement for bf16.
- Long-song EOS/quality is still open; the 2048-token ODE32 run stopped early.
- Values/indices are gathered from raw scores; top-k is exact (padded k<=100
  to 512, sorted in-kernel).
