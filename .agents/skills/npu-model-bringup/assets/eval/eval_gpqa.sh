#!/usr/bin/env bash
# Run in the verified serving container against its loopback endpoint.
set -euo pipefail
umask 077

ROOT=/workspace/bringup/accuracy
RECEIPT="$(dirname -- "$0")/accuracy-input.json"
MODEL=Qwen3.5-397B-A17B
PORT=30000
API_URL="http://127.0.0.1:$PORT/v1"
BATCH=16
MIN_ACCURACY=0.80
# Thinking switches vary by model. Enable it if supported; keep adaptive or unsupported models at their defaults.
GENERATION='{"temperature":1.0,"top_p":0.95,"max_tokens":65536,"timeout":3600}'

export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$ROOT/cache" TORCH_DEVICE_BACKEND_AUTOLOAD=0
[[ $PORT =~ ^[1-9][0-9]{0,4}$ && $PORT -le 65535 ]] || exit 2
CLI=$(command -v evalscope)
DATASET_ARGS=$(python3 -I -B - "$ROOT" "$RECEIPT" "$CLI" <<'PY'
import hashlib, json, sys
from importlib.metadata import version
from pathlib import Path

root = Path(sys.argv[1]).resolve()
receipt = json.loads(Path(sys.argv[2]).read_bytes())
a = receipt['evidence']['accuracy']
if a['runtime'] != 'container' or a['cli'] != sys.argv[3]:
    sys.exit('Wrong EvalScope runtime or entry point')
if not a['container_id'] or a['container_id'] != receipt['evidence']['container']['id']:
    sys.exit('Wrong EvalScope container binding')
data = root / 'gpqa_diamond'
source = data / 'train.jsonl'
if (receipt['status'] != 'ok' or receipt['phase'] != 'all' or a['dataset'] != 'gpqa_diamond'
        or a['samples'] != 198 or version('evalscope') != a['version'] or str(data) != a['dataset_dir']
        or data.is_symlink() or source.is_symlink() or set(data.iterdir()) != {source}
        or hashlib.sha256(source.read_bytes()).hexdigest() != a['sha256']):
    sys.exit('Invalid E0 accuracy binding; recheck the original receipt and dataset')
print(json.dumps({'gpqa_diamond': {'local_path': str(data), 'few_shot_num': 0}}))
PY
)
OUT=$(mktemp -d "$ROOT/gpqa-XXXXXXXX")
printf 'EvalScope output: %s\n' "$OUT"
eval_rc=0
python3 -I -B "$CLI" eval \
    --model "$MODEL" \
    --api-url "$API_URL" \
    --api-key EMPTY \
    --eval-type openai_api \
    --datasets gpqa_diamond \
    --dataset-args "$DATASET_ARGS" \
    --judge '{"strategy":"rule"}' \
    --generation-config "$GENERATION" \
    --eval-batch-size "$BATCH" \
    --repeats 1 \
    --seed 42 \
    --work-dir "$OUT" \
    --no-timestamp || eval_rc=$?
printf 'EvalScope exit: %s\n' "$eval_rc"

# A final passing native score takes precedence over individual request errors.
python3 -I -B - "$OUT" "$MIN_ACCURACY" "$eval_rc" "$RECEIPT" <<'PY'
import json, sys
from pathlib import Path
from evalscope.report.report import Report

out = Path(sys.argv[1])
threshold = float(sys.argv[2])
paths = list((out / 'reports').glob('*/gpqa_diamond.json'))
if len(paths) != 1:
    sys.exit('Expected one final GPQA report; check the original evaluation job')
report = Report.from_json(str(paths[0]))
metric = report.primary_metric
if (report.dataset_name != 'gpqa_diamond' or not metric
        or metric.identity.name != 'accuracy' or metric.identity.aggregation != 'mean'
        or not metric.num or metric.score is None or not 0 <= metric.score <= 1):
    sys.exit('No final GPQA accuracy/mean; check the native report')

summary = f'GPQA-Diamond accuracy={metric.score:.2%} n={metric.num}'
if metric.score >= threshold:
    print(f'G2=pass {summary}')
    sys.exit(0)

run = report.execution_summary
expected = json.loads(Path(sys.argv[4]).read_bytes())['evidence']['accuracy']['samples']
if (int(sys.argv[3]) or not run or run.incomplete or run.errored
        or run.requested != expected or run.succeeded != expected or metric.num != expected):
    sys.exit(f'G2=invalid {summary}; check evaluation errors before diagnosing the model')
print(f'G2=fail {summary}')
sys.exit(10)
PY
