#!/usr/bin/env bash
# Use the runtime recorded by E0. Bind only to the verified service or loopback tunnel.
set -euo pipefail
umask 077

ROOT=/workspace/bringup/accuracy
RECEIPT="$ROOT/../E0_RESULT.json"
RUNTIME=container
MODEL=Qwen3.5-397B-A17B
API_URL=http://127.0.0.1:30000/v1
BATCH=16
# Verify the deployed thinking switch before use. Do not send both examples.
# MiniMax M3.1: replace the extra_body value with {"thinking":{"type":"enabled"}}.
GENERATION='{"temperature":0.6,"top_p":0.95,"top_k":20,"max_tokens":65536,"timeout":3600,"extra_body":{"chat_template_kwargs":{"enable_thinking":true}}}'

export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$ROOT/cache" TORCH_DEVICE_BACKEND_AUTOLOAD=0
case "$RUNTIME" in
    container) PYTHON=python3; CLI=$(command -v evalscope) ;;
    coordinator) PYTHON="$ROOT/venv/bin/python"; CLI="$ROOT/venv/bin/evalscope" ;;
    *) printf 'Unknown E0 accuracy runtime\n' >&2; exit 2 ;;
esac
DATASET_ARGS=$("$PYTHON" -I -B - "$ROOT" "$RECEIPT" "$RUNTIME" "$CLI" <<'PY'
import hashlib, json, sys
from importlib.metadata import version
from pathlib import Path

root = Path(sys.argv[1]).resolve()
receipt = json.loads(Path(sys.argv[2]).read_bytes())
a = receipt['evidence']['accuracy']
if a['runtime'] != sys.argv[3] or a['cli'] != sys.argv[4]:
    sys.exit('Wrong EvalScope runtime or entry point')
if a['runtime'] == 'container' and a['container_id'] != receipt['evidence']['container']['id']:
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
"$PYTHON" -I -B "$CLI" eval \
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
    --no-timestamp

# Read the primary metric from EvalScope; never score model text here.
"$PYTHON" -I -B - "$OUT" <<'PY'
import json, sys
from pathlib import Path
from evalscope.report.report import Report

out = Path(sys.argv[1])
path, = (out / 'reports').glob('*/gpqa_diamond.json')
report = Report.from_json(str(path))
metric, run = report.primary_metric, report.execution_summary
if (report.dataset_name != 'gpqa_diamond' or not run or run.incomplete or run.errored
        or run.requested != 198 or run.succeeded != 198
        or not metric or metric.identity.name != 'accuracy' or metric.identity.aggregation != 'mean'
        or metric.num != 198 or metric.score is None or not 0 <= metric.score <= 1):
    sys.exit('Invalid GPQA run: check the report and service logs')
predictions, = (out / 'predictions').glob('*/gpqa_diamond_default.jsonl')
reviews, = (out / 'reviews').glob('*/gpqa_diamond_default.jsonl')
with predictions.open(encoding='utf-8') as f:
    rows = [json.loads(line) for line in f]
with reviews.open(encoding='utf-8') as f:
    graded = [json.loads(line)['index'] for line in f]
if len(rows) != 198 or len(graded) != 198 or len(set(graded)) != 198 or set(graded) != {r['index'] for r in rows}:
    sys.exit('Invalid GPQA run: duplicate, missing or mismatched samples')
for row in rows:
    result = row['model_output']
    if result['error'] or result['choices'][0]['stop_reason'] != 'stop':
        sys.exit('Invalid GPQA run: incomplete generation; check the output budget')
passed = metric.score >= 0.70
print(f"G2={'pass' if passed else 'fail'} GPQA-Diamond accuracy={metric.score:.2%} n={metric.num}")
sys.exit(0 if passed else 10)
PY
