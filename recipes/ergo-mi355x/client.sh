#!/bin/bash
# The published InferenceX AgentX client (agentx-harness 1.0.14, the agentx preset: 3600 s, 10 warm-up requests a
# lane, seed 42) at concurrency C against a server from serve.sh, then the four reported metrics.
#
# usage: client.sh C [SERVER_URL]   (default http://127.0.0.1:30000)
# needs: Python 3.11-3.13 with  python -m pip install 'agentx-harness==1.0.14' sentencepiece
#        TOKENIZER: the client tokenizer directory (client-tokenizer/make.sh)
set -eo pipefail

CONC=${1:?usage: client.sh C [SERVER_URL]}
SERVER_URL=${2:-http://127.0.0.1:30000}
TOKENIZER=${TOKENIZER:?TOKENIZER: the directory client-tokenizer/make.sh built}
DATASET=semianalysis_cc_traces_weka_062126
OUTPUT_DIR=${OUTPUT_DIR:-$PWD/results/agentx-c${CONC}-$(date -u +%Y%m%dT%H%M%SZ)}

mkdir -p "$OUTPUT_DIR"
agentx profile \
  --url "$SERVER_URL" --endpoint /v1/chat/completions \
  --model ergo --tokenizer "$TOKENIZER" \
  --tokenizer-trust-remote-code \
  --concurrency "$CONC" \
  --public-dataset "$DATASET" \
  --server-metrics "${SERVER_URL}/metrics" \
  --output-artifact-dir "$OUTPUT_DIR/aiperf_artifacts" \
  2>&1 | tee "$OUTPUT_DIR/aiperf.log"

# interactivity = 1 / p90 of the per-request full-response ITL; tok/s/GPU = all tokens (cached input included) / s / 4
# (over the client's benchmark duration; InferenceX divides by the requests' span, within 0.5% of this here)
python3 - "$(find "$OUTPUT_DIR/aiperf_artifacts" -name profile_export_aiperf.json | head -1)" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"interactivity {1000 / d['full_response_inter_token_latency']['p90']:.1f} tok/s/user, "
      f"{d['total_token_throughput']['avg'] / 4:,.0f} tok/s/GPU, "
      f"TTFT p50 {d['time_to_first_token']['p50']:,.0f} ms, p90 {d['time_to_first_token']['p90']:,.0f} ms")
EOF
