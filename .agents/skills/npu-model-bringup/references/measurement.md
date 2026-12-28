# Measurement scripts

Prepare scripts under `$LOCAL_TRIAL/scripts/<full-model-name>/` on the coordinator. Run only with compute authorization, after the [service checks](adaptation.md#s3-acceptance-and-baseline). Verify syntax with `bash -n`, [stage only execution inputs](state-templates.md#artifact-transfer) and save the actual command, log and producer exit locally. Return native reports, timing data and gate evidence to `$LOCAL_TRIAL/results/` after the measurement. The examples take no arguments. Use separate directories for each variant.

## AISBench

Copy [pure P](../assets/bench/bench_16k_0k_r0_p0_cc32_rr0_n64.sh) and [pure D](../assets/bench/bench_16k_1k_r100_p1_cc32_rr0_n64.sh) to `bench/`. Match `AISBENCH` and `tools/config.py` to the actual `/server_info`. Serialize clients using the same tools checkout. Set `--npu_num` to physical packages and D's `--dp` to the number of prefix caches to warm. Run each with Bash. Use the [measurement contract](gates.md#tuning-checks-s3s5) for validity and scoring. For diagnostics use [native profiling](performance-tuning.md#native-profiling) separately.

Both cases use `tools/GSM8K.jsonl`. The wrapper repeats or truncates tokenized questions. `normal` may reuse an existing file. Preserve the baseline JSONL and SHA256, and use `--dataset <frozen-jsonl>` on repeat P runs. A radix-enabled service can measure P when reuse is low. For D remove `--disable-radix-cache`. Preserve `--prefix_test`, `--prefix_seed 42` and `--repeat_rate 100%` to construct and warm a shared prefix. Read the second report for D.

### Optional stable summary

Set `AISBENCH` to the same absolute E0 benchmark root and `out` to the absolute formal output directory. Preserve `total` and send no more requests. Check the actual subdirectory and configuration names first. If required files are missing, record that stable is unavailable.

```bash
set -euo pipefail
cd "${AISBENCH:?}/tools"
folder=performances/vllm-api-stream-chat
mkdir "${out:?}/stable" && mkdir -p "$out/stable/$folder" &&
    cp -r --reflink=auto "$out/$folder/"{gsm8k_details.jsonl,db_data} "$out/stable/$folder/" &&
    "$AISBENCH/bin/ais_bench" --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf \
        --mode perf_viz --summarizer stable_stage --work-dir "$out" --reuse stable \
        2>&1 | tee "$out/stable/summary.log"
```

## S6 evaluation

Before stopping the final service, copy [eval_gpqa.sh](../assets/eval/eval_gpqa.sh) to `eval/` on the [E0-selected runtime](environment.md#accuracy-preparation). Use `evidence.accuracy` from the original full receipt. Verify the version, executable, dataset directory and digest.

For `container`, use the verified container, its installed EvalScope and the service's loopback endpoint. Keep the full receipt on the coordinator. Generate only this runtime input there from the verified original, stage it beside the evaluation script and check its digest.

```bash
python3 -I -B - "$RUN/E0_RESULT.json" "$LOCAL_TRIAL/accuracy-input.json" <<'PY'
import json, sys
from pathlib import Path

r = json.loads(Path(sys.argv[1]).read_bytes())
e = r["evidence"]
a = e["accuracy"]
if r["status"] != "ok" or r["phase"] != "all" or a["runtime"] != "container":
    sys.exit("Expected a verified container evaluation binding")
fields = ("runtime", "container_id", "version", "cli", "dataset", "dataset_dir", "sha256", "samples")
inputs = {"container": {"id": e["container"]["id"]}, "accuracy": {k: a[k] for k in fields}}
with Path(sys.argv[2]).open("x", encoding="utf-8") as stream:
    json.dump({"phase": r["phase"], "status": r["status"], "evidence": inputs}, stream)
PY
```

For `coordinator`, use the original local receipt and private `accuracy/venv`. For a remote service, use an approved SSH tunnel with `-N -o ExitOnForwardFailure=yes -L 127.0.0.1:<local-port>:127.0.0.1:<service-port>`. Close only this tunnel afterward.

Set `RUNTIME`, `ROOT` (parent of `dataset_dir`), `RECEIPT`, `MODEL` (actual served ID) and `API_URL` (verified loopback service or tunnel). Model names in the examples are placeholders. Check the [G2 criteria](gates.md#g2-gpqa-diamond-accuracy) before running `bash eval/eval_gpqa.sh`. Save the exit and fresh output path. Require `G2=pass` with exit 0 or `G2=fail` with exit 10. Missing or conflicting verdicts are invalid. Keep native reports, predictions, reviews and effective settings private.
