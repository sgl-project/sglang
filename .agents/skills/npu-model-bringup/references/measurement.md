# Measurement scripts

Prepare local copies under `$LOCAL_TRIAL/scripts/<full-model-name>/` while the service loads. Verify with `bash -n`. Confirm settings against the live server before use. Run only with compute authorization and the [service checks](adaptation.md#s3-acceptance-and-baseline). [Stage only execution inputs](state-templates.md#artifact-transfer). Keep each variant separate and save the actual command, logs, producer exit, native reports and gate evidence locally.

## AISBench

Copy [pure P](../assets/bench/bench_16k_0k_r0_p0_cc32_rr0_n64.sh) and [pure D](../assets/bench/bench_16k_1k_r100_p1_cc32_rr0_n64.sh) to `bench/`. Match `AISBENCH` and `tools/config.py` to the actual `/server_info`. Serialize clients using the same tools checkout. Set `--npu_num` to physical packages and D's `--dp` to the number of prefix caches to warm. Run each with Bash. Use the [measurement contract](gates.md#tuning-checks-s3s5) for validity and scoring. For diagnostics use [native profiling](performance-tuning.md#native-profiling) separately.

Keep independent launch and benchmark copies for P and D. For example, use `serve/mix/serve_p.sh` with the P case and `serve/mix/serve_d.sh` with the D case. Link an identical launcher once. Set `CONCURRENCY` and `REQUESTS` in each benchmark copy for `--concurrency` and `--data_num`. Use at least as many requests as the intended concurrency. Check endpoint, device count, warmup and cache settings against that phase's service. Keep the sample scripts unchanged and name each trial copy for its actual settings.

Both cases use `tools/GSM8K.jsonl`. Preserve each comparison group's JSONL and SHA256. `normal` may reuse an existing file, so use `--dataset <frozen-jsonl>` on repeat P runs. Keep warmup and formal inputs separate. Verify low P reuse. Enable prefix reuse for D and keep `--prefix_test`, `--prefix_seed 42` and `--repeat_rate 100%`. Read the second report for D.

During P, prepare D settings locally. During D, review P evidence already on the coordinator. Keep competing jobs, large copies and heavy analysis off the serving host throughout formal timing.

### Warmup and timing audit

1. Warm only missing per-rank chunks, batch shapes and graph buckets outside timing. For P use separate AISBench inputs with different prefixes. For D cover sustained decode if needed and keep the native prefix warmup. Let compilation finish. Keep profiling and debug hooks off.
2. Save the formal output directory, exit and service log range across ranks. Check the first formal send through the last completion against compile and profiling events on a common clock. If clocks differ, bracket the entire client run with service log positions. Resolve any overlap with that wider interval before accepting the result.
3. Send PM the window, sources, compile and profiling counts (including zero), successes, lengths and cache reuse. PM checks the [timing rules](gates.md#tuning-checks-s3s5) and the owner flags any [comparison still needed](performance-tuning.md#before-leaving-a-candidate) before planned shutdown or a configuration change. Recover incomplete evidence first. For an invalid window, preserve it, fix the cause and repeat that phase in a fresh trial. Keep the other result only if still valid.

Use the deployed AISBench event definitions. For a stream with request start followed by token delivery timestamps, use the **last** delivery even when chunks coalesce. Read the generated token count from the result. Timestamp counts can differ. Check units and compare with native percentiles and elapsed time. Investigate contradictions before ranking candidates.

On P retries check for cached frozen prompts. Only if reuse is materially high, restore low reuse with a supported request-cache flush on the drained, owned service when authorized, or relaunch the same configuration if necessary. Recheck readiness and warmup. Keep the frozen inputs and compilation caches intact.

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

For each distinct final inference path, run [eval_gpqa.sh](../assets/eval/eval_gpqa.sh) from `eval/` on the [E0-selected runtime](environment.md#accuracy-preparation) before stopping its service. Use `evidence.accuracy` from the original full receipt. Verify the version, executable, dataset directory and digest. If only AISBench settings differ, link the same verified G2 result to both phases. Keep EvalScope settings independent of AISBench concurrency.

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
