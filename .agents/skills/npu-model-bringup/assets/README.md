# Bring-up examples

| Stage | Private copy or reference |
| --- | --- |
| E0 | [e0.example.json](config/e0.example.json) → coordinator `e0.json` |
| S2 | [serve.sh](serve/serve.sh) → `serve/mix/serve.sh` after adapting the tuning example for smoke |
| S3 | [One real answer](../references/gates.md#one-real-answer-s2s3) and separate [P](bench/bench_16k_0k_r0_p0_cc32_rr0_n64.sh) and [D](bench/bench_16k_1k_r100_p1_cc32_rr0_n64.sh) scripts in `bench/` |
| S3.5–S5 | [Native SGLang capture](profile/profile.sh) → `profile/profile.sh` for [diagnostics only](#native-profiling) |
| S6 | [eval_gpqa.sh](eval/eval_gpqa.sh) → `eval/eval_gpqa.sh` on the E0-selected client |

## Bootstrap

Use the [E0 worker instructions](../references/environment.md) for the setup command and modes. The coordinator needs Python 3.11+. `$SKILL` is the absolute skill directory. Choose `target.machine_type` from `A3` and `A5`. Device visibility checks cover all host logical devices. A later job may use only its authorized subset.

Optional settings in `e0.json` include the following fields.

- `target.host`, `user`, `port`, `ssh_config`, `identity_file` control SSH. `host` takes precedence over `alias`. Keep the approved route and verify the actual endpoint. Use paths only for identities.
- Codex can auto-detect the client. Otherwise set `mindie.client` to the integration ID, e.g. `cc`. Set `mindie.bin`, a trusted offline `mindie.bundle_dir` containing `install.py`, or `mindie.auto_install=false` as needed.
- For an existing container, optional `container.image` verifies the image ID. List only explicitly reviewed extra mounts in `container.approved_mounts` as `source:destination:ro|rw`. Never authorize a broad home or work bind. Keep `work_root` inside the container and separate from mounts.
- `model.served_model_name` and `aisbench.host_ip`, `host_port`, `pod_info` configure the client. Verify against the actual service before sending traffic.
- Set `kb.root` on the coordinator. Override `repos.sglang`, `repos.sgl-kernel-npu`, `repos.ops-transformer`, `aisbench.benchmark`, `aisbench.tools`, `kb.repos.sglang-kb` or `kb.repos.cannbot-knowledge` with `{ "url": "...", "ref": "..." }`. Use absolute `file:///...` mirrors on the cloning machine. Preserve clean pins. `ops-transformer` prefers the matching CANN branch and can fall back to `master` if unavailable. Retain the original repository receipt for offline checks or specify the verified ref explicitly.

Use `--phase local|host|container|repos|benchmark|kb|accuracy` only to isolate a step. The bootstrap checks prerequisites for remote phases. A check can use scratch files. The full receipt is `E0_RESULT.json` and targeted checks use `E0_RESULT.<phase>.json`. Exit 1 indicates a failed step. Configuration errors exit 2 without writing a new receipt. The [PM handoff](../SKILL.md#e0-environment) verifies saved evidence locally and cannot establish current device availability.

E0 prepares a private `work_root/aisbench/` with a `bin/ais_bench` launcher using the image Python and private dependencies under `lib/`. It checks GSM8K and streaming imports and the model-level stream setting. Preserve changed files and follow [E0 recovery](../references/environment.md#recovery) on conflicts.

## Accuracy

E0 checks the bound image's EvalScope CLI, rule judge, report API and offline adapter. `--phase accuracy` rechecks the host and existing container. With `--apply`, missing data can be staged from the coordinator using the pinned [GPQA-Diamond train.jsonl](https://www.modelscope.cn/datasets/AI-ModelScope/gpqa_diamond). Never overwrite conflicting data. For offline setup pre-stage that file under the coordinator's `accuracy/gpqa_diamond/` beside `e0.json`.

Use `evidence.accuracy` from the verified full receipt. The runtime must match `runtime`, `version`, `cli`, dataset directory and digest. A check without `--apply` can try an existing coordinator installation if the image lacks the dataset. This alone says nothing about compatibility of the image client.

- `container` uses the same container and its installed Python and CLI. Copy the full receipt unchanged to the private trial and verify its digest. Use the service's loopback endpoint.
- `coordinator` uses the private `accuracy/venv`. Setup installs `evalscope==1.16.0` there only if needed. For offline installation provide a trusted wheelhouse via `PIP_NO_INDEX=1` and `PIP_FIND_LINKS`. Use the original receipt and an authorized SSH tunnel with `-N -o ExitOnForwardFailure=yes -L 127.0.0.1:<local-port>:127.0.0.1:<service-port>`. Close only this tunnel afterward.

## Adapt the scripts

Use `scripts/<full-model-name>/` in the assigned trial. Under `static-only`, inspect the examples or run `bash -n` only. For an authorized launch, use the cookbook, serving revision, S1 contract and E0 paths. Keep each variant separate, verify the copied script's syntax and digest and capture its logs and exit. Run with Bash and no arguments.

### Service

The A3 example illustrates tuning with 16 logical devices on 8 physical packages. For S2 smoke disable decode graphs, remove the decode batch list and replace the optional fused MoE configuration with the simplest compatible backend. Omit EP and MoE flags on dense models. Keep required precision and cache semantics. Remove `--trust-remote-code` unless the code was reviewed and approved.

Use the observed device count and valid head and expert partitioning. In the example, `--tp-size`, `--ep-size` and `--attn-dp-size` are equal. Do not set `--dp-size` to that count as well. Check context, memory, page size and graph batches. The example splits a 30,720-token chunk into 1,920 per attention group. Use the commented `fused_op_max_tokens_per_rank` variant only if supported. For fused decode, size `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` for actual rows including speculative verification and padding.

Use the installed CANN setup path and put the mounted driver ahead of development stubs. New A5 containers set `ASCEND_USE_FIA=1`. The loopback interfaces assume one host. Verify CPU affinity and measure AIV, HCCL buffers, streams and allocator settings against the baseline. Enable `SGLANG_NPU_USE_MULTI_STREAM` only on a path that consumes it. Test `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` separately.

### AISBench

Match `AISBENCH` and `tools/config.py` to `/server_info`. Serialize clients using the same tools checkout. Set `--npu_num` to physical packages and D's `--dp` to the number of prefix caches to warm. Use [the measurement contract](../references/gates.md#tuning-checks-s3s5) for workloads, validity and scoring.

Both scripts use `tools/GSM8K.jsonl`. The wrapper repeats or truncates tokenized questions. `normal` may reuse an existing file. Preserve the baseline JSONL and its SHA256 and use `--dataset <frozen-jsonl>` on repeat P runs. A running radix-enabled service can measure P when reuse is low. For D remove `--disable-radix-cache`. Preserve `--prefix_test`, `--prefix_seed 42` and `--repeat_rate 100%`. They construct and warm a shared prefix. Read the second report for D.

For an optional native stable summary use the formal output directory as `out`. Preserve total and send no more requests. Check the actual subdirectory and configuration names first. If required files are missing, record that stable is unavailable.

```bash
set -o pipefail
folder=performances/vllm-api-stream-chat
mkdir "$out/stable" && mkdir -p "$out/stable/$folder" &&
    cp -r --reflink=auto "$out/$folder/"{gsm8k_details.jsonl,db_data} "$out/stable/$folder/" &&
    ais_bench --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf \
        --mode perf_viz --summarizer stable_stage --work-dir "$out" --reuse stable \
        2>&1 | tee "$out/stable/summary.log"
```

### Native profiling

Use `docs/docs/hardware-platforms/ascend-npus/optimization/profiling.mdx` in the deployed checkout and check `python3 -m sglang.profiler --help`. The [capture example](profile/profile.sh) is a client for an existing owned service, not a server launcher or benchmark.

1. Before launching a service you will profile, configure its admin key through the protected environment. Provide the same `SGLANG_ADMIN_API_KEY` to the profiler client only, never in the command line, scripts, logs or chat. Use the verified loopback URL and the same Python and SGLang revision as the server.
2. In one terminal, replay the matching [AISBench case](#aisbench) in a separate diagnostic trial. Once warmed prefill chunks or steady decode steps are running, use another terminal in the same serving container to run the following. Set `TRIAL` to the private absolute trial directory. Use `D` in place of `P` for a separate decode capture, after native prefix warmup.

```bash
export SGLANG_TORCH_PROFILER_DIR="${TRIAL:?}/profiles/P"
bash profile/profile.sh
```

3. This calls `/start_profile` with CPU and device activities and requests five forward steps. Allow enough traffic to trigger auto-stop. Do not also send `/stop_profile` for an auto-stop request. Check version-specific stage filtering if needed. The CLI returning does not prove the trace is ready.
4. Check server logs and the actual per-rank `*_ascend_pt/ASCEND_PROFILER_OUTPUT/` directories. Wait for any background parsing. Open `trace_view.json` in local MindStudio Insight and inspect available `kernel_details.csv`, `operator_details.csv` and `step_trace_time.csv`. Check the slow rank and its communication peers. Reparse incomplete exports on a copy only, using the matching Ascend tools. Follow the [fallback rules](../references/performance-tuning.md#native-profiling) for gaps. Never score this traffic as formal performance.

### S6 evaluation

Before stopping the final service, use the [selected runtime](#accuracy). The two example model names are independent placeholders. In the trial copy set `RUNTIME`, `ROOT` (parent of `dataset_dir`), `RECEIPT`, `MODEL` (actual served ID) and `API_URL` (verified loopback service or tunnel). Check all parameters against [G2](../references/gates.md#g2-gpqa-diamond-accuracy). Run `bash eval_gpqa.sh` once. Record the exit and fresh output path. A valid verdict requires both the printed `G2=pass` and exit 0, or `G2=fail` and exit 10. Missing or conflicting verdicts are invalid. Keep the native report, predictions, reviews and effective settings private.
