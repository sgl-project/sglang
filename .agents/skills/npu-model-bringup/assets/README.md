# Bring-up examples

| File | Use |
| --- | --- |
| [config/e0.example.json](config/e0.example.json) | Copy to a private `e0.json` for environment setup only. |
| [serve/serve.sh](serve/serve.sh) | A3 MoE tuning example with fused dispatch and decode graphs. Adapt the copy to the actual model. |
| [Accuracy](eval/eval_gpqa.sh) | E0-selected client: EvalScope GPQA-Diamond, 198 questions. Not a performance run. |
| [Pure P](bench/bench_16k_0k_r0_p0_cc32_rr0_n64.sh) | 16,384 in, 1 out, no radix reuse. |
| [Pure D](bench/bench_16k_1k_r100_p1_cc32_rr0_n64.sh) | 16,384 in, 1,024 out, native single-prefix prewarm. |

## Bootstrap

Run on the coordinator with Python 3.11+. `$SKILL` is the absolute path to `npu-model-bringup`. In a **new private run directory** outside the checkout, fill `e0.json` with the SSH alias, platform, access mode, `container.image`, dedicated model directory and a fresh absolute, container-local `work_root`. In Codex, leave `mindie.client` unset for auto-detection. Outside the client, provide the integration ID (e.g. `codex` or `cc`), not a hostname. Never put credentials in JSON. For creation the example assumes a trusted image and approval for `privileged: true`, host networking and host IPC. Never infer privilege merely from a supplied image. For an existing container, replace `image` and `privileged` with its approved `name`. The bootstrap runs first; consult [E0 recovery](../references/e0-recovery.md) only for a specific blocker.

```bash
python3 -I "$SKILL/scripts/e0/e0_bootstrap.py" --config e0.json --dry-run --json
python3 -I "$SKILL/scripts/e0/e0_bootstrap.py" --config e0.json --apply --json
```

- `--apply` installs and checks MindIE-Agent for KB access on the coordinator. E0 uses SSH with host-key checks for inventory and native Docker for provisioning. It also prepares the repos and private AISBench settings. No host registration is required. Keep `E0_CONTAINER.json` for retries. The generated container runs only `sleep infinity`. A named existing container is inspected, not created or restarted. The script does not download weights or run inference. E0 never computes on NPU. Use `target.npu_mode=static-only` for setup only (default); use `direct` for an authorized run. Old shared/exclusive configs must be reviewed and updated explicitly; never infer compute permission. Do not reuse a stale generated `config.py`: use a fresh work root if it differs.
- Without `--apply`, verify the existing setup only. `--dry-run` returns `planned` without contacting the target or writing receipts. A single-phase check (`--phase local|host|container|repos|benchmark|kb|accuracy`) cannot replace the full receipt. Remote phases repeat prerequisite inventory checks.
- Exit `0` is success or a plan, `1` is a failed step, `2` is a bad config. Only `status=ok, phase=all` passes E0. The coordinator writes `E0_RESULT[.<phase>].json` beside the input. Use one config directory per run. Inspect only the failing component, retry, and transfer the full receipt as evidence. Check `npu-smi info` and `ss -ltnp` before compute. Busy or unhealthy devices are not available.
- Optional settings: `target.host/user/port/ssh_config/identity_file`, `mindie.bin`, `mindie.bundle_dir` (trusted offline release containing `install.py`), `mindie.auto_install=false`, `container.image` (compare local image ID), `container.approved_mounts` (reviewed `source:destination:ro|rw` strings), `model.served_model_name`, `aisbench.host_ip/host_port/pod_info`, `kb.root` (local only). Use `repos.sglang`, `repos.sgl-kernel-npu`, `repos.ops-transformer`, `aisbench.benchmark`, `aisbench.tools`, `kb.repos.sglang-kb`, `kb.repos.cannbot-knowledge` for `{ "url": "...", "ref": "..." }` overrides. Reuse matching clean checkouts without silently advancing branches; use a fresh root to refresh or avoid dirty checkouts. Offline Git mirrors use absolute `file:///...` URLs on the machine doing the clone.
- `work_root/aisbench/bin/ais_bench` uses the image Python. E0 verifies the GSM8K and stream client imports, not just `--help`. Missing allowlisted wheels (including `evaluate` and `janus`) go into private `aisbench/lib`. The private model template declares streaming at model level before AISBench validates latency. Existing different files are never overwritten; see E0.5.

The E0 worker runs the setup. The PM uses the returned receipt digest for a local read-only check: `python3 -I "$SKILL/scripts/e0/e0_bootstrap.py" --config e0.json --handoff "$RECEIPT_SHA256" --json`. This compares the full receipt to the exact config bytes, runtime evidence and applicable creation binding. Compare `action`, target, scope, image and paths to the approved request. It never probes the host, refreshes evidence or authorizes a launch. A changed or older receipt without a config digest needs reconciliation, not a blind retry.

## Where fixed steps run

`scripts/e0/e0_bootstrap.py` is the only setup command. It checks `accuracy` with Python in the verified container first; the other six phases use `install_mindie.sh`, `setup_host.sh`, `create_container.sh`, `prepare_repos.sh`, `prepare_aisbench.sh`, `prepare_kb.sh`. Invoke only the Python entry point so that host identity, `--apply`, run binding and pre-start validation stay in effect. No model calls, NPU compute, broad data mounts or automatic container replacement. Diagnostics go to stderr; stdout is the receipt.

Select `target.machine_type` from `A3` or `A5`. Use the actual target image and model path. The coordinator compares the platform with the probed product and any explicit image tag marker. New A5 containers set `ASCEND_USE_FIA=1`; keep it enabled in A5 service copies. Device IDs control topology, physical card counts control AISBench normalization. Run `python3 -I "$SKILL/tests/test_workflow.py" -v` for CPU-only regressions.

For new containers, if a `devlib/device` directory precedes the mounted HAL driver directory in the image library path, Docker puts the driver before that directory. Other entries retain their relative order. `evidence.container.hal_library` records the loaded HAL when visible. Existing containers are never patched.

Keep the original full or repository-phase receipt with the binding. The default `ops-transformer` selection prefers the CANN version branch and can fall back to `master` when the upstream has no matching branch. An offline check uses the recorded ref and commit for the same container, image, CANN version, path and origin. Without that evidence, specify the verified ref explicitly; a shallow checkout alone cannot establish that a branch was missing upstream.

## Accuracy

E0 checks the bound image's Python and EvalScope entry point, rule judge, report API and offline adapter before installing anything for accuracy. Use the recorded `evidence.accuracy.runtime` and version for every comparison. `--phase accuracy` rechecks host and container identity but does not provision a container. Under `--apply`, reuse verified data or stage only the pinned `train.jsonl` from [AI-ModelScope/gpqa_diamond](https://www.modelscope.cn/datasets/AI-ModelScope/gpqa_diamond) via the coordinator. Require its SHA256 and all 198 samples; never replace conflicting files. A check does not install or stage data.

- `container`: use the installed CLI with the image Python inside the same verified container. No pip install, extra host mount or tunnel. Copy the verified full E0 receipt unchanged into the private trial, verify its digest and point `RECEIPT` there. Never use another run's binding.
- `coordinator`: only when the image client is absent or incompatible. Reuse the private `accuracy/venv` beside `e0.json` or install `evalscope==1.16.0` there. Use the original full receipt and a verified loopback-only SSH tunnel (`-N -o ExitOnForwardFailure=yes -L 127.0.0.1:<local-port>:127.0.0.1:<service-port>`) for a remote service. Stop only this tunnel afterward. Never send prompts to an external service. For offline setup pre-stage the pinned file under `accuracy/gpqa_diamond/` and supply a trusted wheelhouse via `PIP_NO_INDEX=1` and `PIP_FIND_LINKS` if needed.

Copy [eval_gpqa.sh](eval/eval_gpqa.sh) to the selected trial's `scripts/<model>/eval/`. Set `RUNTIME`, `ROOT` (parent of `dataset_dir`), `RECEIPT`, `MODEL` (the actual served ID) and `API_URL`. Use **16 concurrent requests, max_tokens 65536, thinking on**. Check that the served context and KV capacity can accommodate the longest prompt plus that output budget. This is an output cap, not a forced length.

**Adapt `GENERATION` before use.** Read the exact model's cookbook and the deployed tokenizer template or chat handler. Pick only the documented request shape, not both. Examples of EvalScope `extra_body` values:

| Model example | `extra_body` |
| --- | --- |
| Qwen template with the thinking toggle | `{"chat_template_kwargs":{"enable_thinking":true}}` |
| MiniMax M3.1 Flash | `{"thinking":{"type":"enabled"}}` (omitting it can select adaptive mode) |

Default to `temperature=1.0` and `top_p=0.95`. Omit `top_k` rather than sending a placeholder. Keep these defaults unless the user specifies otherwise. Use the model's matching reasoning parser. For always-on models verify that behavior instead of inventing a flag. Verify one normal request with the same parameters produces evidence of thinking and a final answer. An accepted but ignored key is not confirmation; report unsupported or unresolved controls before formal scoring. Keep [G2](../references/gates.md#g2-gpqa-diamond-accuracy) fixed. Run `bash eval_gpqa.sh` without arguments; record its exit and the printed fresh output directory. `G2=pass` with exit 0 is eligible; `G2=fail` with exit 10 means low accuracy. Missing verdicts are invalid even if a subprocess exits 0. Keep the full native report, predictions, reviews and effective configuration private.

## Adapt the scripts

These are real commands, not dry runs. For static-only work, inspect the files and run `bash -n` only. After authorization, use the model cookbook, S1 contract and E0 inventory to edit private copies under `scripts/<full-model-name>/`. Keep the baseline and trial variants separate.

- **Service:** copy to `serve/mix/serve.sh`. The A3 MoE example uses 16 logical devices on 8 physical cards. For a compatible single group use `--tp-size`, `--ep-size` and `--attn-dp-size` equal to the observed logical count (e.g. 8 on an eight-device A5). Do not also set `--dp-size` to that count. Verify head/expert partitioning, model context, page size, memory and graph batch sizes for the target. Set `ASCEND_USE_FIA=1` on A5. Remove `--trust-remote-code` unless model code is reviewed and approved.
- **Environment:** keep the installed image's CANN setup path (`ascend-toolkit/latest/set_env.sh` or `cann/set_env.sh`). Put the mounted driver ahead of development stubs. The loopback interfaces are for one host. Check CPU affinity against the container CPU set and measure AIV, HCCL buffers, streams and allocator settings against the untuned baseline. Enable `SGLANG_NPU_USE_MULTI_STREAM` only on a model path that consumes it; try `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` separately when testing overlap. For `ascend_ops` fused decode, size `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` for actual per-rank rows including speculative verification and graph padding, not the prefill chunk.
- **Tuning vs smoke:** the example enables full decode graphs and `ascend_ops` fused MoE. For initial smoke, set decode graphs to `disabled`, remove the decode batch list and start with the simplest working MoE backend. Omit EP and MoE-only flags on dense models. The example's 30,720-token chunk splits into 1,920 tokens per attention-DP rank. Only use the commented `fused_op_max_tokens_per_rank` variant if the target parser supports it; recheck capacity when topology changes. For P keep `--disable-radix-cache`; for D remove that line and restart.
- **Bench:** copy both scripts to `bench/`. Match `AISBENCH` and `tools/config.py` to the service. Set `--npu_num` to the physical card count and D's `--dp` to the number of prefix caches to warm (16 here). Both cases use 64 formal requests, concurrency 32 and unlimited request rate. Run each separately after checking `/server_info`. For repeat P trials preserve the baseline JSONL, verify its SHA256 and add `--dataset <frozen-jsonl>` to the command. A seed alone does not fix the questions.
- **Run:** sync the reviewed copies, verify hashes and device/port availability, then run each script with Bash and no arguments. Capture logs in the trial directory. Do not run concurrent clients against the same tools checkout.

Both cases use `tools/GSM8K.jsonl` as the source of question text, not as an accuracy test. `--dataset_type` selects how to build prompts, not the corpus. The wrapper repeats or truncates tokenized questions to the requested length. `normal` may reuse an existing file; `prefix_cache` with `--prefix_seed 42` and 100% repetition shares one question across the warmup and formal requests. `--dataset` takes a prepared JSONL path, not the name `gsm8k`.

Read the official AISBench total and request details. For D use the second report, not prefix warmup. Confirm 64/64 successful requests, actual lengths and `cached_tokens` (P: 0; D: actual prompt length per request). A 100% repeat rate does not prove a full hit. Apply the [tuning checks](../references/gates.md#tuning-checks-s3s5); a successful shell exit is not a verdict.

For a native stable summary, reuse the formal output directory as `out`. Do not rerun requests or overwrite total. If the required files are missing, report that stable is unavailable.

```bash
folder=performances/vllm-api-stream-chat
mkdir "$out/stable" && mkdir -p "$out/stable/$folder" &&
    cp -r --reflink=auto "$out/$folder/"{gsm8k_details.jsonl,db_data} "$out/stable/$folder/" &&
    ais_bench --models vllm_api_chat_temp --datasets gsm8k_gen_0_shot_cot_str_perf \
        --mode perf_viz --summarizer stable_stage --work-dir "$out" --reuse stable \
        2>&1 | tee "$out/stable/summary.log"
```
