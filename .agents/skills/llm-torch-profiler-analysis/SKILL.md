---
name: llm-torch-profiler-analysis
description: Capture or triage torch profiler trace.json(.gz) profiles for SGLang, vLLM, TensorRT-LLM, and TokenSpeed.
---

# Unified LLM Torch Profiler Analysis

## Overview

Capture and triage `torch.profiler` traces across `sglang`, `vllm`,
`TensorRT-LLM`, and `TokenSpeed`.

- Unified entrypoint: [scripts/analyze_llm_torch_profile.py](scripts/analyze_llm_torch_profile.py)
- Backwards-compatibility shim: [scripts/analyze_sglang_torch_profile.py](scripts/analyze_sglang_torch_profile.py)
- Markdown bundle helper: [scripts/render_triage_markdown_bundle.py](scripts/render_triage_markdown_bundle.py)

The single public workflow (`triage`) always prints three tables:
1. kernel table
2. overlap-opportunity table
3. fuse-pattern table

By default, all three tables render only rows at or above `1.0%` cumulative
GPU-time share unless the user requests a lower cutoff. Keep the fuse-pattern
table source-backed and deterministic (no fuzzy matching inside the table). If
exact matching is weak but a kernel cluster closely matches a known family,
append one short note after the tables tagged with exactly one of `high`,
`medium`, or `low`.

## Capability Matrix

| Capability | SGLang | vLLM | TensorRT-LLM | TokenSpeed |
| --- | --- | --- | --- | --- |
| Existing trace triage | yes | yes | yes | yes |
| Single-trace live capture | yes | yes (with `--profiler-config`) | requires profiler endpoints | yes (with `/start_profile`, `/stop_profile`) |
| Two-trace mapping+formal triage | yes | yes | yes | yes |
| Stage-separated live workload | yes | yes | yes (shared trace dir or per-stage runner) | yes (workload-separated HTTP capture) |
| `--profile-by-stage` capture | yes | no | no | no |
| `--profile-prefix` control | yes | usually ignored | usually ignored | yes (`profile_id`) |

## Diffusion Backend Gate

For diffusion profiling, analyze traces only from the native SGLang diffusion
backend. If the server log contains any of `Falling back to diffusers backend`,
`Using diffusers backend`, or `Loaded diffusers pipeline`, stop and resolve
backend selection before analyzing kernels.

## Quick SGLang E2E Live Capture

Use this recipe to launch an SGLang server, sanity-check accuracy, capture a
Chrome/Perfetto trace (`.trace.json.gz`), and clean up safely. Requires an
SGLang install, CUDA GPU(s), and `sgl-eval` in its own virtualenv (see
`.claude/rules/prefer-sgl-eval.md`).

```bash
# 1. Launch server (record PID for scoped cleanup)
export SGLANG_ADMIN_API_KEY=<admin_key>
CUDA_VISIBLE_DEVICES=<gpu_id> sglang serve \
  --model-path Qwen/Qwen3-8B --port 30000 &
SERVER_PID=$!

# 2. Wait for readiness
for _ in $(seq 1 120); do
  curl -sf http://127.0.0.1:30000/health >/dev/null && break
  sleep 5
done

# 3. Optional accuracy sanity check (abort profiling if score drops unexpectedly)
sgl-eval run gsm8k --base-url http://127.0.0.1:30000/v1 --num-examples 20

# 4. Capture trace (writes /tmp/<timestamp>/*-TP-*.trace.json.gz + server_args.json)
python3 -m sglang.test.send_one --host 127.0.0.1 --port 30000 --profile
# Optional: --profile-steps 10, --profile-by-stage, --profile-prefix <path>

# 5. Clean up only the server launched above
kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true
```

View emitted `.trace.json.gz` traces in Perfetto (`https://ui.perfetto.dev/`)
or `chrome://tracing`.

## Triage Flows

### Stage-Separated Live Capture Contract

By default, live capture separates prefill and decode rather than profiling one
mixed prompt:
- prefill: input length `4090`, output length `1`
- decode: input length `1`, output length `2048`
- warmup/active split: `10` warmup steps, `5` active steps (keep aligned across
  frameworks when comparing kernel tables)

Override when profiling a known workload distribution (e.g., p50/p95 bucket):

```bash
--profile-workload both|prefill|decode|legacy \
--warmup-steps 10 --num-steps 5 \
--prefill-input-len 4090 --prefill-output-len 1 \
--decode-input-len 1 --decode-output-len 2048
```

### 1. Single-trace triage from an existing trace or profile directory

```bash
python3 scripts/analyze_llm_torch_profile.py \
  --input /path/to/profile_dir_or_trace.json.gz
```

Prefer this by default. Single-trace overlap attribution is conservative and
indicates when a mapping/formal pair is needed.

### 2. Live capture and triage from SGLang

```bash
export SGLANG_ADMIN_API_KEY=<admin_key>
python3 scripts/analyze_llm_torch_profile.py \
  --framework sglang \
  --url http://127.0.0.1:30000 \
  --output-dir /path/to/sglang_profile_live \
  --num-steps 5 \
  --warmup-steps 10 \
  --profile-by-stage \
  --profile-workload both
```

The script calls `POST /start_profile` with `SGLANG_ADMIN_API_KEY` (must match
the server's `--admin-api-key` / `SGLANG_ADMIN_API_KEY`), writes
`server_args.json`, captures `prefill/` and `decode/` roots separately, and
waits for trace flush. Under `--profile-workload both|prefill|decode`, output
directories label the stage and internal `profile_by_stage` is disabled per
workload (use internal `--profile-by-stage` mainly for `legacy` or manual
captures). For PD-disaggregated serving, profile prefill and decode workers
separately.

For `vllm`, `TensorRT-LLM`, and `TokenSpeed` live-capture recipes, see
[references/external-frameworks.md](references/external-frameworks.md).

### 3. Two-trace triage (mapping + formal)

Use two traces when you need stronger overlap attribution and
`kernel -> cpu_op -> python scope` mapping (graph-off / lower-fusion mapping
trace plus graph-on formal trace):

```bash
# Existing directories
python3 scripts/analyze_llm_torch_profile.py \
  --mapping-input /path/to/graph_off_profile_dir \
  --formal-input /path/to/graph_on_profile_dir

# Running SGLang servers
python3 scripts/analyze_llm_torch_profile.py \
  --framework sglang \
  --mapping-url http://127.0.0.1:31025 \
  --formal-url http://127.0.0.1:31026 \
  --num-steps 5 \
  --profile-by-stage
```

## Workflow

1. Prefer one-rank traces over merged traces when both exist.
2. Read the triage output in order: kernel table, overlap-opportunity table,
   fuse-pattern table.
3. Before calling an optimization "new", check top rows against
   [references/fuse-overlap-catalog.md](references/fuse-overlap-catalog.md) and
   [references/overlap-catalog.md](references/overlap-catalog.md) (mainline
   rows first, then `PR-backed / in-flight`). Report in priority order:
   - existing fused/overlap path that should already apply
   - existing path that appears disabled, unsupported, or regressed
   - upstream pattern mainline elsewhere or open upstream
   - truly new opportunity only if no catalog entry fits
4. If exact matching is inconclusive, add one flat `high` / `medium` / `low`
   similarity note after the tables based on producer-consumer chain, source
   locations, CPU ops, TP context, and model structure (never edit the script
   table itself).

## References

- [references/external-frameworks.md](references/external-frameworks.md): vLLM, TensorRT-LLM, and TokenSpeed live capture
- [references/source-map.md](references/source-map.md): SGLang profiler entrypoints and trace-writing paths
- [references/heuristics.md](references/heuristics.md): overlap labels, dependency-risk interpretation, and limits
- [references/fuse-overlap-catalog.md](references/fuse-overlap-catalog.md): source-backed catalog of mainline and in-flight fuse/overlap patterns
- [references/overlap-catalog.md](references/overlap-catalog.md): overlap-only lookup across LLM, VLM, diffusion, disaggregation, HiSparse, and spec decoding
- [references/vllm-torch-compile-fusions.md](references/vllm-torch-compile-fusions.md): vLLM `torch.compile` fusion passes

## Output Contract

Return: trace or profile directory path, framework, model/server args (when
available), all three tables, optional `high`/`medium`/`low` similarity note,
one short summary of what dominates the run, and whether overlap analysis used
single-trace or mapping/formal two-trace triage.
