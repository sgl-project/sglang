# FlashInfer MQA Throwaway TopK (SM100+) — Verification Results

Branch: `feat/sm100-mqa-throwaway-topk` (base `origin/main` `5c7b970d92`).

## Scope
- **SM100+ only** (`current_arch().is_sm_at_least(10)`). No `<sm100` code paths added.
- **ML5** (H=8, D=128, TopK=2048, FP8, page_size=64): native 8-head prefill (`FP8MQATopKWrapper(backend="primsts")`, gated to `num_rows * total_keys >= 1 << 24`) and eager paged decode/verify (`FP8PagedMQATopKWrapper(backend="primsts")`, `next_n` 1-8). Opt-in via `SGLANG_OPT_FLASHINFER_THROWAWAY_TOPK=1`.
- **DSv4.1** (H=32, D=128, TopK=512, MXFP4): ratio-2 full prefill and ratio-1 candidate publish/consume (`FP8MQATopKWrapper(backend="cutedsl", model_config="DS-V4.1-Flash")`). Paged decode stays on DeepGEMM (FlashInfer `FP8PagedMQATopKWrapper` supports FP8 only).

## SM103 GPU Verification & Microbenchmark
Hardware: `NVIDIA B300 SXM6 AC` (`SM103`).
FlashInfer source: `rosenrodt/flashinfer:primsts-mqa-throwaway-topk-opt` (stacked `#10769` + `#11187`).

### ML5 Prefill (job `8426`, H=8, D=128, TopK=2048, FP8, PrimsTS vs DeepGEMM H=32 padded)

| Q | N | Recall (first 16 rows vs FP32) | PrimsTS (ms) | DeepGEMM H=32 (ms) | Speedup | Routing after gate |
|---:|---:|---:|---:|---:|---:|---|
| 512 | 16384 | 1.000 | 0.4002 | 0.2235 | 0.559x | DeepGEMM (`< 1<<24`) |
| 2048 | 32768 | 1.000 | 0.4111 | 1.3818 | 3.361x | PrimsTS (`>= 1<<24`) |

### ML5 Paged Decode / Verify (job `8426`, H=8, D=128, TopK=2048, FP8, page=64, PrimsTS vs DeepGEMM H=32 padded)

| B | next_n | seq_len | Recall (req 0 vs FP32) | PrimsTS (ms) | DeepGEMM H=32 (ms) | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 16384 | 1.000 | 0.0315 | 0.1136 | 3.607x |
| 32 | 1 | 32768 | 1.000 | 0.0399 | 0.1121 | 2.810x |
| 8 | 4 | 16384 | 1.000 | 0.0336 | 0.0800 | 2.382x |

### DSv4.1 Prefill (job `8508`, H=32, D=128, TopK=512, MXFP4, CuTeDSL `DS-V4.1-Flash` vs DeepGEMM `fp8_fp4_mqa_logits` + `topk`)

| Q | N_keys | DeepGEMM FP4 + topk (ms) | FlashInfer ratio-2 full (ms) | Speedup (ratio-2 full) | FlashInfer ratio-1 publish (ms) | FlashInfer ratio-1 consume (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 8192 | 0.1490 | 0.0543 | 2.745x | 0.0471 | 0.0849 |
| 2048 | 32768 | 1.3496 | 0.0772 | 17.483x | 0.0538 | 0.1075 |

## CPU Checks
- `ruff format --check` + `ruff check --select F,E9` + `py_compile`: passed on all PR files.
- CPU unit tests (`test/registered/attention/test_flashinfer_throwaway_topk_cpu.py`): `8 passed in 10.13s`.
- Independent style-only (12 items) and correctness (8 findings) reviews completed and resolved.

## Pending
- Full AgentX fixed-work end-to-end A/B and KL/eval gates before switching `SGLANG_OPT_FLASHINFER_THROWAWAY_TOPK` from opt-in to default.
- Dependency: ML5 PrimsTS prefill/paged decode requires FlashInfer PRs `#10769` + `#11187` (DSv4.1 CuTeDSL prefill is already in FlashInfer 0.7.7/0.7.8 via `#10017`).
