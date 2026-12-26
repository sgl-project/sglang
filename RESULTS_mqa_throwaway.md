# FlashInfer MQA Throwaway TopK (SM100+) — Verification Results

Branch: `feat/sm100-mqa-throwaway-topk` (base `origin/main` `5c7b970d92`).

## Scope
- **SM100+ only** (`current_arch().is_sm_at_least(10)`). No `<sm100` code paths added.
- **ML5** (H=8, D=128, TopK=2048, FP8, page_size=64): native 8-head prefill (`FP8MQATopKWrapper(backend="primsts")`) and eager paged decode/verify (`FP8PagedMQATopKWrapper(backend="primsts")`, `next_n` 1-8). Opt-in via `SGLANG_OPT_FLASHINFER_THROWAWAY_TOPK=1`.
- **DSv4.1** (H=32, D=128, TopK=512, MXFP4): ratio-2 full prefill and ratio-1 candidate publish/consume (`FP8MQATopKWrapper(backend="cutedsl", model_config="DS-V4.1-Flash")`). Paged decode stays on DeepGEMM (FlashInfer `FP8PagedMQATopKWrapper` supports FP8 only).

## SM103 GPU Verification & Microbenchmark (job `8426`)
Hardware: `NVIDIA B300 SXM6 AC` (`SM103`). Script: `/home/brayden/work/ab-mqa-throwaway/test_and_bench_mqa_throwaway.py`. Output: `/home/brayden/work/ab-mqa-throwaway/results.json`.

FlashInfer source: `rosenrodt/flashinfer:primsts-mqa-throwaway-topk-opt` (stacked `#10769` + `#11187`).

### ML5 Prefill (H=8, D=128, TopK=2048, FP8, PrimsTS vs DeepGEMM H=32 padded)

| Q | N | Recall (first 16 rows vs FP32) | PrimsTS (ms) | DeepGEMM H=32 (ms) | Speedup |
|---:|---:|---:|---:|---:|---:|
| 512 | 16384 | 1.000 | 0.4002 | 0.2235 | 0.559x |
| 2048 | 32768 | 1.000 | 0.4111 | 1.3818 | 3.361x |

### ML5 Paged Decode / Verify (H=8, D=128, TopK=2048, FP8, page=64, PrimsTS vs DeepGEMM H=32 padded)

| B | next_n | seq_len | Recall (req 0 vs FP32) | PrimsTS (ms) | DeepGEMM H=32 (ms) | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 16384 | 1.000 | 0.0315 | 0.1136 | 3.607x |
| 32 | 1 | 32768 | 1.000 | 0.0399 | 0.1121 | 2.810x |
| 8 | 4 | 16384 | 1.000 | 0.0336 | 0.0800 | 2.382x |

### DSv4.1 Prefill (H=32, D=128, TopK=512, MXFP4, CuTeDSL `DS-V4.1-Flash`)

| Mode | Q | N_keys | Time (ms) |
|---|---:|---:|---:|
| ratio2_full | 512 | 8192 | 0.0519 |
| ratio1_publish | 512 | 8192 | 0.0464 |
| ratio1_consume | 512 | 8192 | 0.0781 |

## CPU Checks
- `ruff format` + `ruff check --select F,E9`: passed on all 7 PR files.
- `py_compile`: passed on all 7 PR files.
- CPU unit tests (`test/registered/attention/test_flashinfer_throwaway_topk_cpu.py`): `8 passed in 10.83s`.
- Independent style-only and correctness reviews completed; all 12 style items and 8 correctness findings resolved.

## Pending
- DSv4.1 matched DeepGEMM `fp8_fp4_mqa_logits` + top-k baseline row is queued on SM103 (`/home/brayden/work/ab-mqa-throwaway/bench_dsv41_baseline.py`).
- Full AgentX fixed-work end-to-end A/B and KL/eval gates.

## Notes
- ML5 prefill now gates `num_rows * total_keys >= 1 << 24` (`_PRIMSTS_MIN_PREFILL_WORK`) so small shapes like `(Q=512, N=16384)` stay on DeepGEMM (`0.2235 ms` vs `0.4002 ms`) while larger shapes like `(Q=2048, N=32768)` use PrimsTS (`3.361x`).
