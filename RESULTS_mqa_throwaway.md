# FlashInfer MQA Throwaway TopK (SM100+) — Verification Status

Branch: `feat/sm100-mqa-throwaway-topk` (base `origin/main` `5c7b970d92`).

## Scope
- **SM100+ only** (`current_arch().is_sm_at_least(10)`). No `<sm100` code paths added.
- **ML5** (H=8, D=128, TopK=2048, FP8, page_size=64): native 8-head prefill (`FP8MQATopKWrapper(backend="primsts")`) and eager paged decode/verify (`FP8PagedMQATopKWrapper(backend="primsts")`, `next_n` 1-8). Opt-in via `SGLANG_OPT_FLASHINFER_THROWAWAY_TOPK=1`.
- **DSv4.1** (H=32, D=128, TopK=512, MXFP4): ratio-2 full prefill and ratio-1 candidate publish/consume (`FP8MQATopKWrapper(backend="cutedsl", model_config="DS-V4.1-Flash")`). Paged decode stays on DeepGEMM (FlashInfer `FP8PagedMQATopKWrapper` supports FP8 only).

## Completed Checks
- `ruff format` + `ruff check --select F,E9`: passed on all 7 PR files.
- `py_compile`: passed on all 7 PR files.
- CPU unit tests (`test/registered/attention/test_flashinfer_throwaway_topk_cpu.py`): `8 passed in 10.83s`.
  - Pre-SM100 refusal and constructor errors.
  - SM100+ env gate.
  - ML5 `can_prefill` / `can_paged_decode` contracts (heads, top-k, page size, limits).
  - ML5 prefill chunking (`> 8192` rows) and 32-row alignment padding.
  - DSv4.1 contract validation, power-of-2 K bucketing, and `qo_indptr`/`kv_indptr`.
  - `_ThrowawayPrefillCandidates.tail()` row indexing.
  - `_pad_heads_for_deepgemm` and `_pack_page_slots`.
- Independent style-only and correctness reviews completed; all 12 style items and 8 correctness findings resolved.

## Pending GPU Evidence
- SM100 GPU test + microbenchmark job `8426` (`gjob-8426-mqa-throwaway-sm100`, script `/home/brayden/work/ab-mqa-throwaway/test_and_bench_mqa_throwaway.py`) is queued on the shared B300 box.
- Covers ML5 prefill & paged decode/verify recall vs FP32 oracle and latency vs DeepGEMM (H=32 padded), plus DSv4.1 ratio-2 full and ratio-1 publish/consume.
- Full AgentX fixed-work A/B and KL/eval gates remain pending after job `8426`.
