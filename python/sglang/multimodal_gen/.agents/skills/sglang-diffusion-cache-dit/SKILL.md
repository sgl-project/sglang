---
name: sglang-diffusion-cache-dit
description: Upgrade or integrate cache-dit (DBCache, DMD, TaylorSeer, SVDQuant) and run CLI/PSNR validation in sglang.multimodal_gen.
user-invocable: true
---

# SGLang Diffusion x Cache-DiT Integration

Path placeholders: `<sglang_dir>` = sglang repo root, `<cache_dit_dir>` = local cache-dit repo (`git clone https://github.com/vipshop/cache-dit` if absent), `<flux_model_dir>` = actual DiT weights under test (ask the user if unspecified; FLUX.1-dev is only the reference run), `<cuda_home>` = CUDA toolkit root (`/usr/local/cuda`), `<gpu_id>` = free GPU index.

## GATE CHECK (confirm before starting)

1. **Dedicated isolated env**: run all pip/source builds, tests, and CLI runs in a dedicated env (e.g. `conda activate sgl`), isolated from `cache-dit`/`ffpa` dev envs. Create one if absent; never reuse or pollute other envs.
2. **GPU allocation**: pin `CUDA_VISIBLE_DEVICES=<gpu_id>` on allocated GPUs only.
3. **Artifact directory**: write test outputs under `<sglang_dir>/.tmp/{task}/` (gitignored; never in repo root).
4. **Verify CLI args once**: `sglang generate --help | grep -- <arg>` (`--warmup` is gone; use `--warmup-mode {off,request,server} --warmup-steps N`).
5. **Plan-time alignment** (ask the user before running if unknown): model name + weights path, resolution/steps/prompt/seed, and whether `<cache_dit_dir>` exists for YAML configs.

**Hard rules:**
- Conflict resolution: keep the target branch's refactored knob system (Section 2); re-inject upstream direct-write PR logic into the new pattern instead of reverting the refactor.
- After touching cache modules, run **all** `python/sglang/multimodal_gen/test/unit/test_cache_dit*.py` files via glob.

## 1. Integration map (4 files on the sglang side)

| File | Responsibility |
|---|---|
| `python/pyproject.toml` | `cache-dit==x.y.z` version pin in the diffusion extra |
| `python/sglang/multimodal_gen/envs.py` | typed env vars, lazy primary getters, `_register_secondary` |
| `python/sglang/multimodal_gen/runtime/cache/cache_dit_integration.py` | `CacheDitConfig`, single/dual-transformer enable, custom `BlockAdapter`, per-request knob validation, calibrator construction |
| `python/sglang/multimodal_gen/runtime/pipelines_core/stages/denoising.py` | `_build_cache_dit_config()` + `_cache_dit_knob()` -- single injection point for new cache knobs |

Data flow: `env (with secondary fallback) -> knob (request > env) -> CacheDitConfig -> mutual-exclusion guard -> cache-dit Config (DBCacheConfig / DMDCalibratorConfig / TaylorSeerCalibratorConfig)`.

- Knob priority: request override (`sampling_params.cache_dit_params`) > env; secondary knob inherits request-level primary -> `SGLANG_CACHE_DIT_SECONDARY_*` -> primary env default.
- Updating `_build_cache_dit_config` covers primary/secondary sites, dual-transformer models reusing primary config (`_cache_dit_secondary_uses_primary_config()`), and `minimax_h3` (calls `super()`).
- Calibrator is a single slot: DMD and TaylorSeer are mutually exclusive; `_assert_calibrator_exclusive(config, label)` guards both enable entry points (`ValueError` if both set).

## 2. Six steps to add a cache knob (DMD example)

1. Annotate both names in `envs.py` (`SGLANG_CACHE_DIT_DMD: bool`, `SGLANG_CACHE_DIT_SECONDARY_DMD: bool`).
2. Register the primary getter with its default, then append `(suffix, type)` (e.g. `("DMD", bool)`) to `_register_secondary`.
3. Add the field (with docstring + default) to `CacheDitConfig` in `cache_dit_integration.py`.
4. Add the key to `CACHE_DIT_REQUEST_KNOB_KEYS` (joins validation sets and `cache_dit_overrides_key` remount detection).
5. Append `enable_dmd=knob("enable_dmd", envs.SGLANG_CACHE_DIT_DMD, envs.SGLANG_CACHE_DIT_SECONDARY_DMD, secondary=secondary)` inside `_build_cache_dit_config` in `denoising.py`.
6. Construct the cache-dit Config in `enable_cache_on_transformer` and `enable_cache_on_dual_transformer` and keep log format placeholders aligned.

Conflict forecast when porting upstream PRs: `denoising.py` always conflicts -> apply only step 5; `cache_dit_integration.py` conflicts near knob sets -> keep target branch's `frozenset` and append new keys.

## 3. Environment setup

```bash
conda create -n sgl python=3.12 && conda activate sgl
cd <sglang_dir> && pip install -e "python[diffusion]" --no-build-isolation
pip show sglang cache-dit

# Pure Python (no SVDQuant):
pip install cache-dit==<ver>            # or cache-dit-cu13==<ver> --no-deps
# SVDQuant (PTQ nvfp4) source build if PyPI wheel has torch ABI mismatch (undefined materialize_cow_storage):
cd <cache_dit_dir> && export CUDA_HOME=<cuda_home> && pip install setuptools-scm
CACHE_DIT_BUILD_SVDQUANT=1 pip install ".[quantization]" --no-build-isolation
python -c "from cache_dit.quantization.svdquant import svdq_is_available, svdq_get_load_error as e; print(svdq_is_available(), e())"
```

- Stale `flashinfer-cubin` version mismatch blocking imports -> `pip uninstall flashinfer-cubin`.
- Dedicated env may lack pytest -> run `python <test_file.py>` directly (`unittest.main()`).
- `test_cache_dit_integration.py` stubs `cache_dit`: after changing top-level imports in `cache_dit_integration.py`, sync `_install_cache_dit_stub()`.

## 4. CLI test matrix and failure diagnosis

Full driver script (`run_matrix.sh`), single-case commands, log greps, perf extraction, PSNR/SSIM scripts, and FLUX.1-dev baselines live in [references/cli-test-matrix.md](references/cli-test-matrix.md).

| # | backend | feature | driven by |
|---|---|---|---|
| 1-3 | SGLD (default) | baseline / DBCache / +DMD | env: `SGLANG_CACHE_DIT_ENABLED=true` (+`SGLANG_CACHE_DIT_DMD=true`) |
| 4-6 | diffusers | baseline / DBCache / +DMD | yaml: `cache.yaml` / `cache_dmd.yaml` (`<cache_dit_dir>/examples/configs/`) |
| 7-9 | diffusers | SVDQ nvfp4 / +compile / +compile+DBCache+DMD | yaml: `blackwell/quantize_svdq.yaml` / `blackwell/cache_dmd_svdq.yaml` + `--enable-torch-compile` |

Execution rules:
- Guard each case with `timeout 1800..3600`, redirect to `logs/{name}.log`, record `PASS/FAIL` (exit code 0 AND PNG exists) in `summary.log`, do not abort remaining cases on failure, and re-run only failed segments after a shared fix.
- Run the matrix in the background, perform a single one-shot health check after 45-60s (`tail -3` + `nvidia-smi`), then wait for completion (never poll). Save long Python checks as `.py` files instead of `python -c`.
- **Failure diagnosis order**: (1) inspect `summary.log` + output files (ignore multiprocess shutdown noise like `EOFError`/`forcing` in log tail); (2) `grep -iE 'error|assert|exception|raise' logs/{case}.log | head` for the first traceback; (3) run package diagnostics (`svdq_is_available()`/`svdq_get_load_error()`).

## 5. Precision verification and wrap-up

- **Hard log evidence first**: confirm `Enabling cache-dit ...`, `[Cache-DiT] Collected Context Config: ...`, `[Cache-DiT] Match Blocks: ...`, and `[Cache-DiT] SVDQuant Type: svdq_nvfp4_r128_dq` before reading metrics.
- **Both PSNR and SSIM are mandatory** (`cache-dit-metrics psnr ssim`): visually inspect 2-3 key PNGs first; PSNR alone misses structural corruption (garbled images can show `PSNR > 20 dB` while `SSIM < 0.5`). See [references/cli-test-matrix.md](references/cli-test-matrix.md) for reference baselines.
- **Wrap-up**: write PR commit message (`[Diffusion] Cache-DiT x.y.z: ...` + per-file changes + validation data) to `.tmp/{task}/commit_msg.txt`; preserve upstream commit attribution on version bumps/cherry-picks; do not push without review.

## 6. Pitfall quick reference

| pitfall | symptom | fix |
|---|---|---|
| cache-dit wheel ABI mismatch | `undefined symbol` (`materialize_cow_storage`), `svdq_is_available()=False` | source build (Section 3) with `CUDA_HOME` + `setuptools-scm` |
| stale `flashinfer-cubin` | import `RuntimeError`: version mismatch | `pip uninstall flashinfer-cubin` |
| stub tests out of sync | `test_cache_dit_integration` 9/9 `ImportError` | add new top-level symbols to `_install_cache_dit_stub()` |
| CLI arg drift | `ambiguous option: --warmup` | verify via `--help`; use `--warmup-mode request --warmup-steps N` |
| running one test file | missed regressions | glob all `test_cache_dit*.py` |
| shutdown noise in tail | `forcing`/`EOFError` at end of log | check `summary.log` + PNG first; grep first traceback |
| no pytest installed | `No module named pytest` | run `python <test>.py` directly |

## References

- [references/cli-test-matrix.md](references/cli-test-matrix.md) -- full `run_matrix.sh`, single-case CLI commands, PSNR/SSIM scripts, and FLUX.1-dev baselines.
- [references/block_adapter.md](references/block_adapter.md) -- custom `BlockAdapter` I/O contracts, `ForwardPattern`, and interception pitfalls (read before editing adapters in `cache_dit_integration.py`).
- Unit tests: `python/sglang/multimodal_gen/test/unit/test_cache_dit_integration.py`, `python/sglang/multimodal_gen/test/unit/test_cache_dit_per_request.py`.
- Docs: `docs/docs/sglang-diffusion/cache_dit.mdx`, `docs/docs/sglang-diffusion/caching-acceleration.mdx`, and `<cache_dit_dir>/.github/skills/cache-dit-model-integration/references/testing.md`.
