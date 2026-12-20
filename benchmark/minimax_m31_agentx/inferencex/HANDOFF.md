# MiniMax-M3.1-Flash SGLang MI355X — InferenceX PR Handoff

This directory contains the verified single-node MI355X (`gfx950`) AgentX recipe and
packaging built on `sgl-project/sglang` branch `m3.1-amd-agentX`.

## 1. What Is on `m3.1-amd-agentX`

- **SGLang runtime (`python/sglang/`)**: MiniMax-M3.1 Quark MXFP4 + native NVFP4 KV/index
  cache, 7-token DSpark block verification (`batch_sharded_verify`), `uniboost` scheduler,
  `--min-free-slots-delay`, `--prefill-delayer-mode coalesce`, pure DRAM `write_back`
  HiCache (`240 GB/rank = 960 GB/server`), and the lightweight op plugin contract
  (`sglang/kernels/plugin_kernels/amd/ops.py`: `register_op` / `find_op` / `require_op`).
- **FlyDSL op kernels (`sgl-project/sgl-amd-mono` branch `feat/ops-minimax-m31` @ `741332b0`)**:
  All MiniMax-M3.1 FlyDSL op kernels live under
  `sgl_amd_mono/ops/<family>/minimax_m31/<dtype>/<shape>/` (plus `ops/common/` and
  `ops/gemm/common/`), pinned in `python/pyproject_other.toml` (`monokernels_hip`) and
  registered lazily via the existing `sglang.srt.plugins` entry point (`sgl_amd_mono:register_specs`).
  Zero `sglang`, `aiter`, `amd_kernels`, Triton, Gluon, TLX, or TileLang imports in `ops/`.
  Highlights:
  - V25b `decode_score_v17` (4-wave `emit_store` removing `s_waitcnt(vmcnt=0)`, scalar
    `cur_ok` skip, `s_sleep(1)`), race-free 2-slot ping-pong fused decode score+top16.
  - V21b direct peer-slab `[M, 10240]` QKV GEMM + QKV-A2A (`qkv_peer_slab_n10240_k6144`,
    `pull_collectives_ranks4`) and deadlock-proof `slots4` (`nwg<=224` stagers-first).
  - Fused MXFP4 MoE (`m31_moe_fused_bm32.py` Compact-Pair + P=513), MALL-cached prefill
    MoE GEMM1, INT8-b32 SDMA reduce-scatter & AllReduce+Add-RMSNorm+MXFP8 quant, and
    `torch._C` (`RTLD_NOLOAD`) HIP runtime/IPC helpers.
- **Dockerfiles**:
  - `docker/rocm.Dockerfile`: standard upstream Dockerfile (automatically installs the
    `sgl-amd-mono` commit pinned in `python/pyproject_other.toml` on `gfx950*` — no custom
    `amd-kernels` clone/overlay needed).
  - `benchmark/minimax_m31_agentx/Dockerfile`: fast (~60 s) thin build on top of
    `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261205` installing `sgl-amd-mono@741332b0`.

## 2. Verified 1-Hour (3,600 s) MI355X Single-Node Results

Model: `amd/MiniMax-M3.1-Flash-Quark-MXFP4@f5eedd7748646371ac11d123f2aae0abd92be63c`
Dataset: `semianalysis_cc_traces_weka_062126`, TP4, DSpark `g=7` (`AL=4.04` synthetic),
`mem-fraction-static=0.89`, `hicache-size=240` (`write_back`, pure DRAM, 0 SSD).

| Override | Conc | `max-running-requests` | Total tok/s/GPU | p90 ITL (tok/s/u) | p50 ITL | p50 TTFT | Hit (Dev/Host/Miss) |
|---|---:|---:|---:|---:|---:|---:|---|
| `override_tp4_hicache_c104_interactive` | 104 | 32 (+ `coalesce`) | **126,001.83** | **8.295 ms (120.55)** | 6.447 ms | 8.80 s | 79.61% / 15.39% / 5.00% |
| `override_tp4_hicache_c104_peak` | 104 | 64 | **137,361.35** | **13.464 ms (74.27)** | 9.408 ms | 556.6 ms | 78.81% / 15.93% / 5.25% |

- `override_tp4_hicache_c104_interactive` clears the 100–150 tok/s/user target by
  **+12.4% vs vLLM** (`112,075` -> `126,002` tok/s/GPU) at faster interactivity
  (`8.295 ms` vs `9.08 ms`).
- Both runs completed 3,600 s with **0 server/HTTP errors** (14,034 and 15,010 reqs).

## 3. Step-by-Step: Build Image & Open PR to `SemiAnalysisAI/InferenceX`

### Step 1 — Build and publish the MI355X Docker image (get `@sha256:<digest>`)

**Option A (Official ROCm 10 CI build, ~3–3.5 h, publishes to Docker Hub):**
```bash
gh workflow run release-docker-amd-rocm10.yml -R sgl-project/sglang \
  --ref m3.1-amd-agentX \
  -f job_select=publish \
  -f gpu_arch=gfx950-rocm1000 \
  -f push=true
```
Then grab the published repo digest (`lmsysorg/sglang-rocm-nightly:v...-rocm10-mi35x-YYYYMMDD@sha256:<64-hex>`).

**Option B (Fast ~60 s thin build on any Docker-enabled host):**
```bash
git clone -b m3.1-amd-agentX https://github.com/sgl-project/sglang.git
cd sglang
docker build -f benchmark/minimax_m31_agentx/Dockerfile \
  -t <registry>/sglang-rocm:m31-flash-agentx-mi35x .
docker push <registry>/sglang-rocm:m31-flash-agentx-mi35x
docker inspect --format='{{index .RepoDigests 0}}' <registry>/sglang-rocm:m31-flash-agentx-mi35x
```

### Step 2 — Apply the 3 files in `SemiAnalysisAI/InferenceX`

Create a branch from `SemiAnalysisAI/InferenceX` `main` (e.g.
`kevin/minimaxm31flash-mi355x-sglang-agentx`):

1. **Recipe file** — copy verbatim:
   - Source (this repo): `benchmark/minimax_m31_agentx/inferencex/agentic.yaml`
   - Target (`InferenceX`): `inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/minimaxm31flash/sglang/mi355x-fp4-mtp/agentic.yaml`
   - Note: `KV_OFFLOAD_DRAM_SIZE: '960GB'` is already set on both `kv-offloading: dram`
     overrides (`240 GB/rank x 4 ranks`) as required by `infx/matrix/fingerprint.py`.
   - Note: Do **not** hardcode `SGLANG_SIMULATE_ACC_LEN`; InferenceX injects synthetic AL
     for throughput runs and real acceptance for eval runs.

2. **Master config** — replace the existing `minimaxm31flash-fp4-mi355x-sglang-agentic-dspark:`
   block in `inferencex-e2e/configs/amd-master.yaml` using
   `benchmark/minimax_m31_agentx/inferencex/amd-master.yaml`, replacing
   `image:` with your published `<repo>:<tag>@sha256:<64-hex>` digest.

3. **Perf changelog** — append an entry to `inferencex-e2e/perf-changelog.yaml`
   (required by `infx/workflows/validate_perf_changelog.py`):
   ```yaml
   - config-keys:
       - minimaxm31flash-fp4-mi355x-sglang-agentic-dspark
     description:
       - "Switch to amd/MiniMax-M3.1-Flash-Quark-MXFP4 with native NVFP4 KV + index cache, 7-token DSpark, and FlyDSL/AKR V21b/V25b fused kernels on sglang m3.1-amd-agentX."
       - "Add pure DRAM write_back HiCache (240 GB/rank = 960 GB/server) TP4 cells at C=104: interactive (max-running-requests=32, prefill-delayer coalesce) and peak (max-running-requests=64), verified on 3600s MI355X AgentX runs (126.0K tok/s/GPU @ 8.30 ms p90 ITL; 137.4K tok/s/GPU @ 13.46 ms p90 ITL)."
     pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/XXX
   ```
   *(Update `XXX` to the actual PR number after opening the PR — `validate_perf_changelog.py`
   allows `XXX` initially and checks the canonical PR URL before merge.)*

### Step 3 — Validate locally & open the PR

From `InferenceX/inferencex-e2e/`:
```bash
uv run python -c "from infx.matrix.validation import load_config_files; load_config_files(['configs/amd-master.yaml'], validate=True); print('OK')"
uv run python -m infx.workflows.validate_perf_changelog --base origin/main --head HEAD
```
Note: If `cluster:mi355x-amds` caps 4-GPU slice host memory below ~1,150 GB on the
InferenceX runner, either ensure the runner allocates >=1.3 TB host RAM for `hicache-size: 240`
(our verified MI355X runs allocated `1539698M`) or lower `hicache-size` to `180` (`KV_OFFLOAD_DRAM_SIZE: '720GB'`).

When opening the PR via `gh pr create -R SemiAnalysisAI/InferenceX`, include the
`## Checklist` section from the PR template with all unconditional items checked
(`infx/workflows/pr_checklist.py` enforces this in CI).
