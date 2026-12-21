# MiniMax-M3.1-Flash SGLang MI355X — InferenceX PR Handoff

This directory contains the verified MI355X (`gfx950`) AgentX single-node TP4 and 2-node 1P2D
recipes and packaging built on `sgl-project/sglang` branch `m3.1-amd-agentX` and
`sgl-project/sgl-amd-mono` branch `feat/ops-minimax-m31`.

## 1. What Is on `m3.1-amd-agentX` + `feat/ops-minimax-m31`

- **SGLang runtime (`python/sglang/`)**:
  - MiniMax-M3.1 Quark MXFP4 + native NVFP4 KV/index cache, 7-token DSpark block verification
    (`batch_sharded_verify`), `uniboost` scheduler, `--min-free-slots-delay`,
    `--prefill-delayer-mode coalesce`, pure DRAM `write_back` HiCache (`128–350 GB/rank`),
    per-rank Mooncake Store master shards + 2 MB THP host buffers on ROCm RDMA (`eb49e6bd`),
    and the lightweight op plugin contract (`sglang/kernels/plugin_kernels/amd/ops.py`).
  - Cleaned runtime: dead `akr_overlay/` removed and obsolete `M31_*`/`AKR_*` experiment env
    vars deleted with V45 fast-path defaults baked in (zero `M31_*`/`AKR_*` env boilerplate
    needed to run the fastest path).
- **FlyDSL op kernels (`sgl-project/sgl-amd-mono`, `feat/ops-minimax-m31`, V45)**:
  - All MiniMax-M3.1 FlyDSL op kernels live under
    `sgl_amd_mono/ops/<family>/minimax_m31/<dtype>/<shape>/`, pinned in
    `python/pyproject_other.toml` (`monokernels_hip`) and registered through the standard
    `sglang.srt.plugins` entry point (`sgl_amd_mono:register_specs`).
  - V28 → V45 highlights: zero-L2-flush SYS `pull_unpack` + fused-wait `sum4`, workgroup
    acquire fences, half-K W2/S2 prefetch overlap, non-RMW ready loads, hot-expert MALL
    `w4_cm=0`, sparse dead-page drop, V43-A2 local replicated shared expert + side-stream
    overlap (`-6.4 ms` @ 4K, `-15+ ms` @ 8K), V45 fused MoE XCD-spread + `sh_kw=2/4` +
    `tn2=512` (`BS=2..96`, `-0.3..-1.4 ms/step`) & `BS=3..4` split4 indexer.
- **Dockerfiles**:
  - `docker/rocm.Dockerfile`: standard upstream Dockerfile (automatically installs the
    `sgl-amd-mono` commit pinned in `python/pyproject_other.toml` on `gfx950*`).
  - `benchmark/minimax_m31_agentx/Dockerfile`: fast (~60 s) thin build on top of
    `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261205` installing the pinned `sgl-amd-mono`.

## 2. Verified 1-Hour (3,600 s) MI355X Single-Node TP4 Results (Pure DRAM)

Model: `amd/MiniMax-M3.1-Flash-Quark-MXFP4@f5eedd7748646371ac11d123f2aae0abd92be63c`
Dataset: `semianalysis_cc_traces_weka_062126`, TP4, DSpark `g=7` (`AL=4.04` synthetic),
`mem-fraction-static=0.89`, `hicache-write-policy=write_back`, pure DRAM (0 SSD).

| Override | Job | Conc | `mr` | HiCache | Total tok/s/GPU | p90 ITL (tok/s/u) | p50 ITL | Competitor Points Beaten (+10%+) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `override_tp4_c16_lowc` | `#2003906` | 16 | 1 | 128 GB/r | **22,936.57** | **1.473 ms (678.76)** | 1.420 ms | ATOM C1/C4/C8 & vLLM C1/C2/C4/C8 (all 7 points!) |
| `override_tp4_c44_mr4` | `#2004012` | 44 | 4 | 350 GB/r | **47,941.38** | **2.495 ms (400.77)** | 2.251 ms | ATOM C16 (+63.4%) & vLLM C56 4P+8D (+26.9%) on 4 GPUs |
| `override_tp4_c46_mr8` | `#2003959` | 46 | 8 | 240 GB/r | **73,534.55** | **3.793 ms (263.65)** | 3.171 ms | vLLM C32 (+15.7%, -0.387 ms ITL) |
| `override_tp4_c104_interactive` | `#2002697` | 104 | 32 | 240 GB/r | **126,001.83** | **8.295 ms (120.55)** | 6.447 ms | vLLM C64 Goal 1 (+12.4%, -0.785 ms ITL) |
| `override_tp4_c112_peak` | `#2003919` | 112 | 60 | 350 GB/r | **149,961.30** | **10.911 ms (91.65)** | 8.232 ms | vLLM C96 6 TB SSD Goal 2 (+10.8%, -1.80 ms ITL) in pure DRAM |

## 3. 2-Node 12-GPU 1P2D + Mooncake DRAM+NVMe SSD Recipe (`disagg-1p2d.yaml`)

- Placement: Node 0 GPUs 0–3 = TP4 Prefill (`mem=0.52, hc=96 buffer_only write_through`) + `sglang-router`; Node 1 GPUs 0–3 & 4–7 = 2× TP4 Decode (`mem=0.58, mr=32, MC_MAX_MR_SIZE=256 MiB`).
- Unified 2-node Mooncake Store L3 (`services:`): 4 sharded `mooncake_master` instances (`26051..26054`, `--enable_offload=true --offload_on_evict=true --promotion_on_hit=true --promotion_admission_threshold=1 --promotion_max_per_heartbeat=256 --eviction_high_watermark_ratio=0.85 --eviction_ratio=0.05 --default_kv_lease_ttl=5000`) + 8 RDMA/NVMe `mooncake_client` owners (1 per `ionic_0..3` per node, `176 GiB` DRAM + `1.5 TiB` local NVMe each = `1,408 GiB` HOT RDMA DRAM + `12.0 TiB` COLD NVMe SSD; `BUCKET_KEYS_LIMIT=256` + `64 MiB` buckets stays below Linux `pwritev` `IOV_MAX=1024`; `1 GiB` Node 0 / `256 MiB` Node 1 offload RPC read buffer avoids both `BUFFER_OVERFLOW` and Pensando `ionic` MTT exhaustion).

## 4. Build Image & Open PR to `SemiAnalysisAI/InferenceX`

### Step 1 — Build and publish the MI355X Docker image (get `@sha256:<digest>`)

**Option A (Official ROCm 10 CI build):**
```bash
gh workflow run release-docker-amd-rocm10.yml -R sgl-project/sglang \
  --ref m3.1-amd-agentX \
  -f job_select=publish \
  -f gpu_arch=gfx950-rocm1000 \
  -f push=true
```

**Option B (Fast ~60 s thin build):**
```bash
git clone -b m3.1-amd-agentX https://github.com/sgl-project/sglang.git
cd sglang
docker build -f benchmark/minimax_m31_agentx/Dockerfile \
  -t <registry>/sglang-rocm:m31-flash-agentx-mi35x .
docker push <registry>/sglang-rocm:m31-flash-agentx-mi35x
docker inspect --format='{{index .RepoDigests 0}}' <registry>/sglang-rocm:m31-flash-agentx-mi35x
```

### Step 2 — Apply recipes in `SemiAnalysisAI/InferenceX`

1. Single-node TP4 recipe: copy `benchmark/minimax_m31_agentx/inferencex/agentic.yaml` ->
   `inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/minimaxm31flash/sglang/mi355x-fp4-mtp/agentic.yaml`.
2. Multi-node 1P2D recipe: copy `benchmark/minimax_m31_agentx/inferencex/disagg-1p2d.yaml` ->
   `inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/minimaxm31flash/sglang/mi355x-fp4/agentx/disagg-1p2d-mcstore.yaml`.
3. Master config: apply `benchmark/minimax_m31_agentx/inferencex/amd-master.yaml` blocks into
   `inferencex-e2e/configs/amd-master.yaml`, substituting the published `<repo>:<tag>@sha256:<64-hex>` digest.
4. Append a `perf-changelog.yaml` entry and validate with `load_config_files` and `validate_perf_changelog`.
