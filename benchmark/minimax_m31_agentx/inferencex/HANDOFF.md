# MiniMax-M3.1-Flash SGLang MI355X — InferenceX PR Handoff

This directory contains the MI355X (`gfx950`) AgentX single-node TP4 (6 points) and 2-node
1P2D (3 points: `C160 / C200 / C240`) recipes for `SemiAnalysisAI/InferenceX`.

## 1. Frozen Clean Image Build vs Working Recipe Branch

- **Clean image build (frozen for InferenceX sweep)**:
  - `sgl-project/sglang` branch `codex/m31-v45-cleanup` (`4621f79b`)
  - `sgl-project/sgl-amd-mono` branch `codex/m31-v45-cleanup` (`6fe9b998`)
  - Verified built image digest prefix: `d79670a9` (passed MI350X TP4 A/B smoke + local InferenceX schema checks).
  - Dead `akr_overlay/` removed and obsolete `M31_*`/`AKR_*` experiment env vars deleted with V45 fast-path defaults baked in (zero `M31_*`/`AKR_*` env boilerplate required).
- **Latest recipes**:
  - `sgl-project/sglang` branch `m3.1-amd-agentX` under `benchmark/minimax_m31_agentx/inferencex/` (`agentic.yaml`, `disagg-1p2d.yaml`, `amd-master.yaml`, `HANDOFF.md`).

## 2. Single-Node TP4 Curve (`agentic.yaml`, Pure DRAM, 6 Points)

Model: `amd/MiniMax-M3.1-Flash-Quark-MXFP4@f5eedd7748646371ac11d123f2aae0abd92be63c`
Dataset: `semianalysis_cc_traces_weka_062126`, TP4, DSpark `g=7` (`AL=4.04` synthetic),
`mem-fraction-static=0.89`, `hicache-write-policy=write_back`, pure DRAM (0 SSD).

| Override | Job | Conc | `mr` | HiCache | Total tok/s/GPU | p90 ITL (tok/s/u) | Status / Points Beaten (+10%+) |
|---|---|---:|---:|---:|---:|---:|---|
| `override_tp4_c16_lowc` | `#2003906` | 16 | 1 | 128 GB/r | **22,936.57** | **1.473 ms (678.76)** | LOCKED — ATOM C1/4/8 & vLLM C1/2/4/8 (all 7 points) |
| `override_tp4_c44_mr4` | `#2004012` | 44 | 4 | 350 GB/r | **47,941.38** | **2.495 ms (400.77)** | LOCKED — ATOM C16 (+63.4%) & vLLM C56 4P+8D (+26.9%) |
| `override_tp4_c68_mr7` | `#2004313` | 68 | 7 | 350 GB/r | *certifying* (`#2004209` `mfs=3`: 58,501) | *certifying* (`3.227 ms` @ `mfs=3`) | ACTIVE — targets vLLM C80 4P+8D (`>=55,527 @ <=3.140 ms`) |
| `override_tp4_c46_mr8` | `#2003959` | 46 | 8 | 240 GB/r | **73,534.55** | **3.793 ms (263.65)** | LOCKED — vLLM C32 (+15.7%, -0.387 ms ITL) |
| `override_tp4_c104_interactive` | `#2002697` | 104 | 32 | 240 GB/r | **126,001.83** | **8.295 ms (120.55)** | LOCKED — vLLM C64 Goal 1 (+12.4%, -0.785 ms ITL) |
| `override_tp4_c112_peak` | `#2003919` | 112 | 60 | 350 GB/r | **149,961.30** | **10.911 ms (91.65)** | LOCKED — vLLM C96 6 TB SSD Goal 2 (+10.8%, -1.80 ms ITL) |

## 3. 2-Node 12-GPU 1P2D Curve (`disagg-1p2d.yaml`, Pure DRAM, `C160 / C200 / C240`)

Configured natively for InferenceX `cluster:mi355x-amds` (3 TiB DRAM/node, `rdma0..rdma7`,
`raise-memlock-soft-limit.sh`, `lmsysorg/sgl-model-gateway:v0.3.2`):

- **Topology**: 1× TP4 Prefill (`mem-fraction-static=0.80`, `mr=48`, `hicache-size=96`, `write_through`,
  `hicache-host-memory-mode=cache`) on Node 0 (GPUs 0–3) + 2× TP4 Decode (`mem-fraction-static=0.85`,
  `extra-slots=4`, `MC_MAX_MR_SIZE=1 GiB`) on Node 1 (GPUs 0–3 & 4–7).
- **Unified 2-Node Mooncake Store L3 (`services:`, pure DRAM, zero NVMe mount dependency)**:
  - 4 sharded `mooncake_master` services on `prefill` (`head_ip:26051..26054`).
  - 4 Prefill owners (`rdma0..3`, `240 GiB` each = `960 GiB` / `1,031 GB`; + `384 GB` L2 HiCache = `1,415 GB <= 1.5 TB`).
  - 4 Decode owners (`rdma0..3`, `500 GiB` each = `2,000 GiB` / `2,147 GB <= 3.0 TB`).
  - Total offloaded KV: **`3,318 GiB` (`3,562 GB`) pure HOT RDMA DRAM**.
- **Overrides (targeting ATOM 1P2D C160 / C200 / C240)**:
  - `override_1p2d_c160_dmr24` (`conc-list: [160]`, Decode `mr=24`)
  - `override_1p2d_c200_dmr30` (`conc-list: [200]`, Decode `mr=30`)
  - `override_1p2d_c240_dmr36` (`conc-list: [240]`, Decode `mr=36`)
- Note: DO MI355X `7.2.3` L2-cache cert `#2004329` is running in parallel; any further 1P2D tuning
  (e.g., decode `mr` or prefetch sliding window) can be pushed as a follow-up recipe update.

## 4. Apply Recipes in `SemiAnalysisAI/InferenceX`

1. Single-node TP4 recipe: copy `benchmark/minimax_m31_agentx/inferencex/agentic.yaml` ->
   `inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/minimaxm31flash/sglang/mi355x-fp4-mtp/agentic.yaml`.
2. Multi-node 1P2D recipe: copy `benchmark/minimax_m31_agentx/inferencex/disagg-1p2d.yaml` ->
   `inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/minimaxm31flash/sglang/mi355x-fp4/agentx/disagg-1p2d-mcstore.yaml`.
3. Master config: apply both blocks from `benchmark/minimax_m31_agentx/inferencex/amd-master.yaml`
   into `inferencex-e2e/configs/amd-master.yaml`, filling in the published `@sha256:<64-hex>`
   digest (from `codex/m31-v45-cleanup` build `d79670a9`) and the image's exact
   `mooncake-transfer-engine` version.
4. Validate locally with `load_config_files`, `srtctl dry-run` (all 6 TP4 + 3 1P2D variants),
   and `validate_perf_changelog`, then launch the sweep when ready.
