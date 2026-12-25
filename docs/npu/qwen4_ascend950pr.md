# Qwen4-35B-A3B Optimization Guide for Ascend 950PR (128 GB HBM, arch35)

## Hardware Profile (`openlibing-DevEnv-009122`)
- **NPU**: Ascend 950PR (`Ascend950PR_9579`, `dav-c310`, `arch35`, 128 GB HBM, CANN 9.2.2, compiled `sgl_kernel_npu` AscendC/CCE + TileLang 3-in-1 GDN)
- **Host**: x86_64 AMD EPYC 9575F, PCIe Gen5 x16 (container cgroup `memory.max = 32.0 GiB`)
- **Measured Real PCIe Gen5 DMA Bandwidth (`Ascend950PR_9579`)**:
  - **Pinned Host -> HBM DMA**: **`52.75 GB/s`** (1× 6 MB expert = `124.3 µs`, 4 experts = `446.9 µs`, 8 experts = `889.6 µs`, 16 experts = `1.78 ms`)
  - **Pageable Host -> HBM**: `9.53 GB/s` (**5.5× speedup** via Pinned Staging / Pinned Arena)

## Key Features
1. **ACLGraph-Friendly DDR->HBM Tiered Expert Cache & 2-Hop Lookahead Prefetch** (`npu_expert_cache.py`, `qwen4_exp.py`, `runner_backend/utils.py`, `breakable_cuda_graph_backend.py`):
   - **Device-Side Static Slot LUT (`slot_of_expert_dev`)** eliminates `.cpu().tolist()` on the 100%-hit fast path (`_run_full_hit_950`).
   - Dual ACLGraph modes:
     - `SGLANG_NPU_EXPERT_ACLGRAPH_MODE=full` (**0-Break Monolithic `NPUCudaGraphBackend`**): peak decode latency & throughput ceiling.
     - `SGLANG_NPU_EXPERT_ACLGRAPH_MODE=breakable` (**9-Break `BreakableNPUGraphBackend`**): 100% lossless bit-exact cache misses (only 9 breaks on cached MoE layers; layers `9..39` fused into 1 contiguous `NPUGraph`). Added generic `dataclasses.is_dataclass` support (`LogitsProcessorOutput`) to `BreakableCudaGraphBackend`.
   - **2-Hop Cross-Layer Lookahead Prefetch (`SGLANG_NPU_EXPERT_PREFETCH_HOPS=2`)**: arms `L -> L+1 / L+2` async PCIe Gen5 DMA at Attention entry (or fused inside cached MoE breaks in breakable mode), boosting prefetch hits `612 -> 2,347` (**3.83×**).
   - **Cgroup-Safe Auto Layer Cap & Host Reserve (`SGLANG_NPU_EXPERT_PIN_ALL=auto`, `SGLANG_NPU_EXPERT_HOST_RESERVE_GB`)**: caps DDR-offloaded layers to `<= 40%` of remaining effective cgroup RAM.
2. **Offline Co-Activation Graph Profiler & Hot-Expert Prior Seeding** (`npu_expert_cache.py`, `moe_runner/ascend.py`):
   - `SGLANG_NPU_EXPERT_PROFILE_OUT=<path>` periodically atomically flushes per-layer greedy co-activation cluster order; `SGLANG_NPU_EXPERT_PRIOR_PATH=<path>` seeds hot experts & co-activation tables at startup.
3. **`WAIT` Steady-State Dual-Constraint Admission Control** (`scheduler.py`):
   - `SGLANG_NPU_WAIT_ADMISSION=1` reads active Mamba occupancy via `pool_stats_observer.get_pool_stats().mamba_usage` and live Decode expert miss rate (`recent_miss_rate()`) to throttle Prefill admission under pressure.
4. **CANN 9.2.2 `aclnnIndexPut` SIGSEGV Fix & 65K HBM PLE Cache** (`qwen4_exp.py`).

## Verified Real-Silicon Benchmarks on Ascend 950PR (`TP=1`, BF16, `slots=160/256`, `9/40` L)

| Metric | Full-HBM + ACLGraph + Radix (`mem=0.92`, `max_req=14`, 125.8K KV) | Eager Expert Cache (legacy, `max_req=28`) | ExpertCache-160 + Breakable (9-Break, Lossless, `max_req=15`, 134.5K KV) | **ExpertCache-160 + Full ACLGraph + 2-Hop + Prior + `WAIT` (`max_req=18–23`, 158K–207K KV)** |
| :--- | :---: | :---: | :---: | :---: |
| **Model HBM Usage** | 103.54 GB | 98.48 GB | 98.48 GB | **91.00 GB (-12.54 GB)** |
| **Cold-Start 50-tok (`bs=2`)** | 794.9 ms | — | 1,514.8 ms | **1,015.7 ms (990.1 ms best, 2.40× vs no-prior)** |
| **`DEC bs=1` (TPOT / Dec / E2E)** | 8.96 ms / 111.66 / 98.37 | 30.66 ms / 32.62 / — | 16.86 ms / 59.31 / 54.04 | **8.65 ms / 115.60 / 94.93 tok/s (3.54× vs eager)** |
| **`DEC bs=4` (TPOT / Dec / E2E)** | 11.06 ms / 361.74 / 302.27 | — | 19.15 ms / 208.84 / 176.99 | **10.49 ms / 381.49 / 291.24 tok/s (+5.5% vs Full-HBM)** |
| **`DEC bs=8` (TPOT / Dec / E2E)** | 11.88 ms / 673.49 / 555.31 | 46.06 ms / 173.69 / 153.2 | 16.89 ms / 473.77 / 395.91 | **12.22 ms / 654.88 / 510.58 tok/s (3.77× vs eager)** |
| **`DEC bs=16` (TPOT / Dec / E2E)** | 24.64 ms / 649.39 / 552.93 | — | 32.67 ms / 489.67 / 413.49 | **14.45 ms / 1,107.54 / 834.10 tok/s (+70.6% vs Full-HBM)** |
| **`DEC bs=28` (TPOT / Dec / E2E)** | 25.95 ms / 1,079.02 / 869.71 | 113.2 ms / 247.34 / 218.2 | 39.18 ms / 714.73 / 565.15 | **27.45 ms / 1,019.97 / 790.62 tok/s (4.12× vs eager)** |
| **`DEC bs=64` (TPOT / Dec / E2E)** | 61.34 ms / 1,043.33 / 836.19 | 125.1 ms / 511.71 / 460.4 | 86.11 ms / 743.25 / 605.33 | **57.05 ms / 1,121.86 / 867.82 tok/s (+7.5% vs Full-HBM)** |
| **`PFX bs=1` (512-tok) TTFT / E2E** | 86.5 ms / 92.83 | 948.7 ms / 20.1 | 139.6 ms / 58.23 | **147.7 ms / 87.11 tok/s (4.33× vs eager)** |
| **`PFX bs=8` (512-tok) TTFT / E2E** | 170.9 ms / 496.39 | — | 319.4 ms / 374.03 | **227.6 ms / 453.19 tok/s** |
| **`PFX bs=64` (512-tok) TTFT / E2E** | 936.2 ms / 741.33 | 1,622.3 ms / 370.4 | 1,184.0 ms / 485.68 | **1,006.6 ms / 777.90 tok/s (+4.9% vs Full-HBM)** |
| **`LONG_2K bs=1` (2048→64) TTFT / TPOT / Dec** | 347.8 ms / 9.19 ms / 108.81 | — | 498.2 ms / 22.11 ms / 45.22 | **486.6 ms / 7.86 ms / 127.21 tok/s (+16.9% vs Full-HBM)** |

> Note: Prior run with `mem_fraction_static=0.88` (default) also achieved `118.02 tok/s` (`TPOT 8.47 ms`) at `bs=1` and `1,213.17 tok/s` at `bs=64` (`max_req=23`, `207K` KV tokens), whereas Full-HBM with `ASCEND_USE_FIA=1` OOMs at `mem_fraction_static=0.88` and requires `0.92`.
