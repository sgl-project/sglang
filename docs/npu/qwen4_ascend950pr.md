# Qwen4-35B-A3B Optimization Guide for Ascend 950PR (128 GB HBM, arch35)

## Hardware Configuration & Measured Bandwidth (`openlibing-DevEnv-009122`)
| Component | Specification / Measured Value |
| :--- | :--- |
| **NPU** | `Ascend950PR_9579` (`dav-c310` / `arch35`, `A310-50-C00MM304A1`, **28 Cube / 56 Vector cores**, **128 MB L2**, **128 GB HBM**) |
| **Driver / Firmware / Software** | `npu-smi 25.7.rc1.10`, Firmware `9.0.0.110.220`, `torch 2.10.0+cpu`, `torch_npu 2.10.0.post4`, `sgl_kernel_npu` CCE Megakernel v6 (`arch3510`) |
| **CPU** | `AMD EPYC 9575F 64-Core Processor` × 2 sockets (**128 physical cores / 256 threads**, 2 NUMA nodes, up to `5.01 GHz`) |
| **Host RAM** | `754 GiB` physical (container cgroup `memory.max = 32.0 GiB`, auto-caps DDR-offloaded layers to `9/40`) |
| **Measured Host DDR Copy BW** | **`91.56 GB/s`** (1 GiB R+W, 128 torch threads) |
| **Measured NPU HBM BW** | **`1,448.82 GB/s`** (2 GiB D2D copy) / **`1,460.32 GB/s`** (2 GiB vec-add TRIAD; theoretical `1,440 GB/s`) |
| **Measured H2D DMA BW (512 MiB)** | **`53.44 GB/s`** (Pinned) / **`30.52 GB/s`** (Pageable); single 6 MB expert Pinned DMA = `124.3 µs` |

## Key Features
1. **ACLGraph-Friendly DDR→HBM Tiered Expert Cache & 2-Hop Lookahead Prefetch** (`npu_expert_cache.py`, `qwen4_exp.py`, `runner_backend/utils.py`, `breakable_cuda_graph_backend.py`):
   - Device-side static slot LUT (`slot_of_expert_dev`) eliminates `.cpu().tolist()` on the 100%-hit fast path (`_run_full_hit_950`).
   - Dual ACLGraph modes: `full` (0-break peak ceiling) and `breakable` (100% lossless 9-break; generic dataclass output support added to `BreakableCudaGraphBackend`).
   - 2-Hop cross-layer lookahead prefetch (`L -> L+1 / L+2`) boosts prefetch hits `612 -> 2,347` (**3.83×**).
   - Cgroup-safe auto layer cap (`<= 40%` remaining effective RAM) + `SGLANG_NPU_EXPERT_HOST_RESERVE_GB`.
2. **Offline Co-Activation Graph Profiler & Hot-Expert Prior Seeding** (`npu_expert_cache.py`, `moe_runner/ascend.py`):
   - Periodic atomic-flush profiler (`SGLANG_NPU_EXPERT_PROFILE_OUT`) exports greedy co-activation cluster ordering; `SGLANG_NPU_EXPERT_PRIOR_PATH` cuts cold-start 50-tok latency `2,376 ms -> 990 ms` (**2.40×**).
3. **`WAIT` Dual-Constraint Steady-State Admission Control** (`scheduler.py`):
   - `SGLANG_NPU_WAIT_ADMISSION=1` throttles Prefill admission using active `pool_stats_observer.get_pool_stats().mamba_usage` and Decode `recent_miss_rate()`.
4. **65K HBM PLE Hot-Row Cache & CANN 9.2.2 `aclnnIndexPut` SIGSEGV Fix** (`qwen4_exp.py`).

## Verified Same-Hardware Max-Concurrency Peak Throughput (`Qwen4-35B-A3B` BF16, `TP=1`, CCE Megakernel v6)

### 1. Max-Concurrency Scaling: Full-HBM vs ExpertCache-160 (`mem_fraction_static=0.92`, `ASCEND_USE_FIA=1`, `TASK_QUEUE_ENABLE=1`)
| Mode | Model HBM | KV Cache Tokens | Actual `max_req` | `DEC bs=1` (TPOT) | `DEC bs=32` | `DEC bs=64` | **Max-Conc Peak Wave (`gen throughput`)** | **Peak E2E** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full-HBM + CCE (`Radix=OFF`)** | 100.27–103.43 GB | 203,968–254,912 | `128` | 111.57 tok/s (`8.96 ms`) | 1,502.42 (sched peak `1,885.46`) | 2,636.67 tok/s | `4,255.48 tok/s` (`bs=128`) | `2,388.98 tok/s` (`bs=128`, `out=64`) / `2,123.00` (`bs=64`, `out=128`) |
| **ExpertCache-160 + Full ACLGraph + 2-Hop + Prior + CCE (`Radix=OFF`)** | **98.43 GB** | **288,768 (+13.3% ~ +41.6%)** | **`256` (2.00×)** | **113.79 tok/s (`8.79 ms`)** | **1,791.26 tok/s** | **1,972.16 tok/s** | **`4,681.73 tok/s` peak / `4,406.51` steady (`bs=256`, +10.0% vs Full-HBM max-conc!)** | **`2,305.46 tok/s` (`bs=256`, `out=144`, `36,864` tok in `15.99 s`)** |
| **Full-HBM + CCE (`Radix=ON`)** | 103.54 GB | 125,824 | `14` | 111.66 tok/s (`8.96 ms`) | 1,079.02 (`bs=28`) | 1,043.33 tok/s | `1,079.02 tok/s` (`bs=28`) | `869.71 tok/s` (`bs=28`) |
| **ExpertCache-160 + Full ACLGraph + 2-Hop + Prior + `WAIT` + CCE (`Radix=ON`, `mem=0.88`)** | **91.00 GB (-12.54 GB)** | **158K–207K (+26–65%)** | **`18–23` (+29–64%)** | **115.60–118.02 tok/s (`8.47 ms`)** | **1,037.52 (`bs=28`)** | **1,121.86–1,213.17 tok/s** | **`1,213.17 tok/s` (`bs=64`, +12.4%)** | **`945.19 tok/s` (`bs=64`, +8.7%)** |

> ExpertCache-160 steady-state decode wave telemetry on `Radix=OFF` (`mc_exp160_noradix`, `mamba usage=1.00`, `65,536` KV tokens active): `bs=1: 112.29` | `bs=8: 668.27` | `bs=16: 1,007.11` | `bs=32: 1,791.26` | `bs=64: 1,972.16` | `bs=128: 3,546.18` | **`bs=256: 4,681.73 tok/s` peak / `4,406.51 tok/s` steady** (vs Full-HBM `max_req=128` `bs=128: 4,255.48 tok/s` peak, `E2E 2,388.98 tok/s @ out=64`). (`160/256` slots, `9/40` layers offloaded inside `32 GiB` cgroup, `99.61%–99.68%` HBM hit rate.)

### 2. Full Matrix: Legacy Eager vs Breakable vs Full ACLGraph (`Radix=ON`, `slots=160/256`, `9/40` L)
| Metric | Full-HBM (`mem=0.92`*, `max_req=14`) | Legacy Eager (`max_req=28`) | Breakable 9-Break Lossless (`max_req=15`) | **Full ACLGraph + 2-Hop + Prior + `WAIT` (`max_req=18–23`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Cold-Start 50-tok (`bs=2`)** | 794.9 ms | — | 1,514.8 ms | **1,015.7 ms (990.1 ms best, 2.40× vs no-prior)** |
| **`DEC bs=1` (TPOT / Dec)** | 8.96 ms / 111.66 | 30.66 ms / 32.62 | 16.86 ms / 59.31 | **8.65 ms / 115.60 tok/s (3.54× vs eager)** |
| **`DEC bs=4` (TPOT / Dec)** | 11.06 ms / 361.74 | — | 19.15 ms / 208.84 | **10.49 ms / 381.49 tok/s (+5.5% vs Full-HBM)** |
| **`DEC bs=16` (TPOT / Dec)** | 24.64 ms / 649.39 | — | 32.67 ms / 489.67 | **14.45 ms / 1,107.54 tok/s (+70.6% vs Full-HBM)** |
| **`DEC bs=64` (TPOT / Dec)** | 61.34 ms / 1,043.33 | 125.1 ms / 511.71 | 86.11 ms / 743.25 | **57.05 ms / 1,121.86 tok/s (+7.5% vs Full-HBM)** |
| **`PFX bs=1` (512-tok) TTFT / E2E** | 86.5 ms / 92.83 | 948.7 ms / 20.1 | 139.6 ms / 58.23 | **147.7 ms / 87.11 tok/s (4.33× vs eager)** |
| **`PFX bs=64` (512-tok) TTFT / E2E** | 936.2 ms / 741.33 | 1,622.3 ms / 370.4 | 1,184.0 ms / 485.68 | **1,006.6 ms / 777.90 tok/s (+4.9% vs Full-HBM)** |
| **`LONG_2K bs=1` (2048→64) TPOT / Dec** | 9.19 ms / 108.81 | — | 22.11 ms / 45.22 | **7.86 ms / 127.21 tok/s (+16.9% vs Full-HBM)** |

### 3. CCE Megakernel v6 Speculative Decoding Comparison (Full 40L BF16, ACLGraph, `16 -> 144` steady)
| Speculative Mode | Batch | Mean `AL` | TileLang | **CCE Megakernel v6** | **Gain vs TileLang** | **Gain vs CCE Non-Spec** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Non-Spec** | `bs=1 / 4 / 8 / 16 / 32` | — | `93.61 / 276.78 / 427.99 / 719.34 / 1,138.21` | **`112.35 / 328.27 / 508.80 / 785.17 / 1,241.17 tok/s`** | **`+9.0% ~ +20.0%`** | baseline |
| **MTP (`NEXTN 3/1/4`)** | `bs=1` | `2.40` | `7.09 ms` (`141.05 tok/s`) | **`6.05 ms` (`165.33 tok/s`)** | **`+17.2%`** | **`+47.2%`** |
| **MTP (`NEXTN 3/1/4`)** | `bs=4` | `2.43` | `9.92 ms` (`403.14 tok/s`) | **`8.79 ms` (`455.03 tok/s`)** | **`+12.9%`** | **`+38.6%`** |
| **MTP (`NEXTN 3/1/4`)** | `bs=8` | `2.47` | `13.09 ms` (`611.03 tok/s`) | **`12.06 ms` (`663.15 tok/s`)** | **`+8.5%`** | **`+30.3%`** |
| **MTP (`NEXTN 3/1/4`)** | `bs=16` | `2.65` | `16.49 ms` (`970.17 tok/s`) | **`15.11 ms` (`1,058.60 tok/s`)** | **`+9.1%`** | **`+34.8%`** |
| **DFlash2 (`block=8` + `cce_dflash_ops` v3)** | `bs=1` | `2.25` | `8.73 ms` (`114.58 tok/s`) | **`7.68 ms` (`130.18 tok/s`)** | **`+13.6%`** | **`+15.9%`** |
| **DFlash2 (`block=8` + `cce_dflash_ops` v3)** | `bs=4` | `2.42` | `13.26 ms` (`301.71 tok/s`) | **`11.77 ms` (`339.72 tok/s`)** | **`+12.6%`** | `+3.5%` |
| **DFlash2 (`block=8`)** | `bs=8 / 16` | `2.26` | `396.98 / 621.15 tok/s` | **`423.07 / 652.73 tok/s`** | **`+5.1% ~ +6.6%`** | — |

> \*On `Ascend 950PR`, Full-HBM Radix OOMs at `mem_fraction_static=0.88` with `ASCEND_USE_FIA=1` (needs `0.92`). ExpertCache-160 runs cleanly at both `0.88` and `0.92`, unlocking `256` concurrent requests (`Radix=OFF`) and `4,681.73 tok/s` peak decode throughput on a single card.
