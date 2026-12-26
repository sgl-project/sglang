# Qwen4-35B-A3B Optimization Guide for Ascend 950DT (96 GB HBM, arch35)

## Hardware Configuration & Measured Bandwidth (`openlibing-DevEnv-056811`)
| Component | Specification / Measured Value |
| :--- | :--- |
| **NPU** | `Ascend950DT_9582` (`dav-c310` / `arch35`, `IT23HMDB_D22`, **32 Cube / 64 Vector cores**, **128 MB L2**, **96 GB HBM**) |
| **Driver / Firmware / Software** | `npu-smi 25.6.rc3.1`, Firmware `9.2.0.105.200`, `torch 2.10.0+cpu`, `torch_npu 2.10.0.post4`, `sgl_kernel_npu` CCE Megakernel v6 (`arch3510`) |
| **CPU** | `Kunpeng 950` (`aarch64`, **384 logical threads**, 4 NUMA nodes, `2.30 GHz` max, SMT-2) |
| **Host RAM** | `1.5 TiB` physical (container cgroup `memory.max = 64.0 GiB`) |
| **Measured Host DDR Copy BW** | **`88.50 GB/s`** (1 GiB R+W, 384 torch threads) |
| **Measured NPU HBM BW** | **`3,343.95 GB/s`** (2 GiB D2D copy) / **`3,434.72 GB/s`** (2 GiB vec-add TRIAD; theoretical `3,290 GB/s`) |
| **Measured H2D DMA BW (512 MiB)** | **`43.06 GB/s`** (Pinned) / **`42.63 GB/s`** (Pageable) |

## Key Features
1. **Universal NPU DDR→HBM Tiered Expert Cache & 2-Hop Async Lookahead Prefetch** (`npu_expert_cache.py`):
   - Native Ascend 950 (`arch35`) BF16/FP16 path via `npu_moe_init_routing` + `npu_grouped_matmul` + `npu_swiglu` + `npu_moe_finalize_routing`.
   - Cgroup-safe automatic layer cap (`<= 40%` remaining effective RAM) + `SGLANG_NPU_EXPERT_HOST_RESERVE_GB` to prevent container OOM when combined with `--ple-offload-embedding`.
   - Supports both `SGLANG_NPU_EXPERT_ACLGRAPH_MODE=full` (0-break peak) and `breakable` (100% lossless).
2. **Collision-Safe 65K Direct-Mapped HBM PLE Hot-Row Cache + Pinned Staging Buffer** (`qwen4_exp.py`).
3. **Hybrid Radix Prefix Cache + CANN 9.2.2 `aclnnIndexPut` SIGSEGV Fix** (`qwen4_exp.py`).
4. **Offline Co-Activation Prior Seeding & `WAIT` Dual-Constraint Admission Control** (`npu_expert_cache.py`, `scheduler.py`).

## Verified Real-Silicon Benchmarks on Ascend 950DT (`TP=1`, BF16)

### 1. Memory Hierarchy & Concurrency Unlock (`--ple-offload-embedding`, Eager fallback without TileLang)
| Mode | Model HBM | Free HBM | KV Cache Tokens | Mamba Slots (`max_req`) | `DEC bs=1` TPOT / E2E | `DEC bs=32` Prefill | `PFX bs=32` TTFT / E2E (512-tok shared) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`radix=OFF, ple_cache=OFF`)** | 65.42 GB | 25.28 GB | 630,272 | 64 (`64`) | 201.01 ms / 4.40 tok/s | 4,404.3 ms | 10,349.2 ms / 62.38 tok/s |
| **Radix + 65K PLE HBM Cache** | 65.42 GB | 25.28 GB | 385,472 | 221 (capped `44`) | **140.02 ms / 7.07 tok/s (+60.7%)** | **1,058.7 ms (4.16×)** | **3,110.7 ms (3.33×) / 80.30 tok/s (+28.7%)** |
| **Full Stack (`exp_slots=160/256` + Radix + PLE)** | **42.91 GB (-22.51 GB)** | **47.78 GB (+89%)** | **988,288 (2.56×)** | **568 (`64+` unlocked)** | **147.81 ms / 6.56 tok/s** | **1,689.6 ms (2.61×)** | **1,880.4 ms (5.50×)**; `bs=64`: **4,484.5 ms / 60.34 tok/s** |

- **Expert Cache Telemetry (`slots=160/256`)**: `16,691,712` routed experts, **`99.24%` HBM hit rate** (`37,886` lookahead prefetch hits).
- **Latest Full-Matrix Eager Baseline (`openlibing-DevEnv-056811`, `PLE Offload + 65K HBM PLE + Radix`, `42.22 GB` HBM, `452,864` KV tokens)**: `COLD_START_50TOK=10,901.6 ms`, `DEC bs=1/4/8/16/32 = 6.85 / 22.56 / 38.93 / 56.00 / 83.88 tok/s`, `PFX bs=1/8/32 TTFT = 203.3 / 463.9 / 848.0 ms` (`cached=512`), `LONG_2K bs=1 = TTFT 437.4 ms / TPOT 171.52 ms / 5.83 tok/s`.

### 2. CCE Megakernel v6 vs TileLang (BF16 Hybrid Slices, ACLGraph)
| Mode | Batch | TileLang | **CCE Megakernel v6** | **Gain vs TileLang** |
| :--- | :---: | :---: | :---: | :---: |
| **Non-Spec (`24L`)** | `bs=1 / 4 / 8 / 16 / 32` | `5.58 / 6.52 / 7.51 / 8.29 / 10.15 ms` | **`4.52 / 5.53 / 6.27 / 7.33 / 8.80 ms`** | **`+13.0% ~ +23.6%`** |
| **MTP (`NEXTN 3/1/4`, `20L`)** | `bs=1 / 4 / 8 / 16` | `138.21 / 403.14 / 702.94 / 1,198.54 tok/s` | **`159.95 / 476.33 / 768.20 / 1,306.64 tok/s`** | **`+9.0% ~ +18.2%`** |
| **DFlash2 (`block=8`, `20L`)** | `bs=1 / 4 / 8 / 16` | `104.78 / 321.80 / 547.38 / 849.53 tok/s` | **`115.32 / 351.03 / 591.16 / 910.77 tok/s`** | **`+7.2% ~ +10.1%`** |
