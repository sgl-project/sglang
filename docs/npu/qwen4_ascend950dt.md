# Qwen4-35B-A3B Optimization Guide for Ascend 950DT (96 GB HBM, arch35)

## Hardware Profile (`openlibing-DevEnv-056811`)
- **NPU**: Ascend 950DT (`dav-c310`, `arch35`, 96 GB HBM, CANN 9.2.2)
- **Host**: aarch64 Kunpeng 950 (container cgroup `memory.max = 64.0 GiB`)
- **Model**: `Qwen4-35B-A3B` BF16 (~106 GB total: ~62 GB MoE + ~10 GB Dense + ~35 GB PLE n-gram table)

## Key Features
1. **Universal NPU DDR->HBM Tiered Expert Cache & 2-Hop Async Lookahead Prefetch** (`npu_expert_cache.py`):
   - Native Ascend 950 (`arch35`) BF16/FP16 path via `npu_moe_init_routing` + `npu_grouped_matmul` + `npu_swiglu` + `npu_moe_finalize_routing`.
   - Cgroup-safe automatic layer cap (`<= 40%` of remaining effective RAM) + `SGLANG_NPU_EXPERT_HOST_RESERVE_GB` to prevent container OOM when combined with `--ple-offload-embedding`.
   - Supports both `SGLANG_NPU_EXPERT_ACLGRAPH_MODE=full` (0-break peak) and `breakable` (100% lossless).
2. **Collision-Safe 65K Direct-Mapped HBM PLE Hot-Row Cache + Pinned Staging Buffer** (`qwen4_exp.py`):
   - ACLGraph-compatible static LUT lookup during capture; deduplicated unique-miss DMA via reusable Pinned Host Staging Buffer with collision-safe two-phase key/value commit.
   - Auto-engages when `SGLANG_NPU_PLE_HBM_CACHE=1` or when upstream UVA mapping (`_npu_uva_table`) is unavailable.
3. **Hybrid Radix Prefix Cache + CANN 9.2.2 `aclnnIndexPut` SIGSEGV Fix** (`qwen4_exp.py`).
4. **Offline Co-Activation Prior Seeding & `WAIT` Dual-Constraint Admission Control** (`npu_expert_cache.py`, `scheduler.py`).

## Verified Real-Silicon Benchmarks on Ascend 950DT (`TP=1`, BF16, `--ple-offload-embedding`, Eager fallback without TileLang)

| Mode | Model HBM | Free HBM | KV Cache Tokens | Mamba Slots (Max Req) | `DEC bs=1` TPOT / E2E | `DEC bs=32` Prefill | `PFX bs=32` TTFT / E2E (512-tok shared) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`radix=OFF, ple_cache=OFF`)** | 65.42 GB | 25.28 GB | 630,272 | 64 (64) | 201.01 ms / 4.40 tok/s | 4,404.3 ms | 10,349.2 ms / 62.38 tok/s |
| **Radix + 65K PLE HBM Cache** | 65.42 GB | 25.28 GB | 385,472 | 221 (capped 44) | **140.02 ms / 7.07 tok/s (+60.7%)** | **1,058.7 ms (4.16×)** | **3,110.7 ms (3.33×) / 80.30 tok/s (+28.7%)** |
| **Full Stack (`exp_slots=160/256` + Radix + PLE)** | **42.91 GB (-22.51 GB)** | **47.78 GB (+89%)** | **988,288 (2.56×)** | **568 (64+ unlocked!)** | **147.81 ms / 6.56 tok/s** | **1,689.6 ms (2.61×)** | **1,880.4 ms (5.50×)**; `bs=64`: **4,484.5 ms / 60.34 tok/s** |

- **Expert Cache Telemetry (`slots=160/256`)**: `16,691,712` routed experts, **`99.24%` HBM hit rate** (`37,886` lookahead prefetch hits).

### Latest Full-Matrix Eager Baseline (`openlibing-DevEnv-056811`, `PLE Offload + 65K HBM PLE + Radix`, `42.22 GB` HBM, `452,864` KV tokens)
- `COLD_START_50TOK (bs=2)`: `10,901.6 ms`
- `DEC bs=1`: `TPOT 146.02 ms` / `6.85 tok/s` (`e2e 6.82`)
- `DEC bs=4`: `TPOT 177.28 ms` / `22.56 tok/s` (`e2e 22.12`)
- `DEC bs=8`: `TPOT 205.47 ms` / `38.93 tok/s` (`e2e 37.35`)
- `DEC bs=16`: `TPOT 285.69 ms` / `56.00 tok/s` (`e2e 55.10`)
- `DEC bs=32`: `TPOT 381.51 ms` / `83.88 tok/s` (`e2e 74.29`)
- `PFX bs=1 / 8 / 32` (`cached=512 tok`): `TTFT 203.3 / 463.9 / 848.0 ms`, `E2E 6.94 / 35.48 / 71.56 tok/s`
- `LONG_2K bs=1 (2048->64)`: `TTFT 437.4 ms`, `TPOT 171.52 ms`, `dec 5.83 tok/s`, `e2e 5.69 tok/s`
