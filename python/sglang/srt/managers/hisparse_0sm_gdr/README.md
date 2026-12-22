# HiSparse 0-SM GPUDirect RDMA Engine

This directory contains an opt-in **0-SM GPUDirect RDMA (GDR) + Direct-from-Staging Online Softmax** KV swap-in engine for HiSparse MLA/DSA decode (`item_size_bytes == 656`, FP8 KV cache with `flashmla_kv`).

## Key Features
- **True 0-SM H2D Swap-In**: Uses `SkipIO=true` in HiSparse metadata/planning kernels (`hisparse_spec.cuh` / `hisparse.cuh`) and offloads all Host→Device KV transfers to local RoCEv2/IB loopback GPUDirect RDMA (`libibverbs`) plus `cuStreamWaitValue32` hardware synchronization, eliminating SM contention with FlashMLA and MoE GEMMs.
- **Direct-from-Staging Online Softmax (Anchor + Skip L1)**: Splits top-k tokens into compact `hit_locs` and `miss_locs` (`topk_length` dynamic lengths), overlaps `FlashMLA(Hit)` with RDMA transfer of misses, executes `FlashMLA(Miss)` directly on the contiguous RDMA staging buffer (`d_stage`) with zero synchronous scatter on the critical path, merges outputs via a fused ~2 µs Online Softmax LSE kernel, and defers the HBM scatter asynchronously onto a side stream overlapped with `o_proj + MoE`.
- **100% CUDA Graph Native & Opt-In**: Disabled by default (`SGLANG_HISPARSE_0SM_MODE` unset) with zero behavioral change to standard HiSparse.

## Prerequisites
- Linux with RDMA-capable NICs (`libibverbs` + `<infiniband/verbs.h>` / `libibverbs-dev`) and GPUDirect RDMA (`nvidia-peermem` / DMA-BUF) enabled.
- CUDA toolkit (`nvcc`) available for first-run JIT compilation (cached per GPU arch + source hash under `~/.cache/sglang/hisparse_0sm_v11`, serialized across TP ranks via `fcntl.flock`).

## Quick Start (Deployment)

Enable the 0-SM direct-staging engine with a single environment variable on the decode worker (alongside `--enable-hisparse` and `--dsa-decode-backend flashmla_kv`):

```bash
export SGLANG_HISPARSE_0SM_MODE=v11_direct_staging
# Optional: enable cluster top-k v2 for unfused HiSparse top-k
export SGLANG_HISPARSE_CLUSTER_TOPK=1
```

On startup, each local GPU rank automatically:
1. JIT-compiles (once) and loads `hisparse_rdma_0sm_v11.cu` for the detected GPU architecture.
2. Auto-discovers its local RDMA NIC (matching physical GPU index / PCI NUMA node under `/sys/class/infiniband`) and local NUMA CPU cores for the 4 RDMA worker threads.

## Environment Variables (Optional Overrides)

| Variable | Default | Description |
| --- | --- | --- |
| `SGLANG_HISPARSE_0SM_MODE` | `""` (disabled) | `v11_direct_staging` (recommended), `v11_online_softmax`, or `v11_sync` (aliases: `direct_staging`, `online_softmax`, `sync`) |
| `SGLANG_HISPARSE_CLUSTER_TOPK` | `0` | Set `1` to enable `topk_transform_paged_v2` on unfused HiSparse top-k |
| `SGLANG_HISPARSE_RDMA_NICS` | auto-detect | Comma-separated NIC list per local rank, e.g. `mlx5_0,mlx5_1,mlx5_2,mlx5_3` |
| `SGLANG_HISPARSE_RDMA_NIC_PREFIX` / `_OFFSET` / `_DIV` | auto-detect | Pattern override `f"{prefix}{offset + dev_id // div}"` |
| `SGLANG_HISPARSE_RDMA_GID_INDEX` | auto-detect RoCEv2 | Explicit RoCEv2 GID index (e.g. `3`) |
| `SGLANG_HISPARSE_RDMA_BASE_CPU` | auto-detect NUMA | Base CPU core for rank 0 worker threads (`-1` disables CPU pinning) |
| `SGLANG_HISPARSE_RDMA_QPS` | `17` | Total loopback QPs (16 data + 1 dedicated completion QP) |
| `SGLANG_HISPARSE_RDMA_THREADS` | `4` | Host RDMA worker threads per GPU |
| `SGLANG_HISPARSE_RDMA_PIPELINE` | `1` | Double-buffered pipelined WR submission (`1` enabled, `0` disabled) |
| `SGLANG_HISPARSE_ONLINE_SOFTMAX_MIN_REQS` | `16` | Minimum batch requests to use Online Softmax split |
| `SGLANG_HISPARSE_SKIP_ONLINE_SOFTMAX_MAX_K` | `1` | Number of skip layers per group using Direct-from-Staging Online Softmax (`1` = Skip L1) |
| `SGLANG_HISPARSE_0SM_SO_DIR` | `""` | Path to a pre-compiled `hisparse_rdma_0sm_v11.so` directory (skips JIT) |
| `SGLANG_HISPARSE_0SM_CACHE_DIR` | `~/.cache/sglang/hisparse_0sm_v11` | JIT build cache directory |
| `SGLANG_HISPARSE_0SM_CUDA_ARCH` | auto-detect | Override CUDA compute capability (e.g. `<major><minor>a`) |
