---
title: "Environment Variables"
metatags:
    description: "SGLang environment variables: SGLANG_* configs for performance, memory, DeepGEMM, DeepEP, profiling."
---
SGLang supports various environment variables that can be used to configure its runtime behavior. This document provides a comprehensive list and aims to stay updated over time.

*Note: The canonical prefix for all SGLang environment variables is `SGLANG_`. The legacy `SGL_` prefix was removed in SGLang 1.0: a server started with an `SGL_*` variable whose `SGLANG_*` name is a supported variable stops and names the `SGLANG_*` name to use. A few variables keep an upstream/vendor prefix (e.g. `MOONCAKE_*`, `ASCEND_*`) because that is their canonical name.*

*A server also stops at startup when a variable defined in `python/sglang/srt/environ.py` is set to a value that does not parse as its type, and the error names the variable. For example, `SGLANG_PORT=abc` stops it, and so does a boolean set to anything other than `true`, `1`, `yes`, `y`, `on`, `false`, `0`, `no`, `n`, or `off` (case-insensitive). An empty value counts as unset, except for a string or comma-separated list variable, where it is the value.*

## General Configuration

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_USE_MODELSCOPE` | Enable using models from ModelScope | `false` |
| `SGLANG_HOST_IP` | Overrides the auto-detected local IP that this node advertises to its peers. It is not the HTTP bind address; use `--host` for that. | Not set (falls back to `HOST_IP`, then auto-detection) |
| `SGLANG_PORT` | Base port for internal ephemeral sockets (ZMQ, SHM broadcaster): when set, SGLang searches upward from this value instead of asking the OS for a random port. It is not the HTTP port; use `--port` for that. | Not set (OS-assigned ports) |
| `SGLANG_LOGGING_CONFIG_PATH` | Custom logging configuration path | Not set |
| `SGLANG_LOG_REQUEST_HEADERS` | Comma-separated list of additional HTTP headers to log when `--log-requests` is enabled. Appends to the default `x-sgl-routing-key`. | Not set |
| `SGLANG_HEALTH_CHECK_TIMEOUT` | Timeout for health check in seconds | `20` |
| `SGLANG_EPLB_HEATMAP_COLLECTION_INTERVAL` | The interval of passes to collect the metric of selected count of physical experts on each layer and GPU rank. 0 means disabled. | `0` |
| `SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE` | Number of expert IDs per batch when submitting P2P ops during EPLB rebalance (CUDA and ROCm). Smaller values prevent NCCL/RCCL GPU-side accumulation hangs but increase overhead; set `>= num_physical_experts` to submit a single batch. | `32` |
| `SGLANG_FORWARD_UNKNOWN_TOOLS` | Forward unknown tool calls to clients instead of dropping them | `false` (drop unknown tools) |
| `SGLANG_REQ_WAITING_TIMEOUT` | Timeout (in seconds) for requests waiting in the queue before being scheduled | `-1` |
| `SGLANG_REQ_RUNNING_TIMEOUT` | Timeout (in seconds) for requests running in the decode batch | `-1` |
| `SGLANG_CACHE_DIR` | Cache directory for model weights and other data. Also the default root for compiled-kernel caches: Triton, Inductor, FlashInfer, the CUDA driver and DeepGEMM are pointed under it unless their own env vars (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`, `CUDA_CACHE_PATH`, `SGLANG_DG_CACHE_DIR`) are set explicitly | `~/.cache/sglang` |
| `SGLANG_QWEN4_PLE_FILE_DIR` | Default directory for the file-backed Qwen4-Exp PLE table (`--ple-offload-backend file`); one subdirectory per model path is created under it | `{SGLANG_CACHE_DIR}/ple` |
| `SGLANG_QWEN4_PLE_FILE_PREFETCH` | Hint the page cache (`posix_fadvise(WILLNEED)`) with the rows a prefill-sized PLE gather is about to read from the file-backed table. Set to `0` to disable | `1` |
| `SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK` | Skip the load-time check that the device reads pageable host memory (`cudaDevAttrPageableMemoryAccess`) before using the file-backed PLE table; only for devices that cannot be queried | `0` |
| `SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB` | Cap (GiB) on the resident set of the file-backed PLE mapping. A row fault maps a whole page-cache folio, so the mapping otherwise creeps towards the full table and consumes the free memory that sizes the KV pool; over the cap the pages are dropped with `MADV_DONTNEED` and stay in the page cache. Set to `0` to disable | `8.0` |
| `SGLANG_QWEN4_PLE_FILE_RSS_INTERVAL_S` | How often the file-backed PLE mapping's resident set is compared against `SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB` | `30.0` |
| `SGLANG_CUTE_AOT_CACHE_DIR` | Trusted directory for persistent CuTe DSL AOT objects shared across process restarts. Artifacts are namespaced by source, runtime ABI, host platform, and target GPU architecture. Set to an empty string to keep compilation process-local. Only use a directory writable by trusted users because SGLang loads cached object files into the process. | `{SGLANG_CACHE_DIR}/cute_aot` |
| `SGLANG_PREFETCH_BLOCK_SIZE_MB` | Block size (in MB) for sequential checkpoint prefetch reads that warm the OS page cache before workers load weights via mmap | `16` |

## Performance Tuning

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_ENABLE_AMD_MONO_RUNTIME_K31_OPTIMIZATION` | On ROCm, enable the Kimi K3.1 MI35x runtime preset. It defaults `SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS`, `SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY` and `SGLANG_OPT_DFLASH_COMMIT_METADATA` to on. Explicit values, including `0`, take precedence. Compatible DFLASH draft pools cast BF16 keys to FP8 during writes, saturating out-of-range values. Eligible MLA pools write context KV for all layers in one launch. The preset also enables direct conv-window indices and 448-group convolution fusion on gfx950 with 16 channels per group. Backend selection remains separate. | `false` |
| `SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION` | Enable the Kimi K3.1 GB300 runtime optimizations accompanying the NVIDIA megakernel: SGLang's DFLASH, custom all-reduce size, TRT-LLM MLA workspace and spec TP sync settings take their GB300 values, DCP push-combine rows per call rise from 1024 to 1536, K3 all-reduce fusion (`SGLANG_K3_AR_FUSION`) is forced on, and server argument resolution sets `CUDA_MODULE_LOADING=EAGER` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for every spawned process. Unset child switches follow this value; explicitly set child values take precedence, including `0`. Existing backend and capability checks still apply. Simulation and debug controls remain independent. This does not enable the megakernel backend itself. | `false` |
| `SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION` | Enable the DSv4.1 DSpark and Qwen3.5 MTP runtime optimization groups accompanying NVIDIA megakernels, including EAGLE post-verify graphs and GDN prefill graphs. Unset child switches follow this value; explicitly set child values take precedence, including `0`. Existing backend and capability checks still apply. Simulation, fake/forced acceptance and skip-computation controls remain independent. This does not enable the megakernel backend itself. | `false` |
| `SGLANG_OPT_CUTEDSL_EP_DEFERRED_FINALIZE` | Allow the CuTe DSL fused MoE finalize path to consume expert-parallel handoffs when its runtime capability checks pass. When unset, this follows `SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION`; an explicit `0` or `1` takes precedence. | Follows the NVIDIA runtime master (both unset: `false`) |
| `SGLANG_ENABLE_TORCH_INFERENCE_MODE` | Control whether to use torch.inference_mode | `false` |
| `SGLANG_ENABLE_TORCH_COMPILE` | Set from `--enable-torch-compile` at launch; setting it directly has no effect on SRT servers. | `false` |
| `SGLANG_SET_CPU_AFFINITY` | Enable CPU affinity setting (often set to `1` in Docker builds) | `false` |
| `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN` | Allows the scheduler to overwrite longer context length requests (often set to `1` in Docker builds) | `false` |
| `SGLANG_IS_FLASHINFER_AVAILABLE` | Control FlashInfer availability check | `true` |
| `SGLANG_FLASHINFER_AUTOTUNE_CACHE` | Reuse persisted FlashInfer autotune results from `SGLANG_CACHE_DIR` across runs, including MegaMoE capacity profiles. On SM90 and SM100-family GPUs, single-rank servers and servers with fixed TP / EP on one node or several (with or without DP replicas, DP attention or pipeline stages; no elastic EP) keep them in FlashInfer's managed store under `SGLANG_CACHE_DIR/flashinfer/autotune/managed/<model key>/`, one entry per tuned shape and, with more than one rank, one `rank_tp<i>_pp<j>_dp<k>/` store per rank; other deployments keep per-rank JSON files. Set to `0` to disable disk-cache reuse and tune afresh; the canonical cache is left untouched. The fresh result goes to a new store, `managed/<model key>/runs/<rank>.<timestamp>.<uuid>/`, on the managed-store deployments above, and to a `runs/<rank>.<timestamp>.<uuid>.json` sibling file elsewhere. Target MegaMoE rank files include the physical GPU UUID. Use separate `SGLANG_CACHE_DIR` roots for engines sharing physical GPUs; a running process retains tactics for already-pooled workspaces. | `true` |
| `SGLANG_SKIP_P2P_CHECK` | Skip the P2P (peer-to-peer) access check for custom all-reduce and trust the driver's report | `false` |
| `SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD` | Sets the threshold for enabling chunked prefix caching | `8192` |
| `SGLANG_MAX_KV_CHUNK_CAPACITY` | Maximum number of tokens in each KV chunk for DeepSeek MHA chunked prefix cache | `131072` |
| `SGLANG_FUSED_MLA_ENABLE_ROPE_FUSION` | Apply RoPE inside the ROCm fused MLA decode kernel (`SGLANG_ROCM_FUSED_DECODE_MLA`) instead of before it | `true` |
| `SGLANG_FUSED_ROPE_KV_TILED` | On gfx1250, use the tiled fused RoPE and KV-cache write once T is at least 256. Set to `false` to keep the per-token kernel. The tile shape is fixed. | `true` |
| `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL` | Process a prefill step's result before scheduling the next step, for TTFT | `false` |
| `SGLANG_SCHEDULER_MAX_RECV_PER_POLL` | Set the maximum number of requests per poll, with a negative value indicating no limit | `-1` |
| `SGLANG_MAX_NEW_TOKENS_LIMIT` | Hard server-side limit for each generation request's `max_new_tokens`; requests asking for more are clipped. Disabled when unset or non-positive. | Not set |
| `SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_DEFAULT` | Default weight value for scheduler recv skipper counter (used when forward mode doesn't match specific modes). Only active when `--scheduler-recv-interval > 1`. The counter accumulates weights and triggers request polling when reaching the interval threshold. | `1000` |
| `SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_DECODE` | Weight increment for decode forward mode in scheduler recv skipper. Works with `--scheduler-recv-interval` to control polling frequency during decode phase. | `1` |
| `SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_TARGET_VERIFY` | Weight increment for target verify forward mode in scheduler recv skipper. Works with `--scheduler-recv-interval` to control polling frequency during verification phase. | `1` |
| `SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_NONE` | Weight increment when forward mode is None in scheduler recv skipper. Works with `--scheduler-recv-interval` to control polling frequency when no specific forward mode is active. | `1` |
| `SGLANG_MM_BUFFER_SIZE_MB` | Size of preallocated GPU buffer (in MB) for multi-modal feature hashing optimization. When set to a positive value, temporarily moves features to GPU for faster hash computation, then moves them back to CPU to save GPU memory. Larger features benefit more from GPU hashing. Set to `0` to disable. | `0` |
| `SGLANG_MM_PRECOMPUTE_HASH` | Enable precomputing of hash values for MultimodalDataItem | `false` |
| `SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH` | Enable NCCL for gathering when preparing mlp sync batch under overlap scheduler (without this flag gloo is used for gathering) | `false` |
| `SGLANG_SYMM_MEM_PREALLOC_GB_SIZE` | Size of preallocated GPU buffer (in GB) for NCCL symmetric memory pool to limit memory fragmentation. Only have an effect when server arg `--enable-symm-mem` is set. | `-1` |
| `SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR` | Skip-softmax threshold scale factor for TRT-LLM prefill attention in flashinfer. `None` means standard attention. See https://arxiv.org/abs/2512.12087 | `None` |
| `SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR` | Skip-softmax threshold scale factor for TRT-LLM decode attention in flashinfer. `None` means standard attention. See https://arxiv.org/abs/2512.12087 | `None` |
| `SGLANG_USE_SGL_FA3_KERNEL` | Use the sgl-fa3 wheel implementation for FlashAttention v3 instead of the kernels-hub build | `true` |


## DeepGEMM Configuration (Advanced Optimization)

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_ENABLE_JIT_DEEPGEMM` | Enable Just-In-Time compilation of DeepGEMM kernels (enabled by default on NVIDIA Hopper (SM90) and Blackwell (SM100) GPUs when the DeepGEMM package is installed; set to `"0"` to disable) | `"true"` |
| `SGLANG_JIT_DEEPGEMM_PRECOMPILE` | Enable precompilation of DeepGEMM kernels | `"true"` |
| `SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE` | Indicator flag used during the DeepGEMM precompile script | `"false"` |
| `SGLANG_DG_CACHE_DIR` | Directory for caching compiled DeepGEMM kernels | `{SGLANG_CACHE_DIR}/deep_gemm` |
| `SGLANG_DG_USE_NVRTC` | Use NVRTC instead of NVCC for DeepGEMM JIT compilation (Experimental) | `"false"` |
| `SGLANG_USE_DEEPGEMM_BMM` | Use DeepGEMM for Batched Matrix Multiplication (BMM) operations (SM90 only) | `"false"` |
| `SGLANG_JIT_DEEPGEMM_FAST_WARMUP` | Precompile less kernels during warmup, which reduces the warmup time from 30min to less than 3min. Might cause performance degradation during runtime. | `"false"` |

## DeepEP Configuration

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` | The maximum number of dispatched tokens on each GPU | `"128"` |
| `SGLANG_FLASHINFER_NUM_MAX_DISPATCH_TOKENS_PER_RANK` | The maximum number of dispatched tokens on each GPU for `--moe-a2a-backend=flashinfer_nvlink_one_sided` | Not set (the larger of `--chunked-prefill-size` and `4096`) |
| `SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE` | FlashInfer NVFP4 MegaMOE cross-rank combine wire format. Supported values are `bf16`, `mxfp8`, and `nvfp4`. Quantized formats are incompatible with `SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE=1`. | `"bf16"` |
| `SGLANG_FLASHINFER_MEGAMOE_MAX_TOKENS_PER_RANK` | Per-rank FlashInfer MegaMOE symmetric-workspace token capacity. A value of `0` derives the capacity from the runtime token limits. | `0` |
| `SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK` | Per-rank token capacity of an extra, smaller FlashInfer MegaMOE workspace for decode-only forwards of ModelOpt NVFP4 MoE layers, including `nvfp4_online`; other MegaMOE quantizations ignore it with a startup warning. Either `0` (off) or `0 < capacity < main capacity`, where the main capacity is `SGLANG_FLASHINFER_MEGAMOE_MAX_TOKENS_PER_RANK` or its derived value. Startup rejects a negative value, or one not below a positive `SGLANG_FLASHINFER_MEGAMOE_MAX_TOKENS_PER_RANK`; when that variable is `0` or unset, the main capacity is derived and the check runs when the first MegaMOE layer is built. A forward uses it only when no DP rank extends and every EP rank's batch fits; otherwise it uses the main workspace. Unused (logged once) when MegaMoE startup autotuning runs, since the tuned capacity profiles already serve small batches; it takes effect with `--disable-flashinfer-autotune` or `--flashinfer-autotune-skip-ops flashinfer_megamoe`. | `0` |
| `SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE` | Permit CuTe DSL MegaMOE in-kernel FC2 reduction for NVFP4 W4A4, NVFP4 W4A16, and MXFP8. FlashInfer's tuning profile may still select external reduction. BF16 atomic accumulation is nondeterministic; leave disabled for reproducibility. Requires BF16 combine. | `"false"` |
| `SGLANG_DEEPEP_LL_COMBINE_SEND_NUM_SMS` | Number of SMs used for DeepEP combine when single batch overlap is enabled | `"32"` |
| `SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO` | Run shared experts on an alternate stream when single batch overlap is enabled on GB200. When not setting this flag, shared experts and down gemm will be overlapped with DeepEP combine together. | `"false"` |
| `SGLANG_ENABLE_QWEN_DEEPEP_SHARED_OVERLAP` | Run the Qwen shared expert on an alternate CUDA stream while DeepEP executes the routed experts. | `"true"` |
| `SGLANG_DISABLED_MODEL_ARCHS` | Comma-separated list of model architectures to disable from auto-registration. | Not set |
| `SGLANG_SORT_WEIGHT_FILES` | Controls weight-file ordering for load-time I/O optimization. `-1` disables sorting/staggering (original order); `0` sorts files only; a value `k` greater than 0 sorts and staggers per-rank order with factor `k` for better multi-rank I/O concurrency. | `0` |
| `SGLANG_RETURN_ORIGINAL_LOGPROB` | Return the original (pre-temperature) logprobs instead of the post-sampling values. | `false` |
| `SGLANG_ENABLE_COLOCATED_BATCH_GEN` | Enable colocated batch generation. | `false` |
| `SGLANG_ENABLE_MOE_DEFERRED_FINALIZE` | Defer the MoE finalize step to overlap it with other work. | `true` |
| `SGLANG_PATCH_TOKENIZER` | Patch the tokenizer to cache `all_special_tokens`/`all_special_ids` (notably for Kimi tiktoken, where ITL can otherwise regress under high batch size). | `true` |
| `SGLANG_ENABLE_LOGPROB_CHUNK` | Process logits in chunks to reduce peak memory. | `true` |
| `SGLANG_LOGPROB_CHUNK_SIZE` | Chunk size (in tokens) used when logits-processor chunking is enabled. | `2048` |
| `SGLANG_FLASHINFER_USE_PAGED` | Use the paged FlashInfer attention path. | `false` |
| `SGLANG_FLASHINFER_USE_TENSOR_CORE` | Force FlashInfer decode on (`1`) or off (`0`) tensor cores. Unset picks from the KV cache dtype and the GQA group size. | Not set |
| `SGLANG_FLASHINFER_WORKSPACE_SIZE` | FlashInfer workspace size in bytes (default ≈ 384 MiB). | `402653184` |
| `SGLANG_EAGER_INPUT_NO_COPY` | In eager forward, wrap the ForwardBatch's own tensors instead of copying them into the CUDA graph buffer registry (skips a per-iter device-to-device copy). | `false` |
| `SGLANG_DEEPGEMM_SANITY_CHECK` | Run extra sanity checks on DeepGEMM kernels. | `false` |
| `SGLANG_DEEPGEMM_PDL` | Enable Programmatic Dependent Launch (PDL) for DeepGEMM kernels. | `true` |
| `SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP` | Run DeepGEMM warmup in parallel across pipeline-parallel ranks. | `false` |
| `SGLANG_DISABLE_STATIC_WATERFILL` | Force dynamic Waterfill with runtime EP all-reduce instead of the default static local-batch path. | `false` |
| `SGLANG_NIXL_EP_BF16_DISPATCH` | Use BF16 for NIXL-EP dispatch. | `false` |
| `SGLANG_NIXL_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` | Maximum number of dispatched tokens per GPU for NIXL-EP. | `128` |

## MORI Configuration

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_OPT_FUSED_WO_B_AR` | ROCm gfx950, TP only: fuse DeepSeek-V4.1-Flash `wo_b`'s GEMM with its all-reduce through mori cco (needs `MORI_ENABLE_SDMA=1`). It reserves memory outside torch's allocator, about 560-700 MiB of symmetric window per rank plus a re-laid-out copy of every `wo_b` weight (about 840 MiB at TP2), so lower `--mem-fraction-static` when enabling it. Online weight updates (`update_weights_from_tensor` / `_from_distributed`) are refused while it is on, because the copies would go stale. Off under Megatron SP, data-parallel attention and LoRA, where `wo_b` does not perform this all-reduce. | `false` |
| `SGLANG_MORI_DISPATCH_DTYPE` | Override MoRI-EP dispatch quantization type. `auto` uses auto-detection from weight dtype; `bf16`/`fp8`/`fp4` forces the specified type for all layers | `"auto"` |
| `SGLANG_MORI_COMBINE_DTYPE` | Combine dtype: `auto`, `bf16`, `fp8`, `fp4`, or `fp8_direct_cast` | `"auto"` |
| `MORI_DISABLE_AUTO_XGMI` | Set to `0` to allow Mori to automatically use XGMI for same-node PD disaggregation when no active RDMA device is available. | `unset` |
| `SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK` | Maximum number of dispatch tokens per rank for MORI-EP buffer allocation | `4096` |
| `SGLANG_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD` | Threshold for switching between `InterNodeV1` and `InterNodeV1LL` kernel types. `InterNodeV1LL` is used if `SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK` is less than or equal to this threshold; otherwise, `InterNodeV1` is used. | `256` |
| `SGLANG_MORI_PREALLOC_MAX_RECV_TOKENS` | This argument devives `SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK` which indicates customized amount of tokens preallocated for a rank, valid range from 1 to world_size*SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK, by default `0` means maximum. Setting a smaller value will reduce memory footprint but too small value could cause buffer overflow. | `0` |
| `SGLANG_MORI_MOE_MAX_INPUT_TOKENS` | Manual MoE input row limit for MORI EPv1 and EPv2. A positive value overrides `SGLANG_MORI_RECV_BOUND` and is used unrounded, capped at the receive capacity; it only narrows the MoE input view, not the communication buffer. It must be &gt;= the actual received tokens, or results are incorrect. `0` leaves it to `SGLANG_MORI_RECV_BOUND`. | `0` |
| `SGLANG_MORI_EP_V2` | Select MORI EPv2 for `--moe-a2a-backend mori`. When unset, EPv2 is used only for DeepSeek-V4 models on AITER with `ep_size` &lt;= 8 (on gfx1250, any `ep_size` that fits one UALink vPOD), a bfloat16 model dtype and `MORI_ENABLE_SDMA` off, and MORI EPv1 otherwise. Set to `true` to use EPv2 even when these checks fail (a warning names the failed check), or `false` to always use EPv1. | `true` |
| `SGLANG_MORI_RECV_BOUND` | Hand the MoE only the receive rows the per-rank DP token counts can fill (rounded up) instead of the full MORI receive buffer. Unverified layouts, missing metadata and two-batch overlap keep the full view. | `false` |
| `SGLANG_PPLX_NUM_MAX_DISPATCH_TOKENS_PER_RANK` | Maximum number of dispatched tokens per rank for the PPLX (`--moe-a2a-backend pplx`) NVSHMEM buffer allocation. Must be &ge; the worst-case per-rank forward tokens (the per-rank prefill chunk `chunked_prefill_size / dp_size`, or the decode CUDA-graph batch size); the server refuses to start otherwise. | `128` |
| `SGLANG_MORI_QP_PER_TRANSFER` | Number of RDMA Queue Pairs (QPs) used per transfer operation | `4` |
| `SGLANG_MORI_POST_BATCH_SIZE` | Number of RDMA work requests posted in a single batch to each QP | `-1` |
| `SGLANG_MORI_NUM_WORKERS` | Number of worker threads in the RDMA executor thread pool | `4` |

## DSA Backend Configuration (For DeepSeek V3.2)

{/* # Environment variable to control mtp precomputing of metadata for multi-step speculative decoding */}

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_DSA_FUSE_TOPK` | Fuse the operation of picking topk logits and picking topk indices from page table. | `true` |
| `SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC` | Use deterministic FlashInfer topk kernels when either `--dsa-topk-backend=flashinfer` or `--speculative-dsa-topk-backend=flashinfer`. | `false` |
| `SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK` | Tie-break mode for FlashInfer DSA topk when either `--dsa-topk-backend=flashinfer` or `--speculative-dsa-topk-backend=flashinfer`: unset disables explicit tie-breaking, `small` prefers the smaller candidate index for equal scores, and `large` prefers the larger candidate index for equal scores. It fixes which tied candidates are selected, not the order FlashInfer returns them in; set `SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC=1` as well for repeatable top-k output. | `unset` |
| `SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD` | When the maximum kv len in current prefill batch exceeds this value, the sparse mla kernel will be applied, else it falls back to dense MHA implementation. Default to the index topk of model (2048 for DeepSeek V3.2). | `2048` |
| `SGLANG_DSA_TOPK_BROADCAST` | Experimental. When enabled, broadcast the finalized NSA/DSA indexer top-k result from attention TP rank 0 to the other attention TP ranks. This can mitigate top-k mismatches in TP attention runs at the cost of some speed. | `false` |
| `SGLANG_MORI_SEND_AUX_RDMA` | Send CPU-resident AUX data via RDMA instead of ZMQ TCP. | `false` |
| `SGLANG_MORI_TRANSFER_SHARDS` | Number of sharded synchronous worker threads draining KV transfers; also bounds outstanding transfers (primary RDMA send-queue throttle). | `8` |
| `SGLANG_MORI_WAIT_POLL_MS` | Poll cadence (ms) at which a transfer worker wakes to check the SLA while waiting for completion. | `1000` |
| `SGLANG_MORI_TRANSFER_TIMEOUT_MS` | Per-transfer SLA (ms) before a KV transfer is failed; `0` disables the SLA. | `0` |
| `SGLANG_DSA_HIP_DISABLE_PRESHUFFLE` | Disable weight pre-shuffle on the HIP DSA path. | `false` |
| `SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION` | Fraction of free memory the MQA-logits step may use on the DSA path. | `0.2` |


## Memory Management

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_DEBUG_MEMORY_POOL` | Enable memory pool debugging | `false` |
| `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION` | Clip max new tokens estimation for memory planning | `4096` |
| `SGLANG_DECODE_PROJECTION_HEADROOM` | Scale the projected decode peak that admits an `ignore_eos` request; values below 1 count as 1 | `1.0` |
| `SGLANG_DETOKENIZER_MAX_STATES` | Maximum states for detokenizer | `65536` |
| `SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK` | Enable checks for memory imbalance across Tensor Parallel ranks | `true` |
| `SGLANG_MOONCAKE_CUSTOM_MEM_POOL` | Configure the custom memory pool type for Mooncake. Supports `NVLINK`, `BAREX`, `INTRA_NODE_NVLINK`. If set to `true`, it defaults to `NVLINK`. | `None` |

## Model-Specific Options

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_USE_AITER` | Use AITER optimize implementation | `false` |
| `SGLANG_ROCM_USE_MULTI_STREAM` | Allocate alt CUDA/HIP stream on ROCm/AITER to overlap shared and routed experts in DeepseekV2 MoE. Requires the HIP env `GPU_MAX_HW_QUEUES>=5` (default `4`, the cap on HSA/ROCr HW queues HIP creates) so the alt stream gets its own queue instead of serializing with the main stream. Best paired with `--deepep-mode low_latency` so Mori's AsyncLL kernel offloads dispatch/combine to copy engines and frees CUs. | `false` |
| `SGLANG_MOE_PADDING` | Enable MoE padding (sets padding size to 128 if value is `1`, often set to `1` in Docker builds) | `false` |
| `SGLANG_USE_FUSED_PARALLEL_QKNORM` | Use the fused parallel QK RMSNorm kernel for MiniMax-M2.x on CUDA when attention TP size &gt; 1 | `false` |
| `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY` | Enable strict memory checks while the scheduler is busy. | `0` |
| `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE` | Enable strict memory checks while the scheduler is idle. | `true` |
| `SGLANG_NATIVE_MOVE_KV_CACHE` | Use the native implementation to move KV cache entries. | `false` |
| `SGLANG_MEMORY_SAVER_CUDA_GRAPH` | Allow CUDA graphs under the release/resume memory saver. | `false` |
| `SGLANG_GEMMA_OUT_OF_PLACE_POSITION_MUTATION` | Use out-of-place position mutation for Gemma models. | `false` |
| `SGLANG_MAMBA_CONV_DTYPE` | dtype for the Mamba convolution state. | `bfloat16` |
| `SGLANG_MAMBA_SSM_DTYPE` | dtype for the Mamba SSM state. `--mamba-ssm-dtype` takes precedence; when both are unset, the checkpoint config's `mamba_ssm_dtype` for models that read it (KDA and lightning linear attention do not), else `float32`. See [Linear-attention state dtype and FlashInfer](/docs/advanced_features/attention_backend#linear-attention-state-dtype-and-flashinfer). | Not set |
| `SGLANG_EMBEDDINGS_SPARSE_HEAD` | Name of the sparse-embeddings head to expose for embedding models. | Not set |
| `SGLANG_DSV4_FP4_EXPERTS` | Whether DeepSeek V4 experts use FP4. Set to `false` when using an FP4-to-FP8 converted DeepSeek V4 checkpoint. | `true` |
| `SGLANG_DSV4_REASONING_EFFORT` | Default `reasoning_effort` for DeepSeek-V4 when a request does not set it: a deepseek-recipe tier name. Unset means deepseek-recipe's default. | `""` |
| `SGLANG_DSV41_REASONING_EFFORT` | Default `reasoning_effort` for DeepSeek-V4.1 when a request does not set it: a deepseek-recipe tier name or an integer budget in [1, 100]. Unset means deepseek-recipe's default. | `""` |
| `SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE` | For DeepSeek V4, quantize the SWA FP8 KV cache from BF16-rounded values instead of FP32 registers. This matches trainer-side QAT and the DSA prefill-CP path, at the cost of an extra BF16 KV materialization and separate cache-store kernels. | `false` |
| `SGLANG_OPT_BEAM_DECODE_GEMV` | Run single-token Beam MoE decode through a fused GEMV on SM103 (GB300) for BF16 experts with MoE TP4 and EP1, where Beam fuses the expert sum into its all-reduce (Triton MoE runner). Requires `SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED=1`. Unsupported setups and forwards keep their normal MoE path. Only a failed static check (device, BF16 experts, MoE TP/EP or expert shape) logs that the switch is unused. | `false` |

## Quantization

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_INT4_WEIGHT` | Enable INT4 weight quantization | `false` |
| `SGLANG_FORCE_FP8_MARLIN` | Force using FP8 MARLIN kernels even if other FP8 kernels are available | `false` |
| `SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN` | Quantize q_b_proj from BF16 to FP8 when launching DeepSeek NVFP4 checkpoint | `false` |
| `SGLANG_MOE_NVFP4_DISPATCH` | Use nvfp4 for moe dispatch (on flashinfer_cutlass or flashinfer_cutedsl moe runner backend) | `"false"` |
| `SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION` | Enable FlashInfer TRT-LLM or CuTe DSL v2 (no A2A or FlashInfer A2A) per-token FP32 activation scaling for serialized `modelopt_fp4` checkpoints; checkpoint activation scales are treated as `1` | `false` |
| `SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16` | Use BF16 activations and outputs with FlashInfer CuTe DSL NVFP4 weights on NVIDIA SM100-family GPUs (SM100/SM103). Serialized dense linear layers use this mode with `--fp4-gemm-backend flashinfer_cutedsl`. With `--moe-runner-backend flashinfer_cutedsl`, MoE layers support online weight quantization and serialized ModelOpt NVFP4 weights with either no A2A or FlashInfer A2A, and honor `SGLANG_FLASHINFER_MOE_FUSED_FINALIZE`. With `--moe-runner-backend flashinfer_megamoe --moe-a2a-backend flashinfer_megamoe`, MoE layers support serialized ModelOpt NVFP4 weights and `--quantization nvfp4_online` for gated SiLU/SwiGLU or SiTU. MegaMOE uses BF16 activations and combine, with equal TP, attention-DP, and EP sizes. With `--moe-runner-backend lora_cutedsl`, the base GEMMs of NVFP4 MoE LoRA layers read BF16 activations (W4A16_NVFP4 checkpoints do so without this variable); the gate and up projections of an expert must share one global weight scale. For more on the W4A16 MoE design and performance, see [Faster-than-light NVFP4 decode—with precision](https://humansand.ai/blog/faster-than-light-nvfp4-decode) by Ziang Li at humans& ai. | `false` |
| `SGLANG_FLASHINFER_MOE_FUSED_FINALIZE` | Use FlashInfer's fused atomic CUTLASS and CuTe DSL MoE finalize. Disabled by default for better numerical accuracy. Set to `1` to opt in for more aggressive performance. Deterministic inference overrides this to `false`. | `false` |
| `FLASHINFER_NVFP4_4OVER6` | Enable FlashInfer NVFP4 4over6 scaling for NVFP4 per-token activation and online NVFP4 MoE weight quantization paths | `false` |
| `FLASHINFER_NVFP4_4OVER6_E4M3_USE_256` | Use `256` as the E4M3 scale maximum for FlashInfer NVFP4 4over6 scaling; otherwise uses `448` | `false` |
| `SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE` | Quantize moe of nextn layer from BF16 to FP8 when launching DeepSeek NVFP4 checkpoint | `false` |
| `SGLANG_QUANT_ALLOW_DOWNCASTING` | Allow weight dtype downcasting during loading (e.g., fp32 → fp16). By default, SGLang rejects this kind of downcasting when using quantization. | `false` |
| `SGLANG_FP8_IGNORED_LAYERS` | A comma-separated list of layer names to ignore during FP8 quantization. For example: `model.layers.0,model.layers.1.,qkv_proj`. | `""` |
| `SGLANG_FP4_IGNORED_LAYERS` | A comma-separated list of layer names to keep out of online FP4 conversion for `modelopt_fp4` or `nvfp4_online`. For example: `model.layers.40,model.layers.41`. | `""` |
| `SGLANG_NVFP4_ONLINE_DENSE_LINEAR` | Also convert the dense linear layers of an MoE model to NVFP4 under `nvfp4_online`. Dense models always convert them. | `false` |
| `SGLANG_HUMMING_ONLINE_QUANT_CONFIG` | JSON object or JSON file path for Humming online weight quantization. When a layer has no checkpoint quantization config, this config tells Humming how to quantize the loaded fp16/bf16 weight. When the checkpoint already has a Humming config, add `"force_requant": true` to requantize it to this schema during loading. Common keys include `dtype`/`weight_dtype`, `scale_dtype`, `group_size`, `scale_type`, `ignored_layers`, `ignore`, and `modules_to_not_convert`. | `None` |
| `SGLANG_HUMMING_INPUT_QUANT_CONFIG` | JSON object or JSON file path for Humming input activation quantization. This controls the activation dtype and scale grouping passed into Humming kernels, independently of the weight schema. For example, `{"dtype": "float8e4m3"}` quantizes Humming inputs to FP8 E4M3. | `None` |
| `SGLANG_HUMMING_USE_F16_ACCUM` | Use FP16 accumulation in Humming compute/tuning config. This is only meaningful for Humming dtype combinations that support FP16 accumulation, such as fp16 or FP8 E4M3 activations with float16 output. Leave it `false` for the default accumulator behavior. | `false` |
| `SGLANG_HUMMING_MOE_GEMM_TYPE` | Select the Humming MoE GEMM path for standard dispatch and DeepEP normal dispatch. `indexed` uses top-k expert ids directly and is the fallback for unset or unknown values. `grouped` maps to Humming grouped-contiguous GEMM. DeepEP low-latency dispatch uses grouped-masked GEMM internally and does not use this selector. | `""` (`indexed`) |


## Distributed Computing

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_BLOCK_NONZERO_RANK_CHILDREN` | On nodes with node rank 1 or higher, block the launch until the schedulers exit. Set to `false` when using `Engine` as a Python API. | `true` |
| `SGLANG_IS_FIRST_RANK_ON_NODE` | Indicates if the current process is the first rank on its node | `"true"` |
| `SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2` | Use the JIT custom all-reduce (`CustomAllReduceV2`). Default on CUDA and on single-node AMD gfx1250 SPX groups of 2 or 4 ranks, where it replaces the AITER all-reduce and also takes precedence over `SGLANG_USE_AITER_AR=0`; opt-in (`1`) on other AMD GPUs and gfx1250 layouts. When unset, deterministic inference and DP attention keep the AITER or 1-stage all-reduce. Set to `0` to turn it off (AITER on AMD). | `true` (CUDA, gfx1250 SPX TP2/TP4) |
| `SGLANG_PP_LAYER_PARTITION` | Pipeline parallel layer partition specification | Not set |
| `SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS` | Set one visible device per process for distributed computing | `false` |
| `SGLANG_RAY_BUNDLE_INDICES` | Comma-separated bundle indices for Ray actor placement (e.g., `"0,1,2,3"`). Must match world_size. Enables fine-grained GPU assignment in custom placement groups. | Not set |
| `SGLANG_CPU_QUANTIZATION` | Enable CPU-side quantization. | `false` |
| `USE_TRITON_W8A8_FP8_KERNEL` | Use the Triton W8A8 FP8 kernel. | `false` |
| `SGLANG_USE_MESSAGE_QUEUE_BROADCASTER` | Use the shared-memory message-queue broadcaster for inter-process tensor broadcast. | `true` |
| `SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE` | Override the init method used by `torch.distributed.init_process_group`. Set to `env://` to use an externally-created TCPStore via `MASTER_ADDR`/`MASTER_PORT`. | Not set |
| `SGLANG_TCP_STORE_PORT` | Port for the torch.distributed TCPStore. | `29600` |
| `SGLANG_SYNC_TOKEN_IDS_ACROSS_TP` | Synchronize sampled token ids across tensor-parallel ranks. | `false` |
| `SGLANG_GATED_TRANSFER_WATCHDOG_MS` | Gated background transfers: force open a transfer gate whose pause has been held this many milliseconds, and log an error. A pause that never resumes means work the resume depends on is stuck behind a parked chunk (a hardware queue shared with it, a lazy module load or a device sync inside a pause); the transfer then overlaps the foreground op instead of hanging it. `0` disables the watchdog. | `1000` |
| `SGLANG_ENABLE_KV_SHARD_ZERO_SM_GATHER` | With `--enable-kv-cache-sharding`, allocate the prefix gather scratch of single-node shard groups with PyTorch symmetric memory and run the all-gather on copy engines (zero SMs) through its CUDA multicast mapping, in chunks that a foreground NVLink transfer pause can stop. GPUs without multicast, `--enable-memory-saver`, and `SGLANG_MOONCAKE_CUSTOM_MEM_POOL` keep the NCCL all-gather. Set to `false` to keep the NCCL all-gather. | `true` |

## PD Disaggregation — Staging Buffer (Heterogeneous TP)

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_DISAGG_STAGING_BUFFER` | Enable GPU staging buffer for heterogeneous TP KV transfer. Required when prefill and decode use different TP/attention-TP sizes. Only for non-MLA models (e.g. GQA, MHA). | `false` |
| `SGLANG_DISAGG_STAGING_POOL_SIZE_MB` | Decode-side ring buffer pool total size in MB. Shared buffer receiving RDMA data from all prefill ranks. Larger values support higher concurrency. | `4096` |
| `SGLANG_STAGING_USE_TORCH` | Force using PyTorch gather/scatter fallback instead of Triton fused kernels for staging operations. Useful for debugging. | `false` |

## Testing & Debugging (Internal/CI)

*These variables are primarily used for internal testing, continuous integration, or debugging.*

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_IS_IN_CI` | Indicates if running in CI environment | `false` |
| `SGLANG_IS_IN_CI_AMD` | Indicates running in AMD CI environment | `false` |
| `SGLANG_TEST_RETRACT` | Enable retract decode testing | `false` |
| `SGLANG_TEST_RETRACT_NO_PREFILL_BS` | When SGLANG_TEST_RETRACT is enabled, no prefill is performed if the batch size exceeds SGLANG_TEST_RETRACT_NO_PREFILL_BS. | `2 ** 31` |
| `SGLANG_RECORD_STEP_TIME` | Record step time for profiling | `false` |
| `SGLANG_TEST_REQUEST_TIME_STATS` | Test request time statistics | `false` |
| `SGLANG_DEBUG_SYMM_MEM` | Enable debug checks that verify tensors passed to NCCL communication ops are allocated in the symmetric memory pool. Logs warnings (rank 0 only) with stack traces for any tensor not in the pool. | `false` |
| `SGLANG_KERNEL_API_LOGLEVEL` | Controls crash-debug kernel API logging. `0` disables logging, `1` logs API names, `3` logs tensor metadata, `5` adds tensor statistics, and `10` also writes pre-call dump snapshots. | `0` |
| `SGLANG_KERNEL_API_LOGDEST` | Destination for crash-debug kernel API logs. Use `stdout`, `stderr`, or a file path. `%i` is replaced with the process PID. | `stdout` |
| `SGLANG_KERNEL_API_DUMP_DIR` | Output directory for level-10 kernel API input/output dumps. `%i` is replaced with the process PID. | `sglang_kernel_api_dumps` |
| `SGLANG_KERNEL_API_DUMP_INCLUDE` | Comma-separated wildcard patterns for kernel API names to include in level-10 dumps. | Not set |
| `SGLANG_KERNEL_API_DUMP_EXCLUDE` | Comma-separated wildcard patterns for kernel API names to exclude from level-10 dumps. | Not set |
| `SGLANG_TEST_HICACHE_BACKEND_RANDOM_DELAY` | When set, each hierarchical cache storage backend call is delayed by a random duration drawn uniformly from `[0, N)` seconds, where `N` is the variable value. Each rank uses an independent random sequence, skewing storage IO timing across TP/PP ranks to expose race conditions and rank divergence. | Not set |
| `SGLANG_TEST_HICACHE_BACKEND_RANDOM_FAILURE` | When set to a probability `p` in `[0, 1]`, each hierarchical cache storage backend call randomly fails with probability `p` (a failed call degrades to a cache miss or an unsuccessful write). Each rank uses an independent random sequence. Can be combined with `SGLANG_ENABLE_RANK_CONSENSUS_CHECKER=1` to detect rank divergence under storage failures. | Not set |

## Profiling & Benchmarking

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_TORCH_PROFILER_DIR` | Directory for PyTorch profiler output | `/tmp` |
| `SGLANG_PROFILE_WITH_STACK` | Set `with_stack` option (bool) for PyTorch profiler (capture stack trace) | `true` |
| `SGLANG_PROFILE_RECORD_SHAPES` | Set `record_shapes` option (bool) for PyTorch profiler (record shapes) | `true` |
| `SGLANG_ENABLE_NVTX_SCHEDULER` | Emit the scheduler stages (`scheduler.recv_requests`, `scheduler.run_batch`, ...) as NVTX ranges for Nsight Systems. Requires the `nvtx` package. | `false` |
| `SGLANG_ENABLE_NVTX_OPERATIONS` | Emit the batch-overlap operations as NVTX ranges for Nsight Systems. Requires the `nvtx` package. | `false` |
| `SGLANG_ENABLE_NVTX_FORWARD` | Emit the per-step forward span (`step[EXTEND bs=8 toks=4096]`, `step[DECODE bs=48]`, `step[VERIFY bs=48]`, ...) and the speculative-decoding draft stage spans (`draft`, `draft_extend`) as NVTX ranges for Nsight Systems. Requires the `nvtx` package. | `false` |
| `SGLANG_OTLP_EXPORTER_SCHEDULE_DELAY_MILLIS` | Config BatchSpanProcessor.schedule_delay_millis if tracing is enabled | `500` |
| `SGLANG_OTLP_EXPORTER_MAX_EXPORT_BATCH_SIZE` | Config BatchSpanProcessor.max_export_batch_size if tracing is enabled | `64` |
| `SGLANG_TRACE_ASYNC` | Enable async tracing: span creation is offloaded to a dedicated exporter process via ZMQ, reducing OTel overhead on the inference hot path | `false` |
| `SGLANG_TRACE_ASYNC_FLUSH_THRESHOLD` | Number of buffered trace operations before an automatic flush to the exporter process | `100` |
| `SGLANG_ENABLE_REQUEST_TRACE_LEVEL` | Let a request set its own trace level through the `sglang-trace-level` entry of its `tracestate` header; ignored while the global trace level is 0 | `false` |
| `SGLANG_PROFILE_V2` | Use the v2 profiler implementation. | `false` |
| `SGLANG_DETECT_SLOW_RANK` | Detect and report ranks that fall behind during collective ops. | `false` |
| `SGLANG_ENABLE_RANK_CONSENSUS_CHECKER` | Check for PP/TP-rank divergence.  Kill the server when divergence occurs.  Helpful for trouble-shooting server hangs issues. | `False` |
| `SGLANG_FORCE_SHUTDOWN` | Force an immediate process-group shutdown on exit. | `false` |
| `SGLANG_PYSPY_DUMP_BEFORE_CRASH` | Capture a py-spy stack dump of all processes before crashing. | `true` |
| `SGLANG_CUDA_COREDUMP` | Enable CUDA coredump generation (auto-injects the required `CUDA_*` env vars). | `false` |
| `SGLANG_CUDA_COREDUMP_DIR` | Directory for CUDA coredumps. If unset, resolves to `RUNNER_TEMP` in CI, else `/tmp`. | Not set |
| `SGLANG_CUDA_COREDUMP_BEFORE_CRASH` | Trigger a CUDA coredump before crashing. | `true` |
| `SGLANG_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS` | Seconds to wait for the CUDA coredump to finish before exiting. | `60.0` |

## Storage & Caching

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_WAIT_WEIGHTS_READY_TIMEOUT` | Timeout period for waiting on weights | `120` |
| `SGLANG_USE_CUSTOM_TRITON_KERNEL_CACHE` | Use SGLang's custom Triton kernel cache implementation for lower overheads (automatically enabled on CUDA) | `false` |
| `SGLANG_HICACHE_DECODE_OFFLOAD_STRIDE` | Decode-side incremental KV cache offload stride. Rounded down to a multiple of `--page-size` (min is `--page-size`). If unset/invalid/&lt;=0, it falls back to `--page-size`. | Not set (uses `--page-size`) |
| `SGLANG_HICACHE_NIXL_USE_DIRECT_IO` | Enable `O_DIRECT` for any file-based NIXL backend (POSIX, GDS, GDS_MT, 3FS) when opening cache files (bypasses the OS page cache, reducing memory pressure and improving throughput on NVMe). Can also be disabled via `{"use_direct_io": false}` in `--hicache-storage-backend-extra-config`. Falls back to buffered I/O with a warning when `O_DIRECT` is unavailable on the current OS. | `true` |
| `SGLANG_HUGEPAGE_SIZE` | Huge page size for mmap-backed host KV cache allocations (HiCache / disaggregation offload). Valid values: `2MB` (2 MiB pages via `MAP_HUGE_2MB`) or `1GB` (1 GiB pages via `MAP_HUGE_1GB`). Requires huge pages to be pre-allocated on the host OS (`/proc/sys/vm/nr_hugepages` or `/sys/kernel/mm/hugepages`). The host-memory preflight credits the available hugetlb pool only when the selected allocator and device dispatch to mmap. With `1GB` pages, reserve one extra page per host buffer because each mapping is rounded up to a whole page. Fallback behavior is controlled by `SGLANG_HUGEPAGE_MODE`. | Not set (uses OS default page size) |
| `SGLANG_HUGEPAGE_MODE` | Huge page allocation policy for mmap-backed host allocations. `off` uses normal pages, `prefer` tries huge pages and falls back to normal pages, and `required` uses only huge pages and fails immediately if they are unavailable. Allocators and devices that do not dispatch to mmap ignore this policy. When unset, the mode is `off` if no huge page size is configured and `prefer` otherwise. | Not set (backward-compatible inference) |
| `SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS` | When positive, host KV cache pools on the plain mmap path (`SGLANG_HUGEPAGE_SIZE` unset or failed) are mapped `MAP_PRIVATE \| MAP_ANONYMOUS` with `MADV_HUGEPAGE` and `MADV_DONTFORK`, and prefaulted by this many threads before pinning. A `fork()`ed child cannot access the buffer. Any failure falls back to the default shared mapping. `0` disables. | `0` |
| `SGLANG_HICACHE_HF3FS_CONFIG_PATH` | Path to the HiCache HF3FS backend config file. | Not set |
| `SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR` | Storage directory for the HiCache `file` and `fast_file` backends. | Not set |
| `SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE` | Max size for HiCache file-backend LRU eviction (accepts SI/IEC suffixes; `0` disables eviction). | Not set (eviction off) |
| `SGLANG_HICACHE_FILE_BACKEND_EVICTION_RATIO` | Target fraction to evict down to when the file-backend max size is reached. | `0.9` |
| `SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE` | Minimum free space to keep on the file-backend volume (accepts SI/IEC suffixes). | `0` |
| `SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR` | Storage directory for the HiCache NIXL backend. | Not set |


## Function Calling / Tool Use

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_TOOL_STRICT_LEVEL` | Controls the strictness level of tool call parsing and validation.<br />**Level 0**: Off - No strict validation<br />**Level 1**: Function strict - Enables structural tag constraints for all tools (even if none have `strict=True` set)<br />**Level 2**: Parameter strict - Enforces strict parameter validation for all tools, treating them as if they all have `strict=True` set | `0` |
| `SGLANG_DEFAULT_THINKING` | Enable model thinking/reasoning output by default. | `false` |
| `SGLANG_MAX_THINK_TOKENS` | Cap on thinking tokens. Negative means unlimited; `0` or greater caps the count. | `-1` |

## Logging & Observability

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_LOG_GC` | Log Python garbage-collection pauses. | `false` |
| `SGLANG_LOG_FORWARD_ITERS` | Log each forward iteration. | `false` |
| `SGLANG_LOG_MS` | Log per-step timing in milliseconds. | `false` |
| `SGLANG_LOG_REQUEST_EXCEEDED_MS` | Log requests whose processing time exceeds this many milliseconds. `-1` disables. | `-1` |
| `SGLANG_LOG_SCHEDULER_STATUS_TARGET` | Target (e.g. a file path) for periodic scheduler-status logging. | `""` |
| `SGLANG_LOG_SCHEDULER_STATUS_INTERVAL` | Interval (seconds) between scheduler-status log lines. | `60.0` |

## Constrained Decoding (Grammar)

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_GRAMMAR_POLL_INTERVAL` | Poll interval (seconds) for asynchronous grammar compilation. | `0.005` |
| `SGLANG_GRAMMAR_MAX_POLL_ITERATIONS` | Maximum poll iterations before grammar compilation is treated as stuck. | `10000` |

## Scheduler & Batching

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_INIT_NEW_TOKEN_RATIO` | Initial new-token ratio used for memory planning. | `0.7` |
| `SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR` | Floor factor for the new-token ratio after decay. | `0.14` |
| `SGLANG_NEW_TOKEN_RATIO_DECAY_STEPS` | Number of steps over which the new-token ratio decays. | `600` |
| `SGLANG_RETRACT_DECODE_STEPS` | Number of decode steps to look ahead when deciding to retract. | `20` |
| `SGLANG_EMPTY_CACHE_INTERVAL` | Interval (seconds) at which to empty the device cache; set this if memory accumulates over a long serving period. `-1` disables. | `-1` |
| `SGLANG_FORCE_STREAM_INTERVAL` | For non-streaming requests, flush intermediate output batches to the tokenizer manager every N decoded tokens (lower to `1` for accurate TTFT benchmarking). | `50` |
| `SGLANG_DYNAMIC_CHUNKING_SMOOTH_FACTOR` | Smoothing factor for dynamic prefill chunking. | `0.75` |
| `SGLANG_SWA_EVICTION_INTERVAL` | Number of decode batches between sliding-window-attention out-of-window evictions. | `128` |
| `SGLANG_RADIX_FORCE_MISS` | Force radix-cache misses (debugging/benchmarking). | `false` |
| `SGLANG_SCHEDULER_SKIP_ALL_GATHER` | Skip the scheduler all-gather step. | `false` |
| `SGLANG_ENABLE_WAR_BARRIER` | Force-enable the write-after-read barrier for the overlap and pipeline-parallel schedulers even when CUDA is not detected (e.g. AMD/ROCm). On CUDA, and with `--enable-unified-memory` on any device, the barrier is always enabled. | `false` |
| `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM` | In pipeline parallel, skip output send/recv when a batch is entirely non-final chunked-prefill requests. | `false` |
| `SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION` | Kill the whole process group when the scheduler raises an exception. | `false` |
| `SGLANG_REQUEST_STATE_WAIT_TIMEOUT` | Tokenizer-manager request-state wait timeout (seconds). | `4` |

## PD Disaggregation (Runtime)

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND` | Send each PP prefill stage's last KV chunk when its forward ends on verified Mooncake layouts with UnifiedRadixCache. Enabled by default; set to `0` as a kill switch. If any PP stage disables it or uses an unsupported layout, all stages keep the regular send path. | `true` |
| `SGLANG_ENABLE_PP_PD_LOCAL_RESULT` | Keep eligible Mooncake PP prefill results on each stage when every request's decode is known before admission to pull the last prefill stage. Decode PP, unknown registration (including `prefill_complete`), unsupported layouts, and batches needing logprobs, grammar, or sampling masks keep the output ring. For a request off the ring, the prefill server's own response carries a placeholder first token; a router returns decode's response. Enabled by default; set to `0` as a kill switch. | `true` |
| `SGLANG_DISAGGREGATION_PREFILL_RELEASE_DRAIN_TIMEOUT` | Maximum total time (seconds) per scheduler pass to wait for transfer workers to stop reading failed or aborted prefill requests before freeing their KV. These waits always run; after the limit, KV is freed without further waiting. Keep it well below `SGLANG_HEALTH_CHECK_TIMEOUT`. | `5.0` |
| `SGLANG_DISAGGREGATION_THREAD_POOL_SIZE` | Thread-pool size for KV transfers. Defaults to a value computed from the CPU count at runtime. | Not set (computed at runtime) |
| `SGLANG_DISAGGREGATION_QUEUE_SIZE` | Disaggregation transfer queue size. | `4` |
| `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` | Timeout (seconds) for the disaggregation bootstrap handshake. | `300` |
| `SGLANG_DISAGGREGATION_BOOTSTRAP_LISTEN_BACKLOG` | TCP listen backlog requested by the Python PD bootstrap server at startup. The operating system caps the effective value. | `4096` |
| `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` | Timeout (seconds) for a request waiting on KV transfer. | `300` |
| `SGLANG_DISAGGREGATION_MAX_HEADER_VER` | Highest PD control-plane wire version to advertise and speak; `0` rolls back to the legacy ZMQ frames. | Unset |
| `SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL` | Interval (seconds) between disaggregation heartbeats. | `5.0` |
| `SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE` | Consecutive heartbeat failures tolerated before a peer is considered dead. | `2` |
| `SGLANG_DISAGGREGATION_ZMQ_SEND_TIMEOUT` | Send timeout (seconds) for decode's ZMQ sockets to prefill peers. Raise if healthy sends exceed the default. | `1` |
| `SGLANG_DISAGGREGATION_BOOTSTRAP_ENTRY_CLEANUP_INTERVAL` | Interval (seconds) for cleaning up stale bootstrap entries. | `120` |
| `SGLANG_DISAGGREGATION_NIXL_BACKEND` | NIXL transport backend for disaggregation. | `UCX` |
| `SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS` | JSON parameters passed to the NIXL backend. | `{}` |
| `SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER` | Have all context-parallel ranks participate in KV transfer. | `false` |
| `SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK` | Force querying the prefill DP rank for routing. | `false` |

## Mooncake KV Store & Transfer

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_HICACHE_MOONCAKE_CONFIG_PATH` | Path to the HiCache Mooncake store config file. | Not set |
| `SGLANG_HICACHE_MOONCAKE_REUSE_TE` | Reuse the Mooncake transfer engine across HiCache operations. | `true` |
| `SGLANG_MOONCAKE_SEND_AUX_TCP` | Send Mooncake AUX data over TCP. | `false` |
| `SGLANG_MOONCAKE_ENABLE_ROOM_QUEUE_SHARDING` | Spread one decode's rooms over all Mooncake transfer queues (#42163). Off by default: a dead decode then stalls only one transfer worker for one `MC_TRANSFER_TIMEOUT`. On: higher transfer throughput, but a single dead decode stalls every transfer worker on the prefill rank for about one timeout. | `false` |
| `SGLANG_ENABLE_FAILED_SESSION_PROBE` | Periodically probe blacklisted Mooncake sessions and un-blacklist the ones that answer. Probes run on their own thread, off the KV transfer path. | `true` |
| `SGLANG_FAILED_SESSION_PROBE_INTERVAL_S` | How often (seconds) the probe loop runs, and the first retry interval of a failing session. | `30.0` |
| `SGLANG_FAILED_SESSION_PROBE_MAX_INTERVAL_S` | Cap (seconds) on a session's probe interval, which doubles after each failed probe. | `300.0` |
| `SGLANG_FAILED_SESSION_IDLE_TIMEOUT_S` | Drop a blacklisted Mooncake session that no request has targeted for this many seconds, e.g. the old session id of a restarted decode. | `600.0` |
| `MOONCAKE_MASTER` | Address of the Mooncake master. | Not set |
| `MOONCAKE_CLIENT` | Mooncake client identifier. | Not set |
| `MOONCAKE_LOCAL_HOSTNAME` | Local hostname advertised to Mooncake. | `localhost` |
| `MOONCAKE_TE_META_DATA_SERVER` | Mooncake transfer-engine metadata server. | `P2PHANDSHAKE` |
| `MOONCAKE_GLOBAL_SEGMENT_SIZE` | Mooncake global segment size. | `4gb` |
| `MOONCAKE_HBM_SEGMENT_SIZE` | Device memory each rank lends to the Mooncake pool, as bytes, `"<n>gb"`, `"<n>mb"`, or `auto`. Used when the Mooncake config omits `hbm_segment_size`, and by engines without a Mooncake storage backend, such as a PD decode worker. Unset or `0` lends nothing. | Not set |
| `MOONCAKE_PROTOCOL` | Mooncake transport protocol. | `rdma` |
| `MOONCAKE_DEVICE` | Mooncake RDMA device(s). | `""` |
| `MOONCAKE_MASTER_METRICS_PORT` | Port for Mooncake master metrics. | `9003` |
| `MOONCAKE_CHECK_SERVER` | Check connectivity to the Mooncake server on startup. | `false` |
| `MOONCAKE_STANDALONE_STORAGE` | Run Mooncake in standalone storage mode. | `false` |
| `MOONCAKE_ENABLE_SSD_OFFLOAD` | Enable SSD offload in Mooncake. | `false` |
| `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH` | File storage path for Mooncake SSD offload. | Not set |
| `MOONCAKE_ENABLE_EGM_STORE_POOL` | Back each rank's Mooncake Store segment with EGM host memory that other trays of the NVLink domain read over NVLink. Requires `MOONCAKE_PROTOCOL=nvlink` and Mooncake 0.3.14 or later built with MNNVL. | `false` |
| `MOONCAKE_EGM_NUMA_NODES` | Host NUMA nodes for the EGM pool: `auto` or a comma-separated list. When unset, each rank uses the host NUMA node of its own GPU. | Not set |
| `ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE` | Enable Ascend NPU transfers via Mooncake. | `false` |
| `ASCEND_NPU_PHY_ID` | Physical Ascend NPU id used for Mooncake transfers. `-1` auto-detects. | `-1` |

## Attention & Kernels

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS` | Use static KV splits in the Triton decode-attention kernel. | `false` |
| `SGLANG_ENABLE_BEAM_DECODE_GRAPH` | Replay decode batches made only of beam requests as CUDA graphs when they run the compact trie output head, shared-context attention (`SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION=1`) or both; without either they already replay the ordinary decode graphs. A batch that fits no captured graph runs eagerly. With shared-context attention the graphs also need `SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH` and matching sizes in `--cuda-graph-bs-decode`; the server warns at startup when it captures none. With a variable-width `SGLANG_BEAM_SHARED_CONTEXT_KERNEL` they need neither and take beam requests of any widths. Shared-context attention gets no graph on a server with LoRA. | `false` |
| `SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH` | The requests' `beam_width` for those graphs under shared-context attention; requests of another width run eagerly, and without it shared-context beam batches get no graph. Decode graph sizes (`--cuda-graph-bs-decode`) count rows, so only multiples of this width get a beam graph: list the width times each number of requests that decode together. An explicit list replaces the default sizes. Not read with a variable-width `SGLANG_BEAM_SHARED_CONTEXT_KERNEL`. | Not set |
| `SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY` | Tokens such a graph holds per beam request when the model bundles no trie. It is a capacity, not a request limit: a longer request decodes eagerly from the next token on. Set it to the requests' `max_new_tokens`; a model with a trie uses its codebook count. Not read with a variable-width `SGLANG_BEAM_SHARED_CONTEXT_KERNEL`. | Not set |
| `SGLANG_MUSA_FA3_FORCE_UPDATE_METADATA` | Accepted for compatibility. The MUSA FA3 backend no longer reads this setting. | `false` |
| `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK` | Skip the sgl-kernel version compatibility check. | `false` |
| `SGLANG_ENABLE_FP8_BLOCK_GEMV` | On SM90, route small-M (decode) blockwise-FP8 linears and router-gate logits to the Hopper GEMV kernels, and tune the KDA recurrent decode tiling. | `false` |
| `SGLANG_ENABLE_FUSED_KDA_OUTPUT_QUANT` | Fuse the KDA output gated RMSNorm with per-token-group FP8 quantization for small-M target-verify batches feeding a blockwise-FP8 output projection. Takes effect only on SM90 with `SGLANG_ENABLE_FP8_BLOCK_GEMV=1`; otherwise it stays off. | `false` |
| `SGLANG_USE_QUACK_SWIGLU_GEMM` | On SM120 (RTX Blackwell), fuse SiLU-and-mul into the gate/up GEMM of unquantized BF16 dense MLPs that dispatch through `DualGemm`. Deterministic inference, on-policy RL, torch.compile, LoRA and sequence parallelism keep the unfused path. | `false` |
| `SGLANG_BEAM_SHARED_CONTEXT_KERNEL` | The kernel of shared-context beam attention (`SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION=1`). `default` and `split_kv` (splits each prompt across CTAs) launch once per beam width in a batch; their beam decode graphs replay only batches of `SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH`. `variable_width` launches once for any mix of beam widths, so with `SGLANG_ENABLE_BEAM_DECODE_GRAPH` any batch of beam requests replays, padded to the next captured size (sizes count rows, one per beam). It captures a graph at every decode graph size, so graphs take more memory (14.8 GB vs 5.5 GB measured with a trie head), and beams near a tie can differ from `default`'s. `variable_width_stream_k` shares a batch's attention work evenly over the GPU, which helps when one or two long-prompt requests decode alone; a request's beams can differ from one batch to another. Any other value stops the server at startup. | `default` |
| `SGLANG_USE_BEAM_FAST_VOCAB_SELECTION` | Beam search on a model without a trie: a faster selection of each step's candidates from the whole vocabulary. It normalizes each row's logits with the row logsumexp kernel and takes the per-row top-k in the logits' dtype, instead of `torch.logsumexp` and a top-k on an fp32 copy of the logits. Decode batches that hold only beam requests and run shared-context attention then return their logits in the LM head's dtype, without the fp32 copy (not with tensor parallelism or logit softcapping). Same candidates. A score can differ in its last fp32 bits, so beams with nearly equal scores may swap; which of several tokens with equal logits comes first is left to `torch.topk`. Set to `false` for the previous selection and the fp32 copy. | `true` |
| `SGLANG_ENABLE_GDN_REPLAYSSM_VERIFY_CUDA` | Run the GDN ReplaySSM target verify of batches over 8 requests (using the padded graph batch size during CUDA graph replay) in a tcgen05 CUDA kernel instead of the Triton kernel. Applies on SM100 and SM103 with `--enable-linear-replayssm-spec`, bf16 activations and SSM state, head dim 128, a 16-entry ring and at most 4 draft tokens. Other GPUs and layouts keep the Triton kernel. The CUDA kernel also reads the low bf16 parts of the ring, which the Triton kernel skips. Outputs match the Triton kernel to a tolerance, not bit for bit. | `false` |

## Deterministic Inference

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_ENABLE_DETERMINISTIC_INFERENCE` | Deterministic inference (fixed reduction/accumulation order). Set from `--enable-deterministic-inference` at launch; setting it directly has no effect on SRT servers. | `false` |
| `SGLANG_USE_1STAGE_ALLREDUCE` | Use the 1-stage all-reduce kernel on AMD (deterministic, fixed accumulation order). If unset, it is auto-enabled when deterministic inference is on. | `false` |
| `SGLANG_ENABLE_PCIE_IPC_ALLREDUCE` | Use FlashInfer's PCIe-IPC all-reduce on switch-free intra-node hosts (no NVLink, no multicast), where the other custom all-reduce backends do not apply. Serves bf16 decode reductions that fit the workspace bound; everything else stays on NCCL. Left off under deterministic inference. | `false` |
| `SGLANG_PCIE_IPC_MAX_NUMEL` | Elements the PCIe-IPC workspace is sized for; it cannot grow after construction. `0` derives it from the widest decode batch the runner captures for. Raising it hands larger reductions to the kernels, at roughly `2 * world_size * max_numel * itemsize` bytes per rank. | `0` |
| `SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE` | FlashInfer prefill split-tile size for deterministic attention. | `4096` |
| `SGLANG_FLASHINFER_DECODE_SPLIT_TILE_SIZE` | FlashInfer decode split-tile size for deterministic attention. | `2048` |
| `SGLANG_TRITON_DECODE_SPLIT_TILE_SIZE` | Triton decode split-tile size for deterministic attention. | `256` |

## Speculative Decoding & Overlap

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` | Plan the next step on a separate stream to overlap with the current step (Overlap Spec V2). | `false` |
| `SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND` | Skip draft_extend while adaptive spec is at steps=0; saves a draft forward but the draft KV goes stale. | `false` |
| `SGLANG_SANITIZE_NAN_LOGITS` | Sanitize NaN logits before sampling kernels and emit a throttled warning. | `false` |

## EPLB (Expert Parallel Load Balancing)

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR` | Output directory for the expert-distribution recorder. | `/tmp` |
| `SGLANG_LOG_EXPERT_LOCATION_METADATA` | Log expert-location metadata. | `false` |
| `SGLANG_EXPERT_LOCATION_UPDATER_LOG_INPUT` | Log inputs to the expert-location updater. | `false` |
| `SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS` | Log metrics from the expert-location updater. | `false` |

## AMD & ROCm

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_USE_AITER_AG` | Use the custom all-gather of the ROCm custom all-reduce communicator: AITER's, or carv2's on gfx1250 SPX TP2/TP4. Set to `false` to send all-gathers to RCCL. | `true` |
| `SGLANG_AITER_CAPTURE_COPY_IN` | Under CUDA-graph capture, stage the AITER custom all-gather and reduce-scatter inputs through the pre-registered IPC buffer instead of registering the graph-pool tensors. The registered path can let peers read stale data on replay (NaN in DeepSeek-V4.1 DP attention + TP MoE decode on MI355X); the DeepSeek-V4.1 MI355X DP-attention recipe sets it to `true`. | `false` |
| `SGLANG_USE_AITER_UNIFIED_ATTN` | Use the AITER unified attention kernel. | `false` |
| `SGLANG_USE_AITER_FP8_PER_TOKEN` | Use AITER FP8 per-token quantization. | `false` |
| `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION` | Use an explicitly passed `--mem-fraction-static` as-is on AITER with context length above 8192, instead of scaling it by 0.85 to reserve non-static attention workspace. Skipping the reserve can OOM long-context serving; set it only when the scaled fraction is too small to hold the model weights. | `false` |
| `SGLANG_USE_HIP_K3_KDA_FUSED_BACKEND` | Which fused KDA decode kernel Kimi-K3 uses on ROCm: `gfx950` runs SGLang's HIP kernel (gfx950 only, FP32 recurrent state), `aiter` runs the FlyDSL fused boundary (FP32 state; also BF16 once AITER ships ROCm/aiter#6026, unless `SGLANG_USE_HIP_K3_FLYDSL_SOURCE=sglang`). Any other value keeps the unfused KDA decode. Both backends fall back to the unfused path for inputs they do not cover. | `gfx950` |
| `SGLANG_USE_HIP_K3_FLYDSL_SOURCE` | Which FlyDSL module backs `SGLANG_USE_HIP_K3_KDA_FUSED_BACKEND=aiter`: `sglang` or `aiter` pin one; `auto` prefers SGLang's vendored copy (FP32 state only), and binds AITER's (ROCm/aiter#6026) when the vendored copy is missing or the pool's state dtype is one only AITER's takes, such as BF16. Other values raise an error. | `auto` |
| `SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK` | On gfx942, run dense block-FP8 linears with the AITER CK blockscale GEMM instead of the AITER Triton one for faster decode. Accuracy differences depend on the evaluation setting: Qwen3-32B-FP8 is 1 point lower on 8-shot GSM8K with 512 output tokens, but only 0.26 points lower with 5 shots and 2048 output tokens, with MMLU unchanged (see [#43526](https://github.com/sgl-project/sglang/issues/43526)). Set to `false` to use Triton. | `true` |
| `SGLANG_USE_AITER_MOE_GU_ITLV` | Select the AITER MoE gate/up tile layout: `true` interleaves, `false` uses the separated layout. | `true` |
| `SGLANG_AITER_FUSE_RMSNORM_PAD` | Fuse the residual-add + RMSNorm + zero-pad triplet before the MoE block via the AITER Triton kernel (TP=1, post-attention layernorm path only). | `false` |
| `SGLANG_AITER_KV_CACHE_LAYOUT` | Physical layout for the MHA KV cache on AITER: `nhd` or `vectorized_5d` (SHUFFLE layout enabling pa_decode_gluon). | `nhd` |
| `SGLANG_AITER_PAGED_PREFILL_ASM` | Let gfx950 fp8 hd256 chunked prefill read the KV pool in place through AITER's paged-varlen ASM kernel, instead of gathering the prefix into a contiguous buffer first. The ASM kernel is compiled for a 4D LINEAR `[N, 64, H, D]` KV cache, so it serves `--page-size 64` on the NHD pool and nothing else; at any other page size this variable has no effect whichever way it is set. Where it does apply, the gain grows with context and is flat to marginally negative at moderate ISL, so set it to `false` for workloads that are not long-context. | `true` |
| `SGLANG_AITER_DECODE_PARTITION_BUCKETS` | Launch AITER `paged_attention_ragged` decode with fewer partitions for batches of short requests, through one decode CUDA graph per sequence-length bucket. Set to `false` to keep `max_num_partitions` for every decode. | `true` |
| `SGLANG_ROCM_FUSED_DECODE_MLA` | Use the fused decode MLA kernel on ROCm. | `false` |
| `SGLANG_ROCM_DISABLE_LINEARQUANT` | Disable linear-layer quantization on ROCm. | `false` |
| `SGLANG_HACK_FLASHMLA_BACKEND` | DeepSeek-V4 HIP decode attention kernel: `auto` takes aiter's gluon sparse kernel on gfx950 and the tilelang partial + combine elsewhere; `aiter_sparse`, `tilelang`, `triton`, `torch`, `comparison` or `unified_kv_triton` force one. | `auto` |
| `SGLANG_ROCM_K3_FUSE_KDA_INPROJ` | Kimi-K3 on ROCm: fold the KDA `[f_a\|b]` tail into the wide `[q,k,v,g]` projection so the whole input projection is one GEMM. Applies to unquantized weights only; falls back to the split projection otherwise. | `true` |
| `SGLANG_ROCM_K3_FUSE_KDA_INPROJ_MAX_TOKENS` | Token count above which `SGLANG_ROCM_K3_FUSE_KDA_INPROJ` stops applying and the split projection runs instead. The merged shape is only faster while the projection is bandwidth bound. | `256` |
| `SGLANG_ROCM_GDN_ONLINE_MXFP4` | On gfx95x with `SGLANG_USE_AITER=1`, quantize the BF16 GDN `in_proj_qkvz` and `out_proj` of a quantized Qwen3.5 / Qwen3.8 checkpoint (for example Quark MXFP4) to MXFP4 after load. A BF16 checkpoint keeps its BF16 projections. Projections with N or K not a multiple of 256 stay BF16. Batches of up to 64 rows run the AITER preshuffled MXFP4 GEMM if AITER has a tuned config for the shape. All other batches run the ASM `gemm_a4w4`. Set to `0` to keep the BF16 projections. | `true` |

## NPU (Ascend)

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT` | Disable ACL-format weight conversion on NPU. | `false` |
| `SGLANG_NPU_USE_MULTI_STREAM` | Use multiple streams on NPU. | `false` |
| `SGLANG_NPU_USE_MLAPO` | Use the MLAPO path on NPU. | `false` |
| `SGLANG_NPU_FORWARD_NATIVE_GELUTANH` | Use the native gelu-tanh activation forward (for Skywork-Reward-Gemma-2-27B-v0.2). | `false` |
| `SGLANG_NPU_FORWARD_NATIVE_GEMMA_RMS_NORM` | Use the native Gemma RMSNorm forward (for Skywork-Reward-Gemma-2-27B-v0.2). | `false` |
| `SGLANG_NPU_ENABLE_STATIC_KERNEL` | Compile static-shape kernels for the captured decode buckets. Requires `--enable-torch-compile` and decode graph capture, and `LOCAL_WORLD_SIZE` on more than one rank. Off by default because it adds a large startup cost. | `false` |
| `SGLANG_USE_AG_AFTER_QLORA` | Delay all-gather until after QLoRA for better DeepSeek V3.2 performance. | `false` |
| `SGLANG_EXPERIMENTAL_LORA_OPTI` | Master switch for the experimental TRT-LLM LoRA fast path. When off, all fine-grained opt switches read false. | `false` |
| `SGLANG_ENABLE_LORA_DUAL_GRAPH` | With the `triton_v2` LoRA backend, also capture a base-only decode CUDA graph next to the adapter graph for every batch size, so adapter-free batches replay the base-only graph. Two graphs per batch size; check the serving command with the `sglang-multi-graph-check` skill before enabling. | `false` |
| `SGLANG_ZBAL_LOCAL_MEM_SIZE` | Local memory size for the ZBAL (zero-buffer accelerate library) path (NPU only). | `0` |
| `SGLANG_ZBAL_BOOTSTRAP_URL` | Bootstrap URL for the ZBAL path (NPU only). | `""` |

## Apple Silicon (MLX / MPS)

These variables configure the SRT MLX backend. SGLang Diffusion uses PyTorch
MPS and does not read them.

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_USE_MLX` | Use the MLX backend on Apple Silicon. | `false` |
| `SGLANG_MLX_USE_CUSTOM_ROPE` | Use the custom RoPE kernel on MLX. | `false` |
| `SGLANG_MLX_FUSE_SWIGLU` | Fuse the SwiGLU activation on MLX. | `false` |
| `SGLANG_MLX_CLEAR_CACHE_STEPS` | Number of decode steps between `mx.clear_cache()` calls. `0` disables cache clearing. | `256` |

## Multimodal (VLM)

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_VLM_CACHE_SIZE_MB` | Size (MB) of the VLM feature cache. | `100` |
| `SGLANG_IMAGE_MAX_PIXELS` | Maximum number of pixels per image before resizing. | `12845056` |
| `SGLANG_RESIZE_RESAMPLE` | Resampling filter used when resizing images (e.g. `bilinear`, `bicubic`). | `""` |
| `SGLANG_MM_RS_THREADS` | Thread count of the Rust multimodal preprocessing pool (decode, resize, patchify, hash). | `min(8, CPU cores)` |
| `SGLANG_MM_SKIP_COMPUTE_HASH` | Skip computing multimodal-item hashes. | `false` |
| `SGLANG_FORCE_MM_KV_NAMESPACE` | Name every media identity of a request in its KV namespace, so requests share KV only with identical media lists. | `false` |
| `SGLANG_MM_AVOID_RETOKENIZE` | For pre-tokenized (list[int]) multimodal prompts, preserve the user's original tokens to avoid retokenization drift. | `true` |
| `SGLANG_VIT_ENABLE_CUDA_GRAPH` | Capture the vision encoder (ViT) in a CUDA graph. | `false` |
| `SGLANG_USE_IPC_POOL_HANDLE_CACHE` | When CUDA IPC multimodal feature transport is selected, reuse mappings to its existing bounded pool. This does not enable CUDA IPC transport or reserve another pool. | `true` |
| `SGLANG_MM_FEATURE_CACHE_MB` | Size (MB) of the multimodal feature cache. | `1024` |
| `SGLANG_MM_ITEM_MEM_POOL_RECYCLE_INTERVAL_SEC` | Interval (seconds) for recycling the multimodal-item memory pool. | `0.05` |

## Encoder / EPD (Multimodal Disaggregation)

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_ENCODER_MM_RECEIVER_MODE` | Encoder receiver selection used by EPD paths: `http` or `grpc`. | `http` |
| `SGLANG_ENCODER_GRPC_TIMEOUT_SECS` | gRPC timeout (seconds) for encoder communication. | `60` |
| `SGLANG_ENCODER_RECV_TIMEOUT` | Encoder receive timeout (seconds). | `180.0` |
| `SGLANG_ENCODER_SEND_TIMEOUT` | Encoder send timeout (seconds). | `180.0` |
| `SGLANG_ENCODER_HTTP_TIMEOUT` | Encoder HTTP timeout (seconds). | `1800.0` |
| `SGLANG_ENCODER_REQ_TIMEOUT` | Encoder per-request timeout (seconds). | `180.0` |
| `SGLANG_ENCODER_DISPATCH_MIN_ITEMS` | Minimum items before the encoder dispatches a batch. | `2` |
| `SGLANG_ENCODER_MAX_BATCH_SIZE` | Maximum encoder batch size. | `8` |
| `SGLANG_ENCODER_PREPROC_WORKERS` | Number of encoder preprocessing workers. | `8` |
| `SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU` | Run the image processor on the GPU. | `false` |
| `SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL` | EncoderBootstrapServer health-check interval (seconds). `0` disables it. | `10.0` |
| `SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT` | EncoderBootstrapServer health-check timeout (seconds). | `2.0` |
| `SGLANG_EMBEDDING_POOL_SIZE_MB` | Persistent receiver-side GPU embedding pool size (MB) for Mooncake EPD transport. `0` disables (per-request register/deregister). | `4096` |
| `SGLANG_ENCODER_DP_WORKER_MAX_INFLIGHT` | Maximum in-flight requests per encoder DP worker. | `64` |
| `SGLANG_BACKUP_PORT_BASE` | Base port for elastic-EP backup ports. | `10000` |

## HTTP & gRPC Server

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_ADMIN_API_KEY` | The admin API key when `--admin-api-key` is not given (the flag wins). The bundled clients (`sglang.profiler`, `server_traffic`, `send_one`, `configure_logging`, ...) send it to the admin endpoints too. | Not set |
| `SGLANG_TIMEOUT_KEEP_ALIVE` | Seconds an idle HTTP/1.1 keep-alive connection stays open. Keep it above the idle timeout of every client pool and load balancer in front of the server, so they close first; a client that reuses a connection the server has just closed gets a broken pipe. With `--enable-http2` (Granian) it applies only when set. | `75` |
| `SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT` | Uvicorn multiprocess supervisor per-worker health-check interval (seconds). | `10` |
| `SGLANG_HTTP_SERVER_APP_PATH` | ASGI import string (`module:attr`) that Uvicorn and Granian worker processes load when `--tokenizer-worker-num` is greater than 1. Point it at an app that extends the SGLang app with extra routes. | `sglang.srt.entrypoints.http_server:app` |
| `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION` | Have the `/health` endpoint run a generation as part of the check. | `true` |
| `SGLANG_WARMUP_TIMEOUT` | If a warmup forward batch takes longer than this many seconds, the server crashes to avoid hanging. `-1` disables; increase (e.g. to 1800) to accommodate kernel JIT precompile. | `-1` |
| `SGLANG_GRPC_PORT` | Port for the native gRPC server (`sglang.api.v1`); requires the Rust server (`SGLANG_RUST_SERVER=1`). | Not set |

## NUMA & CPU

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_NUMA_BIND_V2` | Select the NUMA binding implementation. `true` uses a pre-launch `numactl` wrapper; `false` binds in the worker process. This variable does not enable or disable NUMA binding. | `true` |
| `SGLANG_AUTO_NUMA_BIND` | Automatically detect each NVIDIA GPU's local NUMA node and bind its worker when `--numa-node` is not specified. Without `CAP_SYS_NICE`, only CPU affinity is set. Set to `false` to leave workers unbound; an explicit `--numa-node` takes precedence. | `true` |
| `SGLANG_CRASH_ON_NUMA_BIND_FAILURE` | Crash if NUMA binding fails instead of warning. | `false` |
| `SGLANG_DISABLE_THP` | Turn off transparent huge pages in each scheduler process (Linux, `prctl(PR_SET_THP_DISABLE)`; processes it starts inherit this). With THP on, a first touch of an eligible region zeroes a whole huge page in the faulting thread, and khugepaged collapses pages while holding the process's mmap lock. On kernels with 64K base pages (some Arm servers) a huge page is 512 MB, so either can stall a scheduler for tens of milliseconds, and with DP attention every rank waits for it. Also stops THP for host buffers SGLang marks `MADV_HUGEPAGE` (hugetlbfs pages from `SGLANG_HUGEPAGE_SIZE` are not affected). | `false` |

## Metrics

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_ENABLE_METRICS_DEVICE_TIMER` | Enable device-timer-based metrics. | `false` |
| `SGLANG_ENABLE_METRICS_DP_ATTENTION` | Enable data-parallel attention metrics. | `false` |

## External Models

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_EXTERNAL_MODEL_PACKAGE` | Python package providing external model implementations. | `""` |
| `SGLANG_EXTERNAL_MM_MODEL_ARCH` | External multimodal model architecture name. | `""` |
| `SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE` | Python package providing the external multimodal processor. | `""` |

## Plugin System

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_PLATFORM` | Platform plugin name to load. | `""` |
| `SGLANG_PLUGINS` | Comma-separated list of plugins to load. | `""` |
| `SGLANG_REQUIRED_PLUGINS` | Comma-separated list of SRT general plugin names (`sglang.srt.plugins`) that must load and apply their hooks; aborts startup on failure. | `""` |
| `SGLANG_NVIDIA_MEGAKERNEL_SLOTS` | Read by the NVIDIA megakernel plugin, not by SGLang. A comma-separated slot list that replaces the plugin's default slot policy; an empty value runs the stock paths. Unset keeps the plugin default. | Unset (plugin default) |
