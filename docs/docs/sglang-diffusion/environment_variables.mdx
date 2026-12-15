---
title: "Environment Variables"
description: "Configure SGLang diffusion behavior with environment variables."
---
## Runtime

| Environment Variable | Default | Description |
| --- | --- | --- |
| `SGLANG_EXTERNAL_MODEL_PACKAGE` | not set | Installed package that registers out-of-tree diffusion pipelines and component models. The package is imported once in every process. |
| `SGLANG_ADMIN_API_KEY` | not set | Admin API key used when `--admin-api-key` is not given. The admin endpoints (weight updates, LoRA loading, memory release and resume, profiling) answer HTTP 403 while neither is set. |
| `SGLANG_DIFFUSION_PLATFORM_OVERRIDE` | not set | Select `cpu`, `cuda`, `rocm`, `mps`, `npu`, `musa`, or an installed `sglang.multimodal_gen.platforms` entry-point name. XPU remains automatic-only. When unset, SGLang Diffusion detects installed platform plugins before trying built-in platforms. |
| `SGLANG_PLUGINS` | not set | Comma-separated allowlist for installed `sglang.multimodal_gen.plugins` hooks. When unset, all discovered diffusion hooks load. |
| `SGLANG_DIFFUSION_ATTENTION_CONFIG` | not set | Path to the mask-strategy configuration file for sliding tile attention (`sliding_tile_attn`). Other backends are configured with `--attention-backend-config`. |
| `SGLANG_DIFFUSION_STAGE_LOGGING` | false | Enable per-stage timing logs |
| `SGLANG_DIFFUSION_TORCH_PROFILER_DIR` | not set | Directory for the torch profiler traces of requests that ask for profiling (`profile` / `--profile`); it does not enable profiling by itself. Falls back to `SGLANG_TORCH_PROFILER_DIR`, then `./logs` |
| `SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING` | false | Allow HTTP inference requests to enable per-request torch profiling with `profile`, `profile_all_stages`, and `num_profiled_timesteps`. When unset, requests that set these fields are rejected with `400` so a client cannot make the server write profiler traces to disk. CLI and Python API profiling (`--profile`) is not affected. |
| `SGLANG_DIFFUSION_CACHE_ROOT` | `~/.cache/sgl_diffusion` | Root directory for cache files |
| `SGLANG_DIFFUSION_IPC_A2A` | `true` | Enable the dedicated CUDA-IPC path for eligible same-host, peer-accessible TP1 + two-rank Ulysses groups. Set `0` to disable this path. |
| `SGLANG_DIFFUSION_IPC_A2A_MULTI` | unset (automatic) | Select the copy engine for the plain Ulysses all-to-all. See [The Ulysses transport](/docs/sglang-diffusion/parallelism#the-ulysses-transport) for payload thresholds and overrides. Does not disable pipelined attention. |
| `SGLANG_DIFFUSION_IPC_A2A_TIMEOUT_MS` | `10000` | Peer-wait timeout in milliseconds. This is a hang backstop, not a per-step budget; raise it only for known long stalls such as layerwise offload. |
| `SGLANG_DIFFUSION_IPC_A2A_MAX_BUFFERS` | `16` | Maximum cached IPC staging-buffer shape pairs. Cap this for multi-resolution serving to bound permanent staging memory. |
| `SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS` | `-1` | Head groups for pipelining the Ulysses exchange against dense attention over the copy engine. `-1` picks the largest count that divides the heads per rank while each group still fills the GPU; `0` keeps the sequential exchange; `N` forces `N` groups. Results are bit-identical either way. |
| `SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT` | `true` | Exchange Ulysses Q/K/V in the attention backend's own operand format when it offers one (currently `fp8_fa_sm120`: E4M3, half the bytes). Results are bit-identical either way; set `0` to exchange BF16. |
| `SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_GPU` | true | MiniMax-H3 image: quantize and LANCZOS-resize the decoded canvas on the GPU when a request is smaller than the minimum generation area. The first request of each geometry checks the result against Pillow and falls back to Pillow on any difference. Set to `0` to always resize with Pillow on the host. The output is byte-identical either way. |
| `SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_THREADS` | `4` | Threads for the Pillow LANCZOS resize of MiniMax-H3 image output when it runs on the host (GPU resize disabled or not verified). The result is byte-identical for any value. |
| `SGLANG_USE_RUNAI_MODEL_STREAMER` | true | Use Run:AI model streamer for model loading |
| `SGLANG_DIFFUSION_PARALLEL_SAFETENSORS` | false | With `--direct-gpu-weight-loading`, read the DiT with srt's `parallel_safetensors` reader: `O_DIRECT` when the file is not cached, and on a single-node multi-GPU server each rank reads 1/N of every file and the slabs are all-gathered. Takes precedence over the Run:AI streamer; checkpoints that need a key filter keep the default reader. |
| `SGLANG_DIFFUSION_CONVROT_INT8_BACKEND` | `auto` | Kernel backend for `convrot_int8`: `auto` takes SGLang's JIT-compiled ConvRot ops where they build and run (CC 9.0, 10.0, 12.0, 12.1 with nvcc) and `comfy_kitchen` otherwise; `jit` or `comfy_kitchen` forces one. |
| `SGLANG_KITCHEN_INT8_MAX_ROWS` | `0` | Max activation rows per `convrot_int8` fused GEMM on the `comfy_kitchen` backend. `0` (default) issues one call; a positive value splits large-M GEMMs by rows. |
| `SGLANG_KITCHEN_INT8_MIN_SPLIT_N` | `8192` | Minimum output features before `convrot_int8` (`comfy_kitchen` backend) splits large-M GEMMs when `SGLANG_KITCHEN_INT8_MAX_ROWS` is positive. Narrow outputs stay as a single call. |

## Platform-Specific

### Apple MPS

| Environment Variable | Default | Description |
| --- | --- | --- |
| `SGLANG_USE_MLX` | not set | SRT only: enables the MLX serving backend. It has no effect on SGLang Diffusion, which uses PyTorch MPS. |

### ROCm (AMD GPUs)

| Environment Variable | Default | Description |
| --- | --- | --- |
| `SGLANG_USE_ROCM_VAE` | false | Use AITer GroupNorm in VAE for improved performance on ROCm |
| `SGLANG_USE_ROCM_CUDNN_BENCHMARK` | false | Enable MIOpen auto-tuning for VAE conv layers on ROCm |

### Quantization

| Environment Variable | Default | Description |
| --- | --- | --- |
| `SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND` | not set | Optional FlashInfer FP4 GEMM backend override for diffusion NVFP4. When unset, SGLang uses `flashinfer_trtllm` (`auto` on SM120 GPUs). |
| `SGLANG_DIFFUSION_ENABLE_W8A8_FP8_GEMM` | false | Experimental opt-in for fused W8A8 FP8 GEMM in diffusion weight-only FP8 linears. When disabled, FP8 weights are dequantized to the compute dtype before matmul. Enabling this dynamically quantizes activations to FP8 and may change output quality. |
| `SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION` | false | Enable Ascend MXFP8 FA for supported non-causal self-attention layers. Applies to online `MXFP8Config` and offline ModelSlim `W8A8_MXFP8` checkpoints. Unsupported calls continue to use the regular attention path. |
| `SGLANG_DIFFUSION_MXFP8_FA_HEAD_CHUNK_SIZE` | 4 | Maximum number of attention heads processed by each Ascend MXFP8 FA call. Smaller chunks may improve performance for large workloads but add kernel launches; the optimal value depends on the model and input shape. Set to 0 to disable head splitting. |

## Caching Acceleration

These variables configure caching acceleration for Diffusion Transformer (DiT) models.
SGLang supports multiple caching strategies - see [caching documentation](/docs/sglang-diffusion/caching-acceleration) for an overview.

### Cache-DiT Configuration

See [cache-dit documentation](/docs/sglang-diffusion/cache_dit) for detailed configuration.

| Environment Variable | Default | Description |
| --- | --- | --- |
| `SGLANG_CACHE_DIT_ENABLED` | false | Enable Cache-DiT acceleration |
| `SGLANG_CACHE_DIT_FN` | 1 | First N blocks to always compute |
| `SGLANG_CACHE_DIT_BN` | 0 | Last N blocks to always compute |
| `SGLANG_CACHE_DIT_WARMUP` | 4 | Warmup steps before caching |
| `SGLANG_CACHE_DIT_RDT` | 0.24 | Residual difference threshold |
| `SGLANG_CACHE_DIT_MC` | 3 | Max continuous cached steps |
| `SGLANG_CACHE_DIT_TAYLORSEER` | false | Enable TaylorSeer calibrator |
| `SGLANG_CACHE_DIT_TS_ORDER` | 1 | TaylorSeer order (1 or 2) |
| `SGLANG_CACHE_DIT_DMD` | false | Enable the DMD (Dynamic Mode Decomposition) calibrator (mutually exclusive with TaylorSeer) |
| `SGLANG_CACHE_DIT_DMD_HISTORY` | 6 | DMD snapshot window length (5-6 typical; needs >= 4 uniformly spaced snapshots, otherwise DMD falls back to TaylorSeer) |
| `SGLANG_CACHE_DIT_DMD_RANK` | 0 | DMD SVD truncation rank (0 = automatic) |
| `SGLANG_CACHE_DIT_DMD_RIDGE` | 1e-8 | DMD Tikhonov regularization added to the inverted singular values |
| `SGLANG_CACHE_DIT_DMD_SVD_PRECISION` | medium | DMD SVD precision (low/medium/high) |
| `SGLANG_CACHE_DIT_SCM_PRESET` | none | SCM preset (none/slow/medium/fast/ultra) |
| `SGLANG_CACHE_DIT_SCM_POLICY` | dynamic | SCM caching policy |
| `SGLANG_CACHE_DIT_SCM_COMPUTE_BINS` | not set | Custom SCM compute bins |
| `SGLANG_CACHE_DIT_SCM_CACHE_BINS` | not set | Custom SCM cache bins |

### Cache-DiT Secondary Transformer

For dual-transformer models (e.g., Wan2.2 with high/low-noise experts), these variables configure caching for the secondary transformer. Each falls back to its primary counterpart if not set.

| Environment Variable | Default | Description |
| --- | --- | --- |
| `SGLANG_CACHE_DIT_SECONDARY_FN` | (from primary) | First N blocks to always compute |
| `SGLANG_CACHE_DIT_SECONDARY_BN` | (from primary) | Last N blocks to always compute |
| `SGLANG_CACHE_DIT_SECONDARY_WARMUP` | (from primary) | Warmup steps before caching |
| `SGLANG_CACHE_DIT_SECONDARY_RDT` | (from primary) | Residual difference threshold |
| `SGLANG_CACHE_DIT_SECONDARY_MC` | (from primary) | Max continuous cached steps |
| `SGLANG_CACHE_DIT_SECONDARY_TAYLORSEER` | (from primary) | Enable TaylorSeer calibrator |
| `SGLANG_CACHE_DIT_SECONDARY_TS_ORDER` | (from primary) | TaylorSeer order (1 or 2) |
| `SGLANG_CACHE_DIT_SECONDARY_DMD` | (from primary) | Enable the DMD calibrator (mutually exclusive with TaylorSeer) |
| `SGLANG_CACHE_DIT_SECONDARY_DMD_HISTORY` | (from primary) | DMD snapshot window length |
| `SGLANG_CACHE_DIT_SECONDARY_DMD_RANK` | (from primary) | DMD SVD truncation rank (0 = automatic) |
| `SGLANG_CACHE_DIT_SECONDARY_DMD_RIDGE` | (from primary) | DMD Tikhonov regularization term |
| `SGLANG_CACHE_DIT_SECONDARY_DMD_SVD_PRECISION` | (from primary) | DMD SVD precision (low/medium/high) |

## Cloud Storage

These variables configure S3-compatible cloud storage for automatically uploading generated images and videos.

| Environment Variable | Default | Description |
| --- | --- | --- |
| `SGLANG_CLOUD_STORAGE_TYPE` | not set | Set to `s3` to enable cloud storage |
| `SGLANG_S3_BUCKET_NAME` | not set | The name of the S3 bucket |
| `SGLANG_S3_ENDPOINT_URL` | not set | Custom endpoint URL (for MinIO, OSS, etc.) |
| `SGLANG_S3_REGION_NAME` | Not set (boto3 resolves the region) | AWS region name |
| `SGLANG_S3_ACCESS_KEY_ID` | not set | Optional explicit access key ID. Leave both key variables unset to use Boto3's credential providers. |
| `SGLANG_S3_SECRET_ACCESS_KEY` | not set | Secret key for the explicit access key ID. Not needed for an IAM role. |

## CUDA Crash Debugging

These variables enable kernel API logging and optional input/output dumps around diffusion CUDA kernel call boundaries. They are useful when tracking down CUDA crashes such as illegal memory access, device-side assert, or shape mismatches in custom kernels.

| Environment Variable | Default | Description |
| --- | --- | --- |
| `SGLANG_KERNEL_API_LOGLEVEL` | `0` | Controls crash-debug kernel API logging. `1` logs API names, `3` logs tensor metadata, `5` adds tensor statistics, and `10` also writes dump snapshots. |
| `SGLANG_KERNEL_API_LOGDEST` | `stdout` | Destination for crash-debug kernel API logs. Use `stdout`, `stderr`, or a file path. `%i` is replaced with the process PID. |
| `SGLANG_KERNEL_API_DUMP_DIR` | `sglang_kernel_api_dumps` | Output directory for level-10 kernel API dumps. `%i` is replaced with the process PID. |
| `SGLANG_KERNEL_API_DUMP_INCLUDE` | not set | Comma-separated wildcard patterns for kernel API names to include in level-10 dumps. |
| `SGLANG_KERNEL_API_DUMP_EXCLUDE` | not set | Comma-separated wildcard patterns for kernel API names to exclude from level-10 dumps. |
