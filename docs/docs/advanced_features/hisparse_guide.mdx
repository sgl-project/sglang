---
title: "HiSparse: Hierarchical Sparse Attention"
metatags:
    description: "Use HiSparse hierarchical sparse attention to reduce decode GPU KV memory with CPU pinned host storage and PD disaggregation."
---

HiSparse reduces per-request GPU memory consumption during the decode phase by maintaining only a small "hot" KV buffer on GPU while keeping complete KV data in CPU pinned memory. Combined with PD disaggregation, it enables significantly higher decode concurrency.

> **Prerequisites**: HiSparse works with models that use **DeepSeek Sparse Attention (DSA)** architectures (e.g., DeepSeek-V3.2, GLM-5.1, GLM-5.3-Flash, and the DSA layers of Kimi-K3.1), **DeepSeek V4**, and **MiniMax M3**. These models natively select a subset of tokens for attention, making it possible to keep only the top-k KV on GPU while storing the full KV in host memory — without accuracy loss. Additionally, HiSparse currently requires **PD disaggregation mode** and is enabled on the **decode instance** only.

## Why HiSparse?

In long-context LLM inference, each decoding request holds a full-length KV cache on GPU, limiting the number of concurrent requests a decode instance can serve. HiSparse addresses this by:

- **Reducing GPU memory per request**: Each request occupies only a fixed-size device buffer (e.g., 4KB tokens) instead of the full sequence length.
- **On-demand swap-in**: A CUDA kernel dynamically loads the top-k most relevant KV entries from host memory based on attention scores.
- **Decode-side storage**: Enable HiSparse only on decode. Both instances must use compatible KV layouts.

## Design Overview

### Decode Workflow

Each decode step follows this flow:

1. **Forward decode** — generate the next token
2. **Top-k selection** — select the most relevant token positions via attention scores
3. **Swap-in** — the CUDA kernel loads top-k KV entries from host to device buffer:
   - *Short sequences* (`seq_len ≤ device_buffer_size`): fast path, all KV already in buffer
   - *Long sequences*: hit detection → LRU reordering → miss handling (host → device copy)
4. **Decode attention** — compute attention using the top-k device locations
5. **Eager backup** — asynchronously copy the previous token's KV from device to host

### PD Disaggregation Integration (Direct-to-Host)

In PD disaggregation mode, prefill transfers KV directly into decode's pinned host pool, without a temporary destination GPU KV buffer. Use a host-memory-capable transfer backend, such as NIXL or Mooncake with RDMA.

```
Prefill GPU  ──RDMA──▶  Decode Host Pool (CPU pinned memory)
                              │
                              ▼
                     alloc device buffer (4KB)
                              │
                              ▼
                     swap-in kernel (on-demand top-k)
```

For DeepSeek V4, the direct-to-host path writes only C4 KV into the decode host pool. The c4_indexer and C128 KV remain device-to-device transfers.

With hybrid DSA/KDA models such as GLM-5.3-Flash, decode stores DSA KV in the host pool and keeps KDA recurrent state on GPU.

## Server Arguments

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "33.33%"}} />
    <col style={{width: "33.33%"}} />
    <col style={{width: "33.33%"}} />
  </colgroup>
  <thead>
    <tr>
      <th>Argument</th>
      <th>Type / Default</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>{"--enable-hisparse"}</code></td>
      <td>flag; default: disabled</td>
      <td>Enable HiSparse on the decode instance</td>
    </tr>
    <tr>
      <td><code>{"--hisparse-config"}</code></td>
      <td>JSON string</td>
      <td>Configuration for HiSparse (see below)</td>
    </tr>
  </tbody>
</table>

### HiSparse Config Parameters

Pass as a JSON string via `--hisparse-config`:

<table style={{width: "100%", borderCollapse: "collapse", tableLayout: "fixed"}}>
  <colgroup>
    <col style={{width: "33.33%"}} />
    <col style={{width: "33.33%"}} />
    <col style={{width: "33.33%"}} />
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Type / Default</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>top_k</code></td>
      <td>int / 2048</td>
      <td>Number of topk entries</td>
    </tr>
    <tr>
      <td><code>device_buffer_size</code></td>
      <td>int / 2 × <code>top_k</code></td>
      <td>Number of token slots in the per-request GPU device buffer</td>
    </tr>
    <tr>
      <td><code>host_to_device_ratio</code></td>
      <td>int / 2</td>
      <td>Ratio of logical pool size to device pool size, determining host memory capacity</td>
    </tr>
    <tr>
      <td><code>swap_in_block_size</code></td>
      <td>int / 960</td>
      <td>CUDA thread-block size for the HiSparse swap-in kernel</td>
    </tr>
  </tbody>
</table>

Example: `--hisparse-config='{"top_k": 2048, "device_buffer_size": 6144, "host_to_device_ratio": 10, "swap_in_block_size": 960}'`

### Shared-index prefetch (automatic)

When a model reuses one anchor layer's top-k selection across a run of subsequent "skip" layers (DSA `index_topk_freq` / `index_topk_pattern`; native in GLM-5.2 as IndexShare), the working set of every skip layer is known the moment the anchor's index is computed. HiSparse exploits this automatically: the anchor's swap-in kernel records its miss plan (which host slots go to which device-buffer slots), and each skip layer replays that plan with a copy-only kernel issued ahead on a side stream, so the skip layers' host→device IO overlaps the intervening layers' compute instead of sitting on the decode critical path. The replay kernel uses a small fixed grid to keep its SM footprint low while overlapped.

The prefetch is enabled automatically for eligible models (no pipeline parallelism, no speculative decoding) and can be turned off for A/B comparison with `SGLANG_DISABLE_HISPARSE_PREFETCH=1`.

## Deployment

HiSparse currently requires **PD disaggregation mode** and is enabled only on the **decode instance**.

### Prefill Instance

```bash Command
python3 -m sglang.launch_server \
    --model-path /path/to/model \
    --trust-remote-code \
    --port 8000 --host 0.0.0.0 \
    --context-length 81920 \
    --chunked-prefill-size 65536 \
    --tp-size 8 --attn-dp-size 8 \
    --mem-fraction-static 0.85 \
    --disaggregation-mode prefill \
    --disaggregation-ib-device mlx5_0,mlx5_1,mlx5_2,mlx5_3 \
    --nnodes 1 --node-rank 0
```

### Decode Instance (with HiSparse)

```bash Command
python3 -m sglang.launch_server \
    --model-path /path/to/model \
    --trust-remote-code \
    --port 8000 --host 0.0.0.0 \
    --context-length 81920 \
    --tp-size 8 --attn-dp-size 8 \
    --mem-fraction-static 0.85 \
    --disable-radix-cache \
    --disaggregation-mode decode \
    --disaggregation-ib-device mlx5_0,mlx5_1,mlx5_2,mlx5_3 \
    --dist-init-addr 127.0.0.1:5757 \
    --nnodes 1 --node-rank 0 \
    --enable-hisparse \
    --hisparse-config='{"top_k": 2048, "device_buffer_size": 6144, "host_to_device_ratio": 10, "swap_in_block_size": 960}'
```

> **Note**: For DSA models, `--kv-cache-dtype` defaults to `auto`, which resolves to `fp8_e4m3` on SM100+ (Blackwell) and on MI355X (gfx950) with AITER enabled and the `triton` or `tilelang` DSA backends, and `bfloat16` elsewhere. Pass `--kv-cache-dtype bfloat16` to keep a BF16 KV cache. CUDA FP8 KPool models such as GLM-5.3-Flash require TileLang for both DSA phases with HiSparse; see [backend selection](#key-notes). DSA backend flags do not apply to DeepSeek V4, which uses its own `dsv4` attention backend.

### MiniMax M3

Dense-layer K/V and index K stay on GPU; sparse-layer K/V use host memory plus a GPU working set.

- Use TP 4 or greater, with the same TP size and PP 1 on both PD instances.
- Use `--attention-backend triton`, `--mm-attention-backend triton_attn`, `--disable-prefill-cuda-graph`, and `--disable-radix-cache`.
- Set `device_buffer_size` to at least 2048 in `--hisparse-config`; `top_k` does not override the model's selection width.
- PD retraction backup is not supported. Use `--num-reserved-decode-tokens` to reserve capacity for the expected output length.

### Kimi-K3.1

Only the DSA layers use HiSparse; the KDA recurrent state stays on GPU and is transferred as usual.

- Run the decode instance without `--dcp-size` and without `--disaggregation-decode-enable-radix-cache`; both are rejected with `--enable-hisparse`. The prefill instance must not use DCP either, since Mooncake cannot move KV from a DCP prefill to a non-DCP decode.
- The DSA backend resolves to `flashmla_kv`; `trtllm` is rejected.
- Use `--disaggregation-transfer-backend mooncake`. On hosts that mix InfiniBand and RoCE HCAs, list only one kind in `--disaggregation-ib-device`.
- DFLASH speculative decoding is supported up to block size 8 (`index_topk` 2048 times 8 draft tokens is the 16384-occurrence limit of the speculative swap kernel).

### Benchmark

```bash Command
python3 -m sglang.benchmark.server_traffic \
    --backend sglang \
    --dataset-path /path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
    --dataset-name random \
    --random-input 40000 \
    --random-output 20000 \
    --num-prompts 200 \
    --max-concurrency 200 \
    --request-rate 40 \
    --random-range-ratio 1.0 \
    --host 127.0.0.1 \
    --port 20000 \
    --model /path/to/model \
    --flush-cache \
```

### Key Notes

- Set `--enable-hisparse` only on decode.
- On the decode instance, `--enable-hisparse` is required for HiSparse; `--hisparse-config` is optional and falls back to the defaults listed above.
- On CUDA, BF16 DSA HiSparse defaults to `flashmla_sparse`. FP8 KPool models with tail columns, such as GLM-5.3-Flash (`index_kpool > 1`), default to `tilelang` for both phases; incompatible explicit choices fail during argument resolution. Other FP8 DSA models retain `flashmla_kv` defaults, except GLM DSA on SM120/SM121 without KPool tails, which defaults to `flashinfer_sparse_mla`. ROCm and XPU retain their platform-specific backend selection. Set `--dsa-prefill-backend tilelang --dsa-decode-backend tilelang` on both prefill and decode when serving a CUDA FP8 KPool model with HiSparse.
- For DeepSeek V4, DSA backend flags are not applicable. DeepSeek V4 uses the `dsv4` attention backend and `fp8_e4m3` KV cache by default.
- `host_to_device_ratio` should be configured based on the host machine's available memory. For example:
  - **~1 TB** host memory → `host_to_device_ratio: 5`
  - **~2 TB** host memory → `host_to_device_ratio: 10`

## Acknowledgments

We would like to thank the SGLang team and community for the implementation and generous support, especially Zhiqiang Xie, Zhangheng Huang, Tingwei Huang, Shangming Cai, Teng Ma, and many others. We also thank the Alibaba Cloud TairKVCache team and the AntGroup SCT Inference team for their valuable contributions.
