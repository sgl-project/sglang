---
title: "SGLang HiCache Best Practices"
metatags:
    description: "HiCache configuration guide: memory layout, prefetch policies, PD disaggregation, HF3FS and Mooncake deployment, custom storage backends."
---
## Why HiCache Matters

SGLang HiCache extends the traditional RadixAttention with a three-tier hierarchical KV caching system that dramatically improves performance for long-context and multi-turn conversation scenarios. By intelligently managing KV caches across GPU memory, host memory, and external storage backends, HiCache addresses the fundamental capacity bottleneck that limits cache hit rates in conventional systems.

<Note>
L1 and L2 are private to a single inference instance; only L3 can be shared. Host memory cannot be pooled across instances or across hosts, not even for two instances on the same node. Raising `--hicache-ratio` or `--hicache-size` only enlarges the instance's own private L2. Cross-instance reuse is the job of L3, which needs `--hicache-storage-backend` and a backend configured for the scope you want: the `file` backend defaults to the node-local `/tmp/hicache`, whereas `mooncake`, `hf3fs`, `nixl` and `aibrix` reach cluster scope when every instance shares the same namespace. See [Tier Sharing Scope](/docs/advanced_features/hicache_design#tier-sharing-scope).
</Note>

## Configuration Guidelines

## Core HiCache Parameters

```bash Command
# Essential HiCache flags
--page-size 64                        # Page size for cache management
--enable-hierarchical-cache           # Enable HiCache
--hicache-ratio 2                     # Host memory ratio (2x GPU memory)
--hicache-size 100                    # Host memory size in GBs, will override the above ratio
--hicache-io-backend kernel           # The I/O backend of moving data between CPU and GPU
--hicache-write-policy write_through  # Cache write policy from GPU to CPU
--hicache-storage-backend             # Optional storage backend (e.g., hf3fs, mooncake, etc.)
```

Notes:

- Besides configuring `--hicache-storage-backend` at startup, SGLang also supports **runtime attach/detach** of the HiCache storage backend (no restart required) via HTTP admin endpoints. See [Runtime Attach/Detach HiCache Storage Backend](./hicache_storage_runtime_attach_detach).
- Hybrid Mamba/GDN/KDA models keep a second host pool for recurrent states next to host KV. It is sized from the device Mamba pool (by `--hicache-ratio`, or by the device-byte split of `--hicache-size`), so with a small `--max-mamba-cache-size` it holds far fewer states than host KV holds requests and fills first. When it is full, its LRU drops the oldest states, and a prefix whose KV is still on host cannot be matched again until a request recomputes it. Watch `sglang:hicache_host_mamba_used_states` against `sglang:hicache_host_mamba_total_states`, and raise the ratio if the pool runs full.

## HiCache on Ascend NPU

When you enable HiCache on Ascend NPU, platform initialization selects `kernel_ascend` for I/O and resolves the host-memory layout by model. The generic CLI defaults are `kernel` for `--hicache-io-backend` and `page_first` for `--hicache-mem-layout`.

| Model | Layout when you omit `--hicache-mem-layout` | Layout when you specify `--hicache-mem-layout` |
| --- | --- | --- |
| DeepSeek-V4 | `page_first` | Keeps `layer_first`. All other values resolve to `page_first`. |
| Other models using the MLA backend | `page_first_kv_split` | `layer_first` and `layer_first_kv_split` resolve to `layer_first_kv_split`. All other values resolve to `page_first_kv_split`. |
| Other models | `page_first_direct` | All values resolve to `page_first_direct`. |

### Storage and Mamba state caching

The layout and storage backend combinations depend on the model and the features enabled. Leave `--hicache-storage-backend` unset for local L2 caching. For L3, see the configuration for the [local file backend](#deployment-with-local-filesystem-backends) or [Mooncake Store on Ascend](#deployment-with-mooncake-on-ascend-npu).

For Mamba state caching, SGLang includes an [NPU L2 test for Kimi-K3](https://github.com/sgl-project/sglang/blob/main/test/manual/hicache/test_npu_kimi_k3_hicache.py) and an [A3 file-backed L3 test for Qwen3.5-0.8B](https://github.com/sgl-project/sglang/blob/main/test/registered/npu/basic_function/HiCache/test_npu_hicache_mamba.py).

### Deployment with Mooncake on Ascend NPU

This example adds Mooncake Store as the L3 tier for a colocated SGLang service on A3 Series hardware. It uses a dedicated Store transfer engine with TENT and MemFabric `device_sdma`. Follow the [Ascend installation guide](/docs/hardware-platforms/ascend-npus/getting-started/installation#memfabric-hybrid) for the Mooncake MemFabric build, MemFabric-Hybrid, and the kernels for your device. Make sure each worker can load `libmf_smem.so` and `mooncake_master` is available on the master host.

When TENT is enabled, its configuration selects the active transport. For the 950PR/DT Series (A5) L3 configuration, see [HiCache with Mooncake storage in the DeepSeek-V4.1-Flash tutorial](/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/deepseek_v4.1_flash#hicache-with-mooncake-storage).

If SGLang is already running with HiCache and the Store transport environment configured, wait until the service is idle and the Store master is reachable, then [attach the L3 backend at runtime](./hicache_storage_runtime_attach_detach#3-2-attach-enable-a-storage-backend).

1. To enable L3 at SGLang startup, start the Store master before launching the workers. The address in `--rpc_address` is the listen address. Configure each worker with a reachable IP or hostname for the master and the same RPC port.

   ```bash
   mooncake_master --rpc_address=0.0.0.0 --rpc_port=50051
   ```

2. Before launching each SGLang worker, configure its Store transport. The A3 Series example uses `device_sdma`.

   ```bash
   export MC_USE_TENT=1
   export MC_TENT_CONF="/etc/sglang/memfabric_tent.json"
   export MF_PROTOCOL=device_sdma
   export MF_STORE_PROTOCOL=device_sdma
   export MF_TRANSFER_TIMEOUT=10000
   export SGLANG_HICACHE_MOONCAKE_REUSE_TE=0
   ```

   For a 950PR/DT Series (A5) deployment using URMA, replace the two protocol exports above.

   ```bash
   export MF_PROTOCOL=device_urma
   export MF_STORE_PROTOCOL=device_urma
   ```

   Both MemFabric configurations use `protocol` set to `ascend` in the Store JSON in step 3.

   Copy the [TENT JSON from the Mooncake transfer setup](/docs/advanced_features/pd_disaggregation#mooncake-backend-with-tent-and-memfabric) to `MC_TENT_CONF`. Set `rpc_server_hostname` to the worker's own reachable node or pod IP and make the file readable inside its runtime environment. For a colocated service, the JSON is the only part you need from that PD setup. `MF_STORE_PROTOCOL` selects the Store protocol and falls back to `MF_PROTOCOL` when unset. See the [Store environment variables](/docs/hardware-platforms/ascend-npus/reference/environment_variables#mooncake-store-for-hicache-l3).

3. Configure the Store connection and launch SGLang on each worker. Replace the model path, the master address, and the worker's own reachable IP with your deployment values. With `P2PHANDSHAKE`, clients exchange metadata directly. A nonzero `global_segment_size` lets SGLang workers contribute Store memory. SGLang divides this value by TP size × PP size for each scheduler rank, so size it for your parallelism and available host memory.

   ```bash
   L3_CONFIG='{"master_server_address":"192.0.2.10:50051","metadata_server":"P2PHANDSHAKE","protocol":"ascend","global_segment_size":"32gb","local_hostname":"192.0.2.11"}'

   sglang serve --model-path /path/to/model \
     --enable-hierarchical-cache \
     --hicache-io-backend kernel_ascend \
     --hicache-ratio 1.2 \
     --hicache-write-policy write_through \
     --hicache-storage-backend mooncake \
     --hicache-storage-prefetch-policy wait_complete \
     --hicache-storage-backend-extra-config "$L3_CONFIG" \
     --enable-cache-report \
     --enable-metrics
   ```

   The [colocated Kimi-K3 W4A8 test](https://github.com/sgl-project/sglang/blob/main/test/registered/npu/accuracy/kimi_k3/test_npu_kimi_k3_w4a8_32p_gpqa.py) uses these Store settings. The test sets `--hicache-mem-layout page_first` for Kimi-K3. Keep the layout and parallelism for your model and size `--hicache-ratio` and `global_segment_size` for your memory budget.

   SGLang selects the extra-config JSON if it sets `master_server_address` or `client_server_address`. Otherwise it loads the JSON file at `SGLANG_HICACHE_MOONCAKE_CONFIG_PATH` if set, then falls back to environment configuration such as `MOONCAKE_MASTER`. When the selected JSON omits `protocol`, SGLang reads `MOONCAKE_PROTOCOL`. For `local_hostname`, `MOONCAKE_LOCAL_HOSTNAME` takes priority, then `LOCAL_HOSTNAME`, then the JSON value.

4. Check the worker logs for `Mooncake store setup successfully` and `data_op_type=device_sdma`. On an idle test instance, warm a long shared prefix with repeated requests and wait for `sglang:backuped_tokens_total` to increase in `/metrics`. Call `POST /flush_cache?timeout=30` to clear the local cache, then send the same prefix to `/generate`. A positive `meta_info.cached_tokens_details.storage` confirms that the request restored tokens from L3.

## Key Configurations with Storage Backends Enabled

### Host Pool Sizing

```bash Command
# Recommended: size the host pool as a multiple of the GPU KV pool
--hicache-ratio 2
--hicache-size 0
```

Guidelines:

- Storage (L3) hits are staged in the host pool before being loaded to the GPU, so the host pool needs free room at the time of the hit.
- With `write_through`, every token cached on the GPU also keeps a host copy. Once the GPU pool is full, at most `host pool tokens - GPU pool tokens` is left for storage hits.
- If the host pool is not larger than the GPU pool, storage hits are dropped and the prompt is recomputed. `sglang:storage_prefetch_unfulfilled_tokens_total{reason="host_capacity"}` grows.
- `--hicache-size` sets the host pool in GB and overrides `--hicache-ratio`. If you set it, check that the host pool is larger than the GPU pool in tokens, as reported in the startup log.

### Memory Layout Optimization

```bash Command
# Page-first: Optimized for I/O efficiency with zero-copy (recommended with kernel backend)
--hicache-mem-layout page_first
# Page-first-direct: Optimized for direct I/O operations (Compatible with fa3 and same zero-copy performance as page_first)
--hicache-mem-layout page_first_direct
# Layer-first
--hicache-mem-layout layer_first
```
**Layout compatibility for the `kernel` and `direct` I/O backends**

- `page_first`: Only compatible with `kernel` I/O backend, automatically switches to `page_first_direct` with `direct` backend
- `page_first_direct`: Specifically designed for `direct` I/O backend with optimized memory organization

### Heterogeneous TP Support (GQA/MHA models)

HiCache storage supports cross-cluster KV reuse when different deployments use different TP sizes (for example, `tp=4` and `tp=8`) and share the same storage backend namespace.

Use `tp_lcm_size` in `--hicache-storage-backend-extra-config`:

```bash Command
# Example: heterogeneous TP = {4, 8}, so lcm = 8
--hicache-storage-backend-extra-config '{"tp_lcm_size": 8}'
```

Guidelines:

- Set `tp_lcm_size` to the least common multiple (LCM) of all TP sizes that will share the same HiCache storage.
- For MHA models with Mooncake and `page_head` layout, HiCache will split head shards based on `tp_lcm_size` to make keys reusable across heterogeneous TP deployments.
- If all clusters use the same TP size, this option is not needed.

### KV cache sharding with File storage

Use File storage with KV cache sharding on NVIDIA CUDA PD prefill workers with a single KV host pool. Configure plain TP for MLA or prefill attention CP for GQA. Both the default Rust radix tree and the Python radix tree support this setup. Replace `SHARED_HICACHE_PATH` with a directory accessible to every shard rank.

```bash Command
--enable-kv-cache-sharding \
--enable-hierarchical-cache \
--hicache-host-memory-mode cache \
--hicache-storage-backend file \
--hicache-storage-key-scheme unified \
--hicache-storage-backend-extra-config '{"file_storage_path":"SHARED_HICACHE_PATH"}'
```

KV-sharded File storage requires the `unified` key scheme, which selects the `page_unified` host layout and kernel I/O. Leave `max_size` and `min_free_space` disabled in both the extra config and environment on every worker sharing these files.

Unified keys identify layer and head chunks by their position in the model, so a page's new owner can read the same files. Sharded and unsharded workers using unified keys can share those files when their model identity, page size, KV dtype, and layer and head chunk boundaries match.

### KV cache sharding with Mooncake

Use Mooncake with KV cache sharding on NVIDIA CUDA PD prefill workers with a single KV host pool. Configure plain TP for MLA or prefill attention CP for GQA. Both the default Rust radix tree and the Python radix tree support this setup. Follow the service setup in [Deployment with Mooncake](#deployment-with-mooncake) and use these flags on the prefill worker.

```bash Command
--enable-kv-cache-sharding \
--enable-hierarchical-cache \
--hicache-host-memory-mode cache \
--hicache-io-backend kernel \
--hicache-storage-backend mooncake \
--hicache-storage-key-scheme unified
```

The unified key scheme selects the `page_unified` host layout. Each rank reads and writes only the pages it owns. Keys identify layer and head chunks by their position in the model, so a new owner can read the same objects. Sharded and unsharded Mooncake workers using unified keys can share objects when the model identity, page size, KV dtype, and layer and head chunk boundaries match.

Runtime attachment requires the `page_unified` layout, the `unified` key scheme, `cache` host memory mode, and a single KV host pool. Omit `tp_lcm_size`. Use the unified layer and head partition options when you need to configure chunk boundaries.

### Prefetch Policies

```bash Command
# Best-effort: Terminate prefetch when needed
--hicache-storage-prefetch-policy best_effort
# Wait-complete: Ensure complete prefetch, higher cache reuse
--hicache-storage-prefetch-policy wait_complete
# Timeout: Balance between completion and best-effort
--hicache-storage-prefetch-policy timeout
```

### Host Buffer Mode (`buffer_only`)

```bash Command
# Host memory is only a staging buffer between the GPU and the storage backend
--hicache-host-memory-mode buffer_only
--hicache-storage-backend mooncake     # required in buffer_only mode
```

With the default `--hicache-host-memory-mode cache`, the host pool is a persistent L2 tier.
With `buffer_only`, it only stages pages moving between the GPU and L3, so it can be much smaller (the default `--hicache-ratio` is 1.2 instead of 2.0).
Every reuse that misses the GPU pool is then served from L3.

**Anchor lock.** When an L3 hit is staged, the device prefix it extends (its anchor) is pinned from I/O commit until the request consumes the hit, so eviction cannot discard the anchor and waste the fetch.
`SGLANG_HICACHE_BUFFER_ANCHOR_LOCK_CAP` (default `0.5`) bounds the tokens these pins may hold on each rank:

```text
anchor_lock_cap_tokens = max(0, min(CAP * device_pool_tokens, device_pool_tokens - context_length))
```

- The startup log prints `BufferModePipeline anchor_lock_cap_tokens=N`. If it prints `anchor_lock_cap_tokens=0`, `--context-length` is as large as the device pool and no prefetch is pinned.
- When a new pin would exceed the cap, the prefetch waits if its anchor alone fits under the cap, or launches unpinned if it does not. Both cases log `HiCache anchor-lock cap reached ... parking` or `... launching unlocked`.
- `0` disables pinning.

Tuning:

- Pinned anchors are not evictable. With long contexts (hundreds of thousands of tokens) and high concurrency, the pins plus running chunked prefills can leave nothing evictable, and the scheduler fails with `Prefill out of memory` while every radix node is locked (`full_evictable_size_=0`, see [#45989](https://github.com/sgl-project/sglang/issues/45989)). Lowering the cap, for example to `0.2`, reduces how often this happens.
- A lower cap means more prefetches wait or launch unpinned. If `anchor-lock cap reached` warnings become frequent, the cap is too low for the workload.

### Integration with PD Disaggregation

HiCache works seamlessly with PD Disaggregation. You can choose between two configurations:

1. **Prefill-only HiCache**: Enable HiCache only on Prefill nodes, allowing KV cache sharing among Prefill instances
2. **Full HiCache with async offloading**: Enable HiCache on Prefill nodes and async KV cache offloading on Decode nodes, allowing Prefill nodes to reuse KV caches from Decode nodes in multi-turn dialogue scenarios

```bash Command
# Prefill node with HiCache enabled for cross-prefill sharing (ideal for SystemPrompt scenarios)
python3 -m sglang.launch_server \
  --model-path /xxx/DeepSeek-R1/ \
  --tp 8 \
  --host 0.0.0.0 \
  --port 10000 \
  --enable-metrics \
  --enable-cache-report \
  --mem-fraction-static 0.85 \
  --page-size 64 \
  --enable-hierarchical-cache \
  --hicache-ratio 2 \
  --hicache-size 0 \
  --hicache-mem-layout page_first_direct \
  --hicache-io-backend direct \
  --hicache-write-policy write_through \
  --hicache-storage-backend hf3fs \
  --hicache-storage-prefetch-policy wait_complete \
  --disaggregation-ib-device mlx5_0 \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend mooncake

# Decode node with async offloading enabled for KV cache reuse by Prefill (ideal for multi-turn conversations)
python3 -m sglang.launch_server \
  --model-path /xxx/DeepSeek-R1/ \
  --tp 8 \
  --host 0.0.0.0 \
  --port 10000 \
  --enable-metrics \
  --enable-cache-report \
  --page-size 64 \
  --hicache-ratio 2 \
  --hicache-size 0 \
  --hicache-mem-layout page_first_direct \
  --hicache-io-backend direct \
  --hicache-write-policy write_through \
  --hicache-storage-backend hf3fs \
  --hicache-storage-prefetch-policy wait_complete \
  --disaggregation-decode-enable-offload-kvcache \  # Enable async KV cache offloading in decode node
  --disaggregation-ib-device mlx5_0 \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake
```


### Deployment with Local Filesystem Backends

`file` is the minimal reference backend: unbounded, staged, serial file I/O.
For a local NVMe or filesystem tier use `fast_file`. It keeps the same on-disk
page format and adds direct host-buffer I/O for page-first layouts, parallel
reads, atomic page publication, and background LRU eviction:

```bash Command
python3 -m sglang.launch_server \
  --model-path MODEL_PATH \
  --enable-hierarchical-cache \
  --hicache-ratio 2 \
  --hicache-mem-layout page_first \
  --hicache-io-backend kernel \
  --hicache-write-policy write_through \
  --hicache-storage-backend fast_file \
  --hicache-storage-backend-extra-config \
  '{"file_storage_path":"/mnt/nvme/hicache","max_size":"3Ti","min_free_space":"4Ti","read_workers":8}'
```

Pages live below the storage root in a namespace derived from the model name,
parallel layout, and host pool layout, so one root can be shared by several
deployments. The root resolves exactly like the `file` backend's:
`SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR`, then the `file_storage_path`
extra-config key (`--file-storage-path`), then `/tmp/hicache`; the namespace
directory keeps its pages apart from `file` pages in the same root.
`max_size` bounds one namespace as tracked by one process (MLA ranks share a
namespace and rank 0 owns eviction); `min_free_space` is a floor for the whole
filesystem. Both are optional. Eviction state and the optional
`enable_metadata_cache` are process-local, and a completed write means close
plus rename rather than `fsync`. The module docstring of
`sglang/srt/mem_cache/storage/fast_file/fast_file_store.py` lists every
extra-config key.

### Deployment with HF3FS

Here is an example of deploying DeepSeek-R1 with HiCache-HF3FS. For more details, see the [HF3FS Documentation](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/hf3fs/docs/README.md).

```bash Command
python3 -m sglang.launch_server \
  --model-path /xxx/DeepSeek-R1/ \
  --log-level info \
  --tp 8 \
  --host 0.0.0.0 \
  --port 10000 \
  --enable-metrics \
  --enable-cache-report \
  --page-size 64 \
  --mem-fraction-static 0.85 \
  --enable-hierarchical-cache \
  --hicache-ratio 2 \
  --hicache-size 0 \
  --hicache-mem-layout page_first_direct \
  --hicache-io-backend direct \
  --hicache-write-policy write_through \
  --hicache-storage-backend hf3fs \
  --hicache-storage-prefetch-policy wait_complete \
```

### Deployment with Mooncake

Here is an example of deploying Qwen3-235B-A22B-Instruct-2507 with Mooncake. For more details, see the [Mooncake Documentation](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/mooncake_store/README.md).

```bash Command
# Set Mooncake environment variables
export MOONCAKE_TE_META_DATA_SERVER="http://127.0.0.1:8080/metadata"
export MOONCAKE_GLOBAL_SEGMENT_SIZE=816043786240
export MOONCAKE_PROTOCOL="rdma"
export MOONCAKE_DEVICE="$DEVICE_LIST"
export MOONCAKE_MASTER=127.0.0.1:50051

# Launch SGLang server with Mooncake backend
python3 -m sglang.launch_server \
  --model-path $MODEL_PATH \
  --tp 8 \
  --page-size 64 \
  --enable-hierarchical-cache \
  --hicache-ratio 2 \
  --hicache-mem-layout page_first_direct \
  --hicache-io-backend direct \
  --hicache-storage-backend mooncake \
  --hicache-write-policy write_through \
  --hicache-storage-prefetch-policy timeout
```

#### Lending engine HBM to the pool

An engine can also lend the HBM it does not need for its own KV pool to Mooncake, so the prefix cache is pooled across engines. Set the same variable on every engine, prefill or decode:

```bash Command
export MOONCAKE_HBM_SEGMENT_SIZE=auto   # or bytes, "<n>gb", "<n>mb"
```

- An engine with a Mooncake storage backend (HiCache or the direct linker) mounts the lent HBM on its backend client; the backend config needs no extra key. An optional `hbm_segment_size` in that config overrides the variable for that engine.
- An engine without one, such as a PD decode worker, mounts it through a client of its own, which reads the pool from `MOONCAKE_MASTER`, `MOONCAKE_PROTOCOL` and `MOONCAKE_DEVICE`.
- `auto` lends the free memory beyond `total * (1 - mem_fraction_static)` after startup. Bound the engine's own KV pool with `--max-total-tokens`, sized for its running requests at peak concurrency.

See [Lending engine HBM to the pool](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/mooncake_store/README.md#lending-engine-hbm-to-the-pool) for transports, requirements and sizing.


## Custom Storage Backend Integration

To integrate a new storage backend:

1. **Implement three core methods:**
   - `get(key)`: Retrieve value by key
   - `exists(key)`: Check key existence
   - `set(key, value)`: Store key-value pair

2. **Register your backend:** Add your storage backend to the HiCache [BackendFactory](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/backend_factory.py#L188)

The HiCache controller handles all scheduling and synchronization automatically.

### Dynamic Backend Loading

Alternatively, you can use dynamic loading to avoid hard-coding your backend in the repository:

```bash Command
python3 -m sglang.launch_server \
  --model-path your-model \
  --enable-hierarchical-cache \
  --hicache-storage-backend dynamic \
  --hicache-storage-backend-extra-config '{"backend_name":"custom_backend_name", "module_path": "your_module_path", "class_name": "YourHiCacheClassName"}'
```

**Configuration Parameters:**
- `--hicache-storage-backend`: Set to `dynamic`
- `--hicache-storage-backend-extra-config`: JSON configuration with:
  - `backend_name`: Custom backend identifier
  - `module_path`: Python module path to your implementation
  - `class_name`: Your HiCache implementation class name
  - `interface_v1`: 0 (disable) or 1 (enable) to control usage of batch_get_v1 and batch_set_v1 methods


## Community and Support

- **GitHub Issues**: Report bugs and feature requests
- **Slack Channel**: Join community discussions in #sgl-kv-cache-store
- **Documentation**: Refer to storage backend-specific guides

***
*This document will be continuously updated based on community feedback and new features. Contributions and suggestions are welcome!*
