# Mooncake as L3 KV Cache

This document describes how to use Mooncake as the L3 KV cache for SGLang.

Related documentation:
* [Quick Start: SGLang HiCache with Mooncake Backend](https://kvcache-ai.github.io/Mooncake/getting_started/examples/sglang-integration/hicache-quick-start.html)
* [Complete Guide: SGLang HiCache with Mooncake Backend](https://kvcache-ai.github.io/Mooncake/getting_started/examples/sglang-integration/hicache-integration-v1.html)
* [Mooncake x SGLang HiCache System Design](https://kvcache-ai.github.io/Mooncake/design/hicache-design.html)
* [HiCache System Design and Optimization](https://docs.sglang.io/advanced_features/hicache_design.html)
* [SGLang HiCache with Mooncake Backend Benchmark](https://kvcache-ai.github.io/Mooncake/performance/sglang-hicache-benchmark-results-v1.html)

## About Mooncake

Mooncake aims to enhance the inference efficiency of large language models (LLMs), especially in slow object storage environments, by constructing a multi-level caching pool on high-speed interconnected DRAM/SSD resources. Compared to traditional caching systems, Mooncake utilizes (GPUDirect) RDMA technology to transfer data directly in a zero-copy manner, while maximizing the use of multi-NIC resources on a single machine.

For more details about Mooncake, please refer to [Mooncake project](https://github.com/kvcache-ai/Mooncake) and [Mooncake documents](https://kvcache-ai.github.io/Mooncake/).

### Mooncake & SGLang HiCache

Mooncake serves as a high-performance L3 storage backend for SGLang HiCache, enabling distributed KV cache storage across multiple servers with RDMA-accelerated data transfer. This integration addresses the capacity limitations of traditional GPU-only or GPU+CPU caching by providing virtually unlimited cache storage through a distributed memory pool.

When a cache miss occurs in L1 and L2, HiCache automatically fetches the required KV cache from Mooncake's distributed memory pool. The system uses intelligent prefetching strategies to minimize latency, and utilize RDMA technology and zero-copy technique to ensure high-bandwidth, low-latency data transfer between SGLang instances and Mooncake storage nodes.

**Key Advantages:**

- **Scalable Capacity**: Aggregate memory across entire clusters into large distributed pools.
- **Cache Sharing**: KV caches can be shared by all SGLang instances in the cluster.
- **RDMA Acceleration**: Direct memory access eliminates CPU overhead and reduces latency.
- **Zero Copy**: Direct data transfer between L2 and Mooncake without intermediate copying, maximizing throughput.
- **Fault Tolerance**: Distributed architecture provides resilience against individual node failures.

This integration is particularly valuable for production deployments involving long-context models, multi-turn conversations, and high-throughput serving scenarios where traditional caching approaches become capacity-constrained.

### Direct linker prefetch

Set common load options alongside Mooncake connection settings:

```bash
--enable-unified-cache-external-linker \
--unified-cache-external-linker-config '{"load_mode":"prefetch","prefetch_policy":"timeout","master_server_address":"HOST:50051"}'
```

`load_mode` defaults to `layer_wise`. Prefetch starts at `_prefetch_kvcache()` on
enqueue and reuses the load thread for concurrent requests. It supports
Full/SWA/Mamba within existing linker layout limits and requires PP=1.
All attention TP ranks read into private GPU slots; only complete KV confirmed
successful by every rank joins the radix tree. Failed reads fall back to recomputation.

With pipeline parallelism, use `layer_wise` in PD prefill mode. PP0 checks every
stage's objects for a batch of arriving requests with one query and forwards the
restorable prefix with each request, so every stage admits the same prefix. A
stage whose read fails reports the request through the pipeline, and every stage
aborts it. An offload is committed only after every stage has stored its part.

Set `prefetch_policy` in the same JSON:

- `best_effort`: use completed KV at admission; otherwise stop waiting and recompute.
- `wait_complete`: wait until every rank finishes.
- `timeout` (default): wait from the first blocked admission poll for
  `prefetch_timeout_base` + tokens / 1024 * `prefetch_timeout_per_ki_token` seconds.
  These JSON options default to 1 and 0.25 respectively.

Stopping the wait cancels queued reads. Running reads retain their private slots
until every rank stops writing, then discard them without publishing. Pending
slots count toward GPU capacity. Reset and shutdown drain reads before freeing slots.
The deprecated HiCache extra config is used only when linker JSON is omitted.

### Grouping layer reads

In `--unified-cache-external-linker-config`, `linker_load_layer_group` accepts
a fixed width (default `8`) or a nonempty list of positive integers for
layer-wise loads. The same schedule applies to memory and SSD reads. Smaller
early groups can unblock the forward pass sooner. Larger later groups can
reduce repeated file reads. Measure both layer waits and throughput on your
workload.

For example, `"linker_load_layer_group":[4,8,12]` on a 36-layer PP stage reads
groups of 4, 8, 12 and 12 layers. Each stage repeats the last width as needed
and clips the final group.

### Staged loads

Each load reads every page object's layers as separate ranges, one transfer per
page, layer and pool. Mooncake's NVLink transport serves each range at a fixed
cost of a few microseconds, which caps loads from peer HBM far below link
bandwidth. Set `linker_load_staging_mb` in the linker JSON to read whole objects
into a per-rank device buffer of that size and scatter their layers with one
kernel launch; both load modes use it. It requires protocol `nvlink`, the
transport for HBM segments that engines lend to the pool; RDMA loses only about
1.5x to per-range cost. Size it to the largest load you expect in one pass;
larger loads take several passes. The buffer is allocated after the KV pool and
is not counted in `--mem-fraction-static`, so lower that fraction to leave room
for it.

### Decode context parallelism (DCP)

Mooncake L3 supports DCP for one materialized MLA KV pool and optional KDA
state, using `layer_first`, `page_first`, or `page_first_direct`. GQA/MHA, other
host pools, split KV buffers, and separate KV scale buffers are not supported
with DCP.

DCP keys separate TP/DCP/PP/CP sizes and logical page sizes. With TP=4/DCP=2,
ranks 0 and 1 write two shards per page; ranks 2 and 3 read those same objects.
Use matching model settings. HiCache includes the server's resolved logical KV
dtype and any `storage_format_tag` in the model prefix, for both DCP and non-DCP
keys. FP8 E4M3 and E5M2 use different keys even when both are backed by `uint8`.
This works with the default Mooncake master
and leaves configured tenants unchanged. Existing keys become cold and are
repopulated; there is no fallback to untyped objects. Other format differences
still require different `extra_backend_tag` values.

### GPU staging capacity

For Linker deployments using a transport that stages GPU data through host memory
(such as TCP), set `local_buffer_size` in the SGLang Mooncake JSON configuration or
storage extra configuration. The value is a non-negative byte count and defaults
to 16 MiB. Size it for concurrent reads and writes, including large recurrent
state objects. This is per-client transient memory, separate from the shared
`global_segment_size`; include both in the host memory budget.

To keep the storage engine independent of a PD NVLink engine, set
`SGLANG_HICACHE_MOONCAKE_REUSE_TE=0`.

### Unified L3 keys (cross-TP/PP reuse)

With `--hicache-storage-key-scheme unified`, Mooncake stores each page as one
object per chunk: a layer range by kv-head group, holding both K and V, keyed
by its grid coordinates instead of by the writer's rank. Instances of one model
share the cache across attention-TP and PP splits when they set the same
`--hicache-storage-head-partition` and `--hicache-storage-layer-partition`, so
that every local shard tiles the shared chunk grid. The scheme pins
`--hicache-mem-layout page_unified` and `--hicache-io-backend kernel`, and a
page is a hit only when all of its chunks are present. It supports a single
MHA or MLA KV pool, and the sliding-window (SWA) sidecar of hybrid MHA models
such as GPT-OSS without pipeline parallelism. The hybrid namespace includes
the attention type (`full` or `swa`) because each pool numbers its layers from
zero. Single-pool keys keep their original encoding.
Other composite caches, speculative decoding, and DCP are not supported.

When each rank stores one chunk per pool and page, combining K and V halves
the object count compared with rank-suffix keys. Finer head or layer partitions
create more objects. Each object costs the Mooncake master about 1.5 KB of metadata.

### One Mooncake object per TP page (PiecePut)

When all attention TP ranks write the same pages, the Mooncake backend
can store each page in one object. Each rank writes its K/V range with
[`batch_piece_put`](https://github.com/kvcache-ai/Mooncake/pull/5806)
and restores both buffers from a single snapshot. The page becomes readable
when all ranges commit. This reduces primary KV keys by 75% at TP2, 87.5%
at TP4 and 93.75% at TP8. KV bytes and auxiliary objects are unchanged.

At attach time, all TP ranks write one temporary page at its actual size
and read back a marker. If the Store cannot allocate the combined page,
the whole group uses native keys before the first backup.

Prefill and decode workers derive keys from the loaded checkpoint, resolved
model settings (including RoPE), logical KV dtype and page format. A Hub
alias and a local HF `snapshots/<40-hex-commit>` path share pages when they
resolve to the same snapshot. A local `--revision` alone cannot identify
the weights. The backend uses native keys if it cannot verify the snapshot,
if a commit SHA conflicts with it, or if `--modelopt-quant` or
`--rl-quant-profile` is set.

PiecePut keys use `sglang-piece-v1:<digest>:<page_hash>`. Setting
`extra_backend_tag` to `team-a` adds a visible `team-a_` prefix for filtering
keys on the Master. Use distinct tags to separate deployments. Changing
`--served-model-name` alone does not separate PiecePut keys.

PiecePut is automatic for compatible deployments. Native and PiecePut keys
are separate, so switching formats causes cold misses. During a rolling
upgrade, add `"enable_pieceput": false` to `--hicache-storage-backend-extra-config`
on upgraded instances to keep using native keys. Remove the setting once
all instances sharing the cache are ready, including prefill and decode.

PiecePut requires 2–128 attention TP writers, a TCP or RDMA memory Store,
default placement (`replica_num=1`, `dfs_replica_num=0`) and equal-width K/V
in `page_first` or `page_first_direct`. Mamba is the only supported auxiliary
pool. Detach storage before adding pools to a shared layout.
The backend keeps native storage for incompatible bindings or layouts,
unverified weights, standalone or SSD storage, group semantics, MLA, sharded
or unified keys, split heads, pipeline or context parallelism, speculative
decoding and pools with additional scale buffers.

## Install Mooncake

**Method 1: with pip**

```bash
pip install mooncake-transfer-engine
```

**Method 2: from source**

Clone Mooncake project:

```bash
git clone https://github.com/kvcache-ai/Mooncake --recursive
```

Install dependencies:

```bash
cd Mooncake
bash dependencies.sh
```

Build the project:

```bash
mkdir build
cd build
cmake ..
make -j
```

Install Mooncake:

```bash
sudo make install
```

For more details, please refer to [Mooncake official installation guide](https://kvcache-ai.github.io/Mooncake/getting_started/build.html).

## Deployment

**Mooncake** is a distributed system that efficiently aggregates memory resources across multiple servers. It can also be deployed on a single server for simpler setups.

When integrated with **SGLang**, the system conceptually consists of four key components: `the master service`, `metadata service` (Optional), `store service`  (Optional), and the `SGLang server`. Among them, the `master service` and `metadata service` are responsible for object and metadata maintenance. The `store service` manages a contiguous memory segment that contributes to the distributed KV cache, making its memory accessible to both local and remote `SGLang servers`. Data transfer occurs directly between the `store service` and `SGLang servers`, bypassing the `master service`.

### Single Server Deployment

**Launch Mooncake `metadata service` (Optional):**

```bash
python -m mooncake.http_metadata_server --host 127.0.0.1
```

This service is responsible for centralized metadata management including internal connection status and related metadata.

Since Mooncake 0.3.14, the metadata server refuses to bind a non-loopback address (such as the default `0.0.0.0`) without an authentication token. Bind `127.0.0.1` for a single-server setup. For a multi-server setup, set the same `MC_METADATA_HTTP_TOKEN` on the metadata server and on every SGLang server and store service.

Deployment of the `metadata service` can be skipped in the following cases:
* Mooncake supports non-centralized metadata management via a P2P handshake mechanism to exchange metadata. When using this mode, deployment of the `metadata service` can be skipped.
* Mooncake also supports embedding `mededata service` into `master service`. In this case, only the `master service` needs to be started.

**Launch Mooncake `master service`:**

The `master service` orchestrates the logical storage space pool across the entire cluster, managing KV cache space allocation and eviction.

To start `mooncake_master`:

```bash
mooncake_master --eviction_high_watermark_ratio=0.95
```

To start `mooncake_master` with embedded `metadata service` (so that a separate `metadata service` deployment can be skipped):

```bash
mooncake_master --enable_http_metadata_server=true --http_metadata_server_port=8080 --eviction_high_watermark_ratio=0.95
```

**Understanding `eviction_high_watermark_ratio`:**

When a `PutStart` request fails due to insufficient memory, or when the eviction thread detects that space usage has reached the configured high watermark ratio, an eviction task is triggered to free up space by evicting a portion of objects.

Due to memory fragmentation, allocation failures may occur even when memory usage has not yet reached 100%. The actual threshold depends on the workload. This [benchmark document](https://kvcache-ai.github.io/Mooncake/performance/allocator-benchmark-result.html) provides memory allocation efficiency results under different scenarios. if excessive allocation failures are observed, consider lowering this parameter accordingly.

**Launch Mooncake `store service` (Optional):**

First, create and save a configuration file in JSON format. For example:

```json
{
    "local_hostname": "localhost",
    "metadata_server": "http://127.0.0.1:8080/metadata",
    "master_server_address": "127.0.0.1:50051",
    "protocol": "rdma",
    "device_name": "",
    "global_segment_size": "4gb",
    "local_buffer_size": 0
}
```

Note: If the `metadata service` is not deployed, set this field to:

```json
    "metadata_server": "P2PHANDSHAKE",
```

Then start the `store service`:

```bash
python -m mooncake.mooncake_store_service --config=[config_path] --port=8081
```

Mooncake `store service` configuration can also be provided via environment variables:

```bash
MOONCAKE_LOCAL_HOSTNAME="localhost" \
MOONCAKE_TE_META_DATA_SERVER="http://127.0.0.1:8080/metadata" \
MOONCAKE_MASTER="127.0.0.1:50051" \
MOONCAKE_PROTOCOL="rdma" \
MOONCAKE_DEVICE="" \
MOONCAKE_GLOBAL_SEGMENT_SIZE="4gb" \
MOONCAKE_LOCAL_BUFFER_SIZE=0 \
python -m mooncake.mooncake_store_service --port=8081
```

**Parameter Explanation:**

* `local_hostname`, `MOONCAKE_LOCAL_HOSTNAME`: The hostname of the `store service`.
* `metadata_server`, `MOONCAKE_TE_META_DATA_SERVER` : The network address of the `metadata service`. The default port is 8080. If the `metadata service` is not deployed, set this field to: `"metadata_server": "P2PHANDSHAKE"`.
* `master_server_address`, `MOONCAKE_MASTER`: The network address of the `master service`. The default port is 50051.
* `protocol`, `MOONCAKE_PROTOCOL`: The protocol used by Mooncake. Supported values are `"rdma"` or `"tcp"`, and `"nvlink"` for the EGM-backed pool described in [Host Memory Pooled over NVLink (EGM)](#host-memory-pooled-over-nvlink-egm). For optimal performance across nodes connected only by a network, `"rdma"` is recommended.
* `device_name`, `MOONCAKE_DEVICE`: The RDMA devices used by Mooncake. This field can usually be left empty, as Mooncake automatically discovers available NICs by default. This parameter is required only when the protocol is set to `"rdma"` **and** a specific set of NICs needs to be used. Example: `"device_name": "mlx5_0,mlx5_1"`. To list available devices, run `ibv_devices`. **Note:** If the environment variable `MC_MS_AUTO_DISC` is set to `1`, any `device_name` or `MOONCAKE_DEVICE` configuration will be overridden, and Mooncake will switch to auto-discovery mode.
  - For tensor parallel deployments where different ranks should use different devices, you can specify device configurations using JSON format:
    ```json
    {
    "device_name": "{0: \"ib0,ib1\", 1: \"ib2,ib3\", 2: \"ib4,ib5\"}"
    }
    ```
  - Or in environment variables:
    ```bash
    MOONCAKE_DEVICE="{\"0\": \"ib0,ib1\", \"1\": \"ib2,ib3\", \"2\": \"ib4,ib5\"}"
    ```
* `global_segment_size`, `MOONCAKE_GLOBAL_SEGMENT_SIZE`: The amount of memory contributed to the global memory pool. Accepts either bytes (integer) or a string with the `gb` suffix, e.g., `"4294967296"` or `"4gb"`. A larger value allows Mooncake to cache more KV tensors.
* `local_buffer_size`, `MOONCAKE_LOCAL_BUFFER_SIZE`: Local buffer is used to do request operations such as `Get` or `Put`. In this case, it is set to 0 because the instance functions solely as a storage server, contributing memory to the global pool without issuing any request operations.

**Important: Understanding Global Segment Size**

`global_segment_size` and `MOONCAKE_GLOBAL_SEGMENT_SIZE`: This parameter specifies the amount of memory each instance contributes to the distributed memory pool. The total memory available for KV cache storage across the cluster is the sum of the memory contributed by all instances.

Adjust this value according to system’s available memory and expected cache requirements.

Note: If `MOONCAKE_GLOBAL_SEGMENT_SIZE` is set to a non-zero value when starting the `SGLang server`, launching the `store service` can be skipped. In this case, the `SGLang server` also takes on the role of the `store service`, which simplifies deployment but couples the two components together. Users can choose the deployment approach that best fits their needs.

**Start the `SGLang server` with Mooncake enabled:**

There are three ways to configure Mooncake:

1. Via extra configuration passed through sglang parameters
2. Using JSON configuration files
3. Using environment variables

Mooncake loads configuration in the following priority order:

1. If Mooncake-specific options are provided in `--hicache-storage-backend-extra-config`, they are used first.
2. If not, Mooncake checks whether the environment variable `DEFAULT_MOONCAKE_CONFIG_PATH_ENV` is set, and loads the JSON config file from that path.
3. If neither of the above is provided, Mooncake falls back to environment variables.

For multi-node deployments that attach Mooncake at runtime via `PUT /hicache/storage-backend` (an admin endpoint: launch SGLang with `SGLANG_ADMIN_API_KEY=<key>` set or with `--admin-api-key <key>`, and send `Authorization: Bearer <key>`), omit `local_hostname` from the attach payload and set `MOONCAKE_LOCAL_HOSTNAME` (or `LOCAL_HOSTNAME`) per node before launching SGLang. Each rank resolves `local_hostname` from its own process environment instead of a shared default.

When loading from a JSON config file, `local_hostname` follows the same per-process precedence: `MOONCAKE_LOCAL_HOSTNAME`, then `LOCAL_HOSTNAME`, then the value in the JSON file, then `"localhost"`.

**Using extra-config of sglang arguments to configure Mooncake**

```bash
python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path] \
    --hicache-storage-backend-extra-config '{"master_server_address": "127.0.0.1:50051", "local_hostname": "localhost", "metadata_server": "http://127.0.0.1:8080/metadata", "global_segment_size": "4gb", "protocol": "rdma", "device_name": "", "tenant_id": "tenant-a"}'
```

**Using JSON file to configure Mooncake**

SGLang server can load Mooncake config from `SGLANG_HICACHE_MOONCAKE_CONFIG_PATH`.

```bash
export SGLANG_HICACHE_MOONCAKE_CONFIG_PATH=/sgl-workspace/sglang/benchmark/hicache/mooncake_config.json

echo '{
    "local_hostname": "localhost",
    "metadata_server": "http://127.0.0.1:8080/metadata",
    "master_server_address": "127.0.0.1:50051",
    "protocol": "rdma",
    "device_name": "",
    "global_segment_size": "4gb",
    "tenant_id": "tenant-a"
}' > ${SGLANG_HICACHE_MOONCAKE_CONFIG_PATH}

python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path]
```

**Using env variables to configure Mooncake**

```bash
MOONCAKE_TE_META_DATA_SERVER="http://127.0.0.1:8080/metadata" \
MOONCAKE_MASTER="127.0.0.1:50051" \
MOONCAKE_PROTOCOL="rdma" \
MOONCAKE_DEVICE="" \
MOONCAKE_GLOBAL_SEGMENT_SIZE="4gb" \
MOONCAKE_TENANT_ID="tenant-a" \
python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake\
    --model-path [model_path]
```

**Parameter Explanation:**

The Mooncake parameters used here are essentially the same as those configured for the `store service`.

In particular, for the `global segment size`, if at least one `store service` instance is running, this value can be set to `0`. In this case, the SGLang server will not contribute any memory to the system. Note that KV tensors stored in this contributed memory will be lost when the process exits; however, this will **not** cause any system errors.

**Important:** when `tp > 1`, each Tensor Parallel (TP) rank launches its own Mooncake backend instance and contributes `1/global_segment_size` memory. Therefore, the total memory consumption equals `global segment size`.

**Tenant Isolation (`tenant_id`):**

When `tenant_id` is set, SGLang forwards it to `MooncakeDistributedStore.setup(..., tenant_id=...)`. Producers and consumers that should share HiCache data must use the same `tenant_id`.

You can configure it through `tenant_id` in `--hicache-storage-backend-extra-config`, `tenant_id` in the JSON config file, or `MOONCAKE_TENANT_ID`.

> **Note:** strict isolation between tenants requires a Mooncake master started with `--enable_multi_tenants=true` and a tenant quota policy that explicitly registers each tenant. When strict multi-tenant mode is disabled, Mooncake ignores request tenant IDs for object placement and all objects use the `default` namespace. Non-default `tenant_id` also requires a Mooncake version that supports the `tenant_id` parameter in `MooncakeDistributedStore.setup()`. In `standalone_storage` mode, start the external `mooncake_client` with the matching `--tenant_id` because that process owns the real Mooncake client.

**SSD Offload (`enable_ssd_offload`):**

When `enable_ssd_offload` is set to `true`, SGLang will request that Mooncake enable SSD offloading for the KV cache. This allows Mooncake to spill overflow data from DRAM to local SSDs, effectively expanding the available L3 cache capacity.

If you need to explicitly control the SSD spill directory, set `ssd_offload_path` or the `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH` environment variable. SGLang forwards this value to `MooncakeDistributedStore.setup(..., ssd_offload_path=...)`, while other SSD offload tuning parameters continue to be read directly by the Mooncake C++ library.

You can enable it in any of the three supported configuration methods:

- **Via `--hicache-storage-backend-extra-config`:**
  ```bash
  python -m sglang.launch_server \
      --enable-hierarchical-cache \
      --hicache-storage-backend mooncake \
      --model-path [model_path] \
      --hicache-storage-backend-extra-config '{"master_server_address": "127.0.0.1:50051", "enable_ssd_offload": true, "ssd_offload_path": "/mnt/mooncake-ssd"}'
  ```

- **Via JSON config file (`SGLANG_HICACHE_MOONCAKE_CONFIG_PATH`):**
  ```json
  {
      "master_server_address": "127.0.0.1:50051",
      "enable_ssd_offload": true,
      "ssd_offload_path": "/mnt/mooncake-ssd"
  }
  ```

- **Via environment variable:**
  ```bash
  MOONCAKE_MASTER="127.0.0.1:50051" \
  MOONCAKE_ENABLE_SSD_OFFLOAD=1 \
    MOONCAKE_OFFLOAD_FILE_STORAGE_PATH="/mnt/mooncake-ssd" \
  python -m sglang.launch_server \
      --enable-hierarchical-cache \
      --hicache-storage-backend mooncake \
      --model-path [model_path]
  ```

> **Note:** `enable_ssd_offload` requires a Mooncake version that supports the `enable_ssd_offload` parameter in `MooncakeDistributedStore.setup()`. If the installed version does not support it, SGLang will automatically fall back to the old behavior and print a warning.

**Mooncake Replica Placement (`replica_num`, `dfs_replica_num`):**

> **Warning:** Descriptor-based DFS is a work-in-progress feature intended only
> for development and evaluation. It is not covered by Mooncake's production
> fault-tolerance, HA, durability, or multi-tenant guarantees. In particular,
> DFS allocator state is not reconstructed after a master restart or HA
> failover, and DFS writes currently have no DFS-specific timeout,
> cancellation, or `fsync` durability guarantee. See the
> [Mooncake descriptor-based DFS documentation](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/deployment/mooncake-store-deployment-guide.md#descriptor-based-dfs-storage)
> for the current limitations.

Use `replica_num` and `dfs_replica_num` in
`--hicache-storage-backend-extra-config` to control the number of memory and
descriptor-based DFS replicas created for each HiCache object. The defaults are
`1` and `0`, respectively. `replica_num` must be non-negative,
`dfs_replica_num` must be `0` or `1`, and at least one replica is required.
DFS-only placement (`replica_num=0`, `dfs_replica_num=1`) requires a Mooncake
version that includes [DFS-only replica support](https://github.com/kvcache-ai/Mooncake/pull/4637).

Write semantics depend on whether DFS is enabled (see Mooncake's
[PutStart replica allocation rules](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/store/mooncake-store.md#putstart-replica-allocation-rules)):

- **Memory-only (`dfs_replica_num=0`)**: Allocation is best-effort and proceeds
  as long as at least one memory replica can be allocated.
- **With DFS (`dfs_replica_num=1`)**: Allocation and writes use strict
  multi-replica semantics. Mooncake requires the exact requested `replica_num`
  memory replicas (placed on distinct segments) plus the DFS allocation, and
  every requested transfer must succeed; otherwise the put fails and all
  allocated replicas for that key are revoked.
  - Because `replica_num=2, dfs_replica_num=1` requires at least two memory
    segments with free space, writes—including startup `warmup()`, which uses
    the configured replica placement—fail whenever fewer than two segments are
    available (for example, when the first engine starts alone).
  - With `replica_num=1, dfs_replica_num=1`, a full or unavailable DFS causes
    L3 writes (and startup `warmup()`) to fail even if memory segments are
    healthy.
  - With DFS-only placement (`replica_num=0, dfs_replica_num=1`), the DFS
    replica is the object's only copy, so DFS eviction or removal deletes the
    object.

The following example uses one memory replica and one DFS replica in the
default embedded Real Client mode:

```bash
python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path] \
    --hicache-storage-backend-extra-config \
    '{"master_server_address":"127.0.0.1:50051","replica_num":1,"dfs_replica_num":1,"enable_ssd_offload":true,"ssd_offload_path":"/tmp/mooncake-file-storage"}'
```

Descriptor-based DFS currently requires the default Mooncake tenant. Start the
Mooncake master with `MOONCAKE_ENABLE_DFS=1`, and configure the master and every
Real Client with the same `MOONCAKE_DFS_*` layout. Although DFS data is written
under `MOONCAKE_DFS_ROOT_DIR`, each Real Client must also initialize FileStorage
with the distributed backend and an existing absolute file-storage path.

In the default embedded Real Client mode, the Real Client runs inside SGLang.
Set `MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR=distributed_storage_backend`
in the SGLang process, and pass `enable_ssd_offload=true` plus an absolute
`ssd_offload_path` as shown above.

With `standalone_storage=true`, SGLang runs only a Dummy Client. Configure the
external `mooncake_client` process instead: set the same `MOONCAKE_DFS_*`
layout,
`MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR=distributed_storage_backend`,
`MOONCAKE_OFFLOAD_ENABLED=true`, and an absolute
`MOONCAKE_OFFLOAD_FILE_STORAGE_PATH`. SGLang only needs `replica_num`,
`dfs_replica_num`, `standalone_storage=true`, and `client_server_address`; the
Dummy Client forwards the request-level replica configuration to the external
Real Client.

For an embedded DFS-only client that contributes no memory segment, use:

```bash
python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path] \
    --hicache-storage-backend-extra-config \
    '{"master_server_address":"127.0.0.1:50051","replica_num":0,"dfs_replica_num":1,"global_segment_size":0,"check_server":false,"local_buffer_size":"1gb","enable_ssd_offload":true,"ssd_offload_path":"/tmp/mooncake-file-storage"}'
```

The DFS environment and file-storage path requirements above still apply.
When the deployment has no memory segments, set `check_server=false`: the
segment-list readiness check cannot establish readiness from an empty list.
The startup warmup instead writes and reads a test object using the requested
replica placement. In standalone mode, also configure the external Real Client
without memory segments if the entire deployment should be DFS-only.

**Client Read Buffer (`local_buffer_size`):**

Set `local_buffer_size` in `--hicache-storage-backend-extra-config` (or the
Mooncake JSON config file) to size the Mooncake client's scratch buffer. It
accepts a non-negative integer byte count, a string containing that count, or
an integer GB string such as `"1gb"` (1 GiB). The default remains 16 MiB. This
is a per-rank setting and is not divided by TP or PP size. Setting it to `0`
disables the scratch buffer (and skips startup warmup) for zero-copy-only
clients, whereas embedded DFS replicas require a positive value.

In embedded mode, DFS and DISK reads stage data in this buffer before copying
it to the HiCache host pool. Size it for the object sizes, batch sizes, and
concurrent reads in your workload; insufficient capacity causes read allocation
failures. The 1 GiB value above is an example, not a universal sizing requirement.
A memory-plus-DFS test may read the memory replica, so validate DFS reads with
DFS-only placement or after making the memory replica unavailable.

In standalone mode, SGLang forwards this setting to `setup_dummy()` for the
Dummy Client's scratch buffer. DFS read staging occurs in the external Real
Client, whose `local_buffer_size` must be configured separately. The
FileStorage restore buffer used by ordinary SSD offload is also a separate
buffer; this option does not resize it.

**Mooncake Group Semantics (`enable_group_semantics`):**

When `enable_group_semantics` is set to `true`, SGLang passes Mooncake `group_ids` for physical objects derived from the same logical HiCache page. This allows Mooncake to apply group-aware metadata routing, lease refresh, and eviction behavior to related KV objects such as MHA K/V pairs, split-head shards, MLA objects, and supported sidecar objects.

This option is disabled by default. It requires a Mooncake version that exposes `ReplicateConfig.group_ids`. If the installed Mooncake package does not support it, SGLang automatically falls back to the existing write path and prints a warning.

Example:

```bash
python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path] \
    --hicache-storage-backend-extra-config '{"master_server_address": "127.0.0.1:50051", "enable_group_semantics": true}'
```

**HiCache Related Parameters for SGLang Server**

For a comprehensive overview of HiCache-related parameters, please refer to [this document](https://docs.sglang.io/advanced_features/hicache_design.html#related-parameters).


Note that, for `--hicache-mem-layout {layer_first,page_first,page_first_direct}`,
the regular Mooncake backend path still uses `page_first` or `page_first_direct`;
the unified key scheme uses `page_unified` instead.
When HiSparse provides an MLA host KV pool or DeepSeek V4 C4 side pool with
layer-first page metadata, Mooncake Store uses Mooncake's multi-buffer zero-copy
APIs (`batch_put_from_multi_buffers` / `batch_get_into_multi_buffers`) to store
each logical page across its per-layer buffers.

### Distributed Deployment

Distributed deployment of Mooncake is straightforward. Similar to the single-node setup, start one `metadata service` and one `master service` for this cluster. Then start a `store service` on each server.

Mooncake also supports high availability mode. This mode enhances fault tolerance by running the `master service` as a cluster of multiple master nodes coordinated through an `etcd` cluster. The master nodes use `etcd` to elect a leader, which is responsible for handling client requests. For more details about how to deploy in this mode, please refer to our [documents](https://kvcache-ai.github.io/Mooncake/).

### Host Memory Pooled over NVLink (EGM)

On multi-node NVLink systems such as GB200 and GB300 NVL72, a GPU can read and write the host memory of another node in its NVLink domain through Extended GPU Memory (EGM). Mooncake can back a Store segment with such memory: it allocates the segment with `cuMemCreate` on a host NUMA node with a fabric handle, and other nodes reach it over NVLink instead of the NIC.

Enable it for the segment each SGLang rank contributes (a provider):

```bash
--hicache-storage-backend-extra-config '{"master_server_address": "<master-ip>:50051", "metadata_server": "http://<master-ip>:8080/metadata", "global_segment_size": "64gb", "protocol": "nvlink", "enable_egm_store_pool": true}'
```

A node that only reads from the pool (a consumer) contributes no segment. Set `global_segment_size` to `0`, since Mooncake can place objects on an ordinary host segment that other nodes cannot reach:

```bash
--hicache-storage-backend-extra-config '{"master_server_address": "<master-ip>:50051", "metadata_server": "http://<master-ip>:8080/metadata", "global_segment_size": 0, "protocol": "nvlink"}'
```

* `enable_egm_store_pool`, `MOONCAKE_ENABLE_EGM_STORE_POOL`: Back the segment with EGM host memory. Default `false`. Requires `protocol` set to `"nvlink"` and cannot be combined with `standalone_storage`.
* `egm_numa_nodes`, `MOONCAKE_EGM_NUMA_NODES`: Host NUMA nodes the segment is allocated on, as `"auto"` or a comma-separated list such as `"0,1"`. When unset, each rank uses the host NUMA node of its own GPU, so the segment stays on that GPU's socket; if that node cannot be read (no `cuda-python`, or a driver without the attribute), the rank logs a warning and uses `"auto"`. `"auto"` lets Mooncake split the segment across the nodes of every GPU the process can see.

Requirements:

* Mooncake 0.3.14 or later, built with `USE_MNNVL=ON` (the published aarch64 CUDA wheels are) and without TENT (`MC_USE_TENT` unset).
* EGM enabled in the GPU driver, and an IMEX domain that spans the nodes.
* `MOONCAKE_LOCAL_HOSTNAME` set to an address that the other nodes can reach, as for `"rdma"`.
* `MC_MS_AUTO_DISC` unset or `0` on every node, so the `nvlink` transport is installed as requested. With `MC_MS_AUTO_DISC=1` on hosts with RDMA NICs, also set `MC_FORCE_MNNVL=1`.

Every client of the pool, including a dedicated `store service` or another SGLang instance, must be in the same NVLink domain and use `protocol` `"nvlink"`. Only the nodes that contribute EGM memory set `enable_egm_store_pool`. The multimodal embedding cache (`--enable-mm-global-cache`) does not support it.

In Mooncake 0.3.14, a `get_into` read from an EGM segment into GPU memory is staged through the local buffer, which is slower and fails for objects larger than `local_buffer_size` ([kvcache-ai/Mooncake#4951](https://github.com/kvcache-ai/Mooncake/pull/4951) fixes this). The reads SGLang issues, `batch_get_into` for HiCache and `batch_get_into_multi_buffer_ranges` for the direct linker, do not take that path.

### Lending engine HBM to the pool

An engine can keep only the device KV pool it needs and lend the rest of its HBM
to Mooncake as a Store segment. Every engine that shares the master can then read
and write it, so idle prefix cache is pooled across engines instead of being
duplicated in each one.

Set `MOONCAKE_HBM_SEGMENT_SIZE` on every engine that lends, and bound its own KV
pool with `--max-total-tokens`:

```bash
MOONCAKE_HBM_SEGMENT_SIZE=auto \
python -m sglang.launch_server --model-path [model_path] \
    --max-total-tokens 1000000 ...
```

Who mounts the lent HBM depends on the engine; the variable is the same:

* An engine with a Mooncake storage backend (the direct linker, or HiCache with
  `--hicache-storage-backend mooncake`) mounts it on the backend's own client and
  pool, so the backend config needs no extra key. For example, with the linker:

  ```bash
  MOONCAKE_HBM_SEGMENT_SIZE=auto \
  python -m sglang.launch_server --model-path [model_path] \
      --max-total-tokens 1000000 \
      --enable-unified-cache-external-linker \
      --unified-cache-external-linker-config '{"master_server_address": "<master-ip>:50051", "metadata_server": "P2PHANDSHAKE", "protocol": "nvlink", "global_segment_size": 0, "local_buffer_size": 0, "linker_load_staging_mb": 2048}'
  ```

* An engine without one, such as a PD decode worker, mounts it through a client of
  its own, which reads the pool from `MOONCAKE_MASTER`, `MOONCAKE_PROTOCOL` and
  `MOONCAKE_DEVICE`:

  ```bash
  MOONCAKE_MASTER=<master-ip>:50051 MOONCAKE_PROTOCOL=rdma MOONCAKE_DEVICE=mlx5_0 \
  MOONCAKE_HBM_SEGMENT_SIZE=auto \
  python -m sglang.launch_server --model-path [model_path] \
      --disaggregation-mode decode --max-total-tokens 3000000 ...
  ```

Options:

* `MOONCAKE_HBM_SEGMENT_SIZE`: device memory each rank lends, as bytes, a
  `"<n>gb"` or `"<n>mb"` string, or `"auto"`. Unset or `0` lends nothing. An
  engine with a Mooncake storage backend also accepts `hbm_segment_size` in the
  backend config or config file, which overrides the variable for that engine.
  `"auto"` lends the free memory beyond `total * (1 - mem_fraction_static)` once
  the engine has started, so set `--mem-fraction-static` to keep the free memory
  a normal launch of the model leaves after CUDA graph capture.
* `--max-total-tokens` sizes the engine's own KV pool. It must hold the running
  and prefilling requests (about `max_running_requests * context`); whatever
  extra it holds stays a local device hit, and the rest of the prefix cache is
  served from the pool. Size a decode KV pool for its running requests at the
  peak concurrency it serves: a smaller pool makes the decode worker queue
  requests for KV and retract them, which costs far more throughput than the
  larger shared pool gains.
* `linker_load_staging_mb` (linker only): per-rank device buffer for loads, used
  by both load modes. Each load reads
  whole page objects into it and scatters their layers with one kernel, instead
  of one transfer per page and layer, which Mooncake's NVLink transport serves at
  about 3 us each. Size it to the largest load you expect in one pass; larger
  loads take several passes.
* Requires a Mooncake build whose `mount_segment` accepts a buffer pointer, and
  CUDA (the segment is allocated with `cuMemCreate` and a fabric handle where the
  GPU supports it, else `cudaMalloc`).

Lending pays off when the shared pool is too small for the prefix working set.
When host memory already holds it, a lent segment adds capacity that no request
uses.

Transport:

* GB200/GB300 NVL72: `protocol` `"nvlink"`. The lent memory is exported with a
  fabric handle, so every engine in the NVLink domain reads it directly. Host
  memory joins the same pool only through EGM (see above): the transfer engine
  installs either the NVLink or the RDMA transport, not both.
* A single HGX node without fabric support: `protocol` `"nvlink"` (CUDA IPC).
  Every engine must see every GPU, so place an engine by reordering
  `CUDA_VISIBLE_DEVICES` (e.g. `2,3,0,1`), and set `local_buffer_size` to `0`:
  this transport cannot register host memory.
* Across nodes without NVLink: `protocol` `"rdma"` with GPUDirect RDMA.

Host memory and lent HBM can share one NVLink pool: set `enable_egm_store_pool`
with `global_segment_size` for the host part and `MOONCAKE_HBM_SEGMENT_SIZE` for
the device part (EGM must be enabled; see above).

A peer that read or wrote a segment keeps it mapped, which pins that memory. With
a Mooncake build that releases idle mappings, a peer drops a mapping no transfer
used for `MC_NVLINK_REMAP_IDLE_SEC` seconds (default 60), so an engine that exits
gets its memory back on the same GPU within about that long.

### Deployment with Dummy Client (Experimental)

In addition to the standard deployment where SGLang acts as a full Mooncake node, you can use the **Dummy Client** mode. In this mode, SGLang connects to a local **Mooncake Store Service** (Real Client) via RPC/IPC. This decouples the SGLang process from the heavy RDMA and memory management, potentially improving stability and allowing the cache to persist even if the SGLang process restarts.

**Architecture:**
* **Mooncake Master**: Manages the cluster topology (same as standard).
* **Mooncake Store Service (Real Client)**: Manages the actual memory pool and RDMA connections. Must be running locally.
* **SGLang Server (Dummy Client)**: Connects to the local Store Service to access the cache.

#### 1. Launch Services (Master & Store)

First, start the `master service` and the `store service`. The `store service` acts as the Real Client.

**Start Master:**
```bash
mooncake_master --eviction_high_watermark_ratio=0.95
```

**Start Store Service (Real Client):** Crucially, the default port (50052) is used for internal RPC, which the Dummy Client will connect to.
```bash
mooncake_client --global_segment_size=4GB
```

**Parameter Explanation:**

- **`host`**: (string, default: "0.0.0.0"): The hostname of the client.

- **`port`**: (int, default: 50052): The port number the client service listens on.

- **`global_segment_size`**: (string, default: "4GB"): The size of the global segment to be allocated by the client.

- **`master_server_address`**: (string, default: "localhost:50051"): The address of the Master Service.

- **`metadata_server`**: (string, default: "http://localhost:8080/metadata"): The address of the metadata service.

- **`protocol`**: (string, default: "tcp"): The protocol used by the Transfer Engine.

- **`device_name`**: (string, default: ""): The device name used by the Transfer Engine.

- **`threads`**: (int, default: 1): The number of threads used by the client.

#### 2. Launch SGLang (Dummy Client)
Configure SGLang to connect to the Real Client using the client_server_address parameter.

**Using extra-config of sglang arguments to configure Mooncake**

```bash
python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path] \
    --hicache-storage-backend-extra-config '{"standalone_storage": true, "client_server_address": "127.0.0.1:50052"}'
```

**Using JSON file to configure Mooncake**

SGLang server can load Mooncake config from `SGLANG_HICACHE_MOONCAKE_CONFIG_PATH`.

```bash
export SGLANG_HICACHE_MOONCAKE_CONFIG_PATH=/sgl-workspace/sglang/benchmark/hicache/mooncake_config.json

echo '{
    "standalone_storage": true,
    "client_server_address": "127.0.0.1:50052"
}' > ${SGLANG_HICACHE_MOONCAKE_CONFIG_PATH}

python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path]
```

**Using env variables to configure Mooncake**

```bash
MOONCAKE_STANDALONE_STORAGE=1
MOONCAKE_CLIENT="127.0.0.1:50052"
python -m sglang.launch_server \
    --enable-hierarchical-cache \
    --hicache-storage-backend mooncake \
    --model-path [model_path]
```

### Prefill/Decode Disaggregation

In **PD disaggregation**, the configurations for the `metadata service`, `mooncake master`, and the optional `store service` remain the same as described above. The difference is that SGLang introduces three distinct roles: `prefill worker`, `decode worker`, and `router`.

Among these, the `prefill worker` supports enabling **HiCache**. To run with PD disaggregation, start from the [PD configuration](https://kvcache-ai.github.io/Mooncake/getting_started/examples/sglang-integration-v1.html), and add the HiCache-related parameters (as previously described for the `SGLang server`) to the `prefill worker`.

In the example below, one `prefill worker`, one `decode worker`, and one `router` are launched. HiCache is enabled on the `prefill worker` to optimize prefill performance.

**Prefill worker**:

```bash
MOONCAKE_TE_META_DATA_SERVER="http://127.0.0.1:8080/metadata" \
MOONCAKE_MASTER=127.0.0.1:50051 \
MOONCAKE_PROTOCOL="rdma" \
MOONCAKE_DEVICE="mlx5_1" \
MOONCAKE_GLOBAL_SEGMENT_SIZE=4294967296 \
python -m sglang.launch_server \
    --model-path [model_path] \
    --page-size 64 \
    --enable-hierarchical-cache \
    --hicache-storage-prefetch-policy timeout \
    --hicache-storage-backend mooncake \
    --disaggregation-mode prefill \
    --disaggregation-ib-device "mlx5_1" \
    --base-gpu-id 0 \
    --port 30000
```

**Decode worker**:

```bash
python -m sglang.launch_server \
    --model-path [model_path] \
    --page-size 64 \
    --disaggregation-mode decode \
    --disaggregation-ib-device "mlx5_1" \
    --base-gpu-id 1 \
    --port 30001
```

**Router**:

```bash
sgl-router \
    --model-id [model_path] \
    --no-tokenizer \
    --worker-urls "http://127.0.0.1:30000" "http://127.0.0.1:30001" \
    --host 0.0.0.0 \
    --port 8000
```

## Troubleshooting

**RDMA Registration Failure:**

* In some environments, RDMA registration may require root privileges. In this case, try running the program as root.
* In certain environments (e.g., eRDMA), there is an upper limit on the total amount of RDMA memory that can be registered. Once this limit is exceeded, registration will fail. To resolve this, you can lower the value of `MOONCAKE_GLOBAL_SEGMENT_SIZE`, or reduce the host memory allocated to HiCache in the `SGLang server` (since this memory is fully registered with RDMA to enable zero-copy).

**HiCache CPU Memory Usage:**

When using HiCache, the default L2 host DRAM (CPU memory) size for KV cache is **2 times** the size of the L1 device memory (GPU memory) for KV cache.

If the model is small but the GPU memory is large — especially in multi-TP (tensor parallel) setups — this may cause the L1 KV cache to become very large, which in turn can consume excessive CPU DRAM.

In such cases, you should manually configure an appropriate L2 cache size based on your hardware. This can be done by setting `--hicache-ratio` or `--hicache-size`.

**More Information:**

Additional troubleshooting information can be found [here](https://kvcache-ai.github.io/Mooncake/troubleshooting/troubleshooting.html).

## Test Mooncake Store

This test is intended for developers to quickly verify that the MooncakeStore class interfaces are functioning correctly.

First, start the `metadata service` and `master service`. Then run the `test_mooncake_store.py`. 16MB global segments size is enough to run this test.

```bash
MOONCAKE_TE_META_DATA_SERVER="http://127.0.0.1:8080/metadata" \
MOONCAKE_MASTER=127.0.0.1:50051 \
MOONCAKE_PROTOCOL="rdma" \
MOONCAKE_GLOBAL_SEGMENT_SIZE=16777216 \
python3 [path of test_mooncake_store.py]
```

If all tests pass, the message "✅ All tests passed" will be printed at the end.

## Optional windowed prefetch for MLA with a DSA index

The native Mooncake HiCache backend can combine a batch of KV pages and
its index pages into one read. It can keep several batches in flight per
prefetch. Each controller creates its reader pool on the first eligible
prefetch and reuses up to the configured window of threads across requests.
Resetting the controller or detaching storage shuts down the pool. The
default is the existing serial path.

```bash
export SGLANG_MOONCAKE_PREFETCH=parallel
export SGLANG_MOONCAKE_PREFETCH_WINDOW=4
```

Choose a window of 2, 4 (default), or 8 batches. Each full batch contains
128 pages and their indexes. Set `SGLANG_MOONCAKE_PREFETCH=priority` to
verify the first batch before filling the window, or `off` to disable it.
Set `SGLANG_MOONCAKE_PREFETCH_TRACE=1` for per-prefetch timing.

The fast path requires a native RDMA client with no contributed global
segment, page-first host pools, 64 tokens per page, one KV-derived indexer
and 256 to 2048 pages. Other layouts, standalone storage, group semantics,
unified keys and sharded DCP retain the regular path. If the client itself
enables SSD offload, also set `SGLANG_MOONCAKE_PREFETCH_SSD=1`. A separate
SSD storage worker can serve a regular client without that setting.
Mooncake selects replicas independently of these prefetch controls.

Reads in flight can consume additional bandwidth and temporary storage.
The controller drains writers before publishing progress. A short read
limits the usable prefix to complete KV and index pairs. A cancellation
before the drain finishes can discard work. Check timeouts and tail latency
with representative traffic before increasing the window.
