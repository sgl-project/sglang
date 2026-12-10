---
title: "Engram Tables"
metatags:
    description: "SGLang Engram tables: choose where DeepSeek-V4.1's Engram n-gram tables live (GPU or pinned host memory), how many copies there are, and how a rank reads rows another rank holds, with --engram-config."
---

DeepSeek-V4.1 adds an **Engram** memory to two of its layers: the preceding tokens are hashed
into two large static FP8 tables, and the rows they select are gated into the hidden state. The
tables are only ever looked up, never computed over, and for DeepSeek-V4.1-Flash they hold about
189 GiB together, more than any other block of weights. Where they live decides how much memory
is left for the KV cache, so SGLang lets you choose it with one argument, `--engram-config`.

Every choice below returns the same rows; only memory and speed change.

## Usage

`--engram-config` takes a JSON object. Each key answers one question, and omitted keys keep their
defaults:

| Key | Question | Values |
|---|---|---|
| `placement` | Where do the rows live? | `gpu` (default): device memory, including NPU HBM. `cpu`: host memory, read in place on CUDA or through a MemFabric host pool on Ascend. On Ascend A2, `host_uva` also supports direct reads of INT8 shards. |
| `replication` | How many copies are there? | `none` (default): one table, its rows split across the TP group. `per_node`: each node holds the whole table, mapped by all of its ranks. `group_shards`: one table split across the GPUs of several servers (for example every prefill server of a disaggregated deployment), in their GPU or host memory (`placement`); each rank reads its tokens' rows in place. |
| `lookup` | How does a rank get rows another rank holds? Only with `replication` `none`; `group_shards` always reads in place. | `auto` (default): `peer_read` for GPU tables whose TP group is one NVLink domain, otherwise a collective SGLang picks for each step. `all_reduce`, `reduce_scatter`, `all_to_all`: that collective (see below). `peer_read`: each rank reads its tokens' rows straight from the owning GPU's shard over NVLink, with no collective. |
| `pool` | Which NPU ranks share and contribute host memory? | Optional MemFabric pool object; see [Ascend host pools](#ascend-host-pools). |
| `host_uva` | Should each Ascend A2 rank map its own INT8 table shard directly? | Boolean, default `false`. Enable with `--engram-config '{"placement":"cpu","host_uva":true}'` on a ModelSlim INT8 checkpoint. Use the default `replication="none"` and omit `pool`. |

The configuration is logged at startup as `DeepSeek-V4.1 Engram tables: ...`, and the lookup
`auto` resolves to, once the model is built, as `Engram lookup auto -> ...`.

```bash
# Default: rows split across the TP group in GPU memory; over NVLink, each rank reads its
# tokens' rows from the owning GPU.
sglang serve --model-path deepseek-ai/DeepSeek-V4.1-Flash --tp-size 4

# Rows in host memory, one shard per rank: frees the HBM for the KV cache.
sglang serve --model-path deepseek-ai/DeepSeek-V4.1-Flash --tp-size 4 \
  --engram-config '{"placement": "cpu"}'
```

## Ascend host pools

On Linux Ascend servers, install `memfabric-hybrid` with `Offload.join()` and
`Offload.synchronize()` support and matching acc_offload kernels before enabling host
offload through a pool. A3 uses mapped codes/scales with fused lookup and dequantization. A5 uses
`entry_gather` with device-resident scales: MTE by default within a node, or AICPU-driven
URMA for a cross-node pool. The URMA path also requires MemFabric's `Executor.AICPU`
and `Offload.register_memory()` support, with matching device kernels.

For one serving instance per node, keep a complete table on each node with:

```bash
sglang serve --model-path "$MODEL_PATH" --device npu --tp-size 16 \
  --engram-config '{"placement":"cpu","replication":"per_node"}'
```

The example uses 16 local NPU workers. Adjust TP to your deployment. Without an explicit
`pool`, SGLang derives the local worker count from TP, node count and ordinary DP
(`--dp-size`, distinct from attention DP). MemFabric assigns pool ranks and discovers the
contributors. With the default `host_uva=false`, `replication="none"` also uses a
node-local pool when `pool` is omitted. Pipeline parallelism is not supported by
the pool backend.

To share one table across independent P/D instances, set `pool` in each instance's existing
`--engram-config`. Keep `replication="none"` (the default) for an explicit pool topology.

| Pool field | Default | Meaning |
|---|---|---|
| `store_url` | `""` | Common MemFabric config-store endpoint, `tcp://host:port`. Required for a cross-instance pool. Defaults to `tcp://127.0.0.1:8500` for a node-local pool. |
| `world_size` | `0` | Total participating workers across all instances, including consumers. Set it explicitly for cross-instance pools. `0` uses the local worker count; it does not discover remote instances. |
| `contribute` | `true` | Whether this instance's workers contribute Engram DRAM. `false` reserves the virtual pool but allocates no Engram table storage locally. Rows are evenly sharded across all contributing workers. |
| `timeout_seconds` | `1800` | Native pool join and group synchronization timeout in seconds. All participants should use the same value. |
| `executor` | `"mte"` | Keep `mte` for A3 mapped pools and A5 node-local pools. Set `aicpu` on every member of an A5 cross-node pool to use URMA. Worker count alone does not select the transport. |

For example, use two P instances with four workers each and one D instance with eight
workers. D contributes the entire table. Add these arguments to the respective P/D commands:

```bash
# Both P instances: four workers each, no Engram table DRAM allocation.
--engram-config '{"placement":"cpu","pool":{"store_url":"tcp://POOL_HOST:18500","world_size":16,"contribute":false}}'

# D: eight workers, each contributes one eighth of the table.
--engram-config '{"placement":"cpu","pool":{"store_url":"tcp://POOL_HOST:18500","world_size":16,"contribute":true}}'
```

Replace `POOL_HOST` with a participating host reachable by every worker. MemFabric starts
the store there. These arguments configure Engram sharing only; retain your model, TP,
attention-DP and KV-transfer options. An instance may span multiple hosts, and instances
may have different worker counts. Count actual participating processes in `world_size`;
attention DP does not multiply TP workers again.

To let P and D both contribute, set `contribute=true` on both. For independent complete
replicas, use separate pools and endpoints with their own `world_size`. MemFabric
automatically assigns pool ranks and discovers contributors for table sharding.

All members must use the same endpoint, world size, executor, checkpoint and table layout. Start
participants within `timeout_seconds` of the first join. Table readiness also waits for
all members through MemFabric's native ConfigStore. Membership remains fixed: contributor
loss requires coordinated pool reinitialization, and independent restart/rejoin is not
supported. A3 cross-node mapped reads require a supported shared-memory fabric.

For an A5 cross-node pool, add `"executor":"aicpu"` on both contributors and consumers.
For example, with eight P workers and eight D workers, D contributing all table rows:

```bash
# P: consume D's table over AICPU-driven URMA.
--engram-config '{"placement":"cpu","pool":{"store_url":"tcp://POOL_HOST:18500","world_size":16,"contribute":false,"executor":"aicpu"}}'

# D: contribute the table and use the same executor as P.
--engram-config '{"placement":"cpu","pool":{"store_url":"tcp://POOL_HOST:18500","world_size":16,"contribute":true,"executor":"aicpu"}}'
```

All A5 pool members must have working URMA connectivity in a supported UB domain.
SGLang registers the receive buffers before graph capture and reuses them for
`entry_gather`; oversized eager requests reuse the same buffers in chunks. A5 node-local
MTE requires no additional setting. A3 pools, including cross-node pools, keep `mte`.

Configure the pool through `--engram-config`. Startup logs show the effective endpoint,
world size, assigned pool rank and contributors. Older wheels without the native join and
synchronization APIs must be upgraded.

## Choosing a configuration

- **Small TP groups that are short of KV cache** (TP2, TP4, DP attention over 2 GPUs): use
  `{"placement": "cpu"}`. On GPU, each rank would hold half or a quarter of the 189 GiB.
- **Wide TP groups and memory to spare** (8 GPUs and more, including DP attention across nodes):
  the default. The shard per GPU is small, and over NVLink each rank reads its rows in place,
  with no collective.

## How `auto` picks

With the tables in GPU memory, CUDA, and a TP group that is one NVLink domain (one node with
full NVLink, or one multi-node NVLink fabric such as GB300 NVL72), `auto` reads the rows in
place, as `peer_read` does, and logs `Engram lookup auto -> peer_read`. Measured with
one Engram layer, it was faster than every collective, for prefill (1K to 32K tokens per rank)
and decode (1 to 1,024 tokens per rank, in CUDA graphs):

- DP attention 8 on GB300 (two nodes), B300 and H200: 2.8-7.5x faster than `all_to_all`.
- DP attention 16 and 32 on GB300: 6-75x faster than the all-reduce and reduce-scatter, the only
  collectives there.
- Plain TP 2 and 8 on B300, TP 8 on GB300: up to 3.7x faster than the all-reduce, and never
  slower.

Otherwise (host tables, or GPUs without NVLink between them) it picks a collective.

Under DP attention, every rank needs rows for its own tokens, but each table is split across the
TP group. The lookup gathers every rank's hash ids, looks up rows, and exchanges them:

- `all_reduce`: every rank looks up the rows it holds for all tokens, zero for the rest, and an
  all-reduce sums the buffers; each rank keeps its own slice.
- `reduce_scatter`: the same lookup, summed with a reduce-scatter that hands each rank only its own
  tokens' rows.
- `all_to_all`: each rank looks up only the hash columns it holds, for all tokens, and sends each
  rank its part. It moves `1 / tp_size` of the bytes the other two move, and needs the 24 hash
  columns to divide over the TP group (DP 2, 3, 4, 6, 8 and 12).

On CUDA, with one DP rank per TP rank and no context parallelism, `auto` uses `all_to_all`
whenever the columns divide, for prefill and decode batches alike, in CUDA graphs too; only a
prefill batch of uneven per-rank counts captured in a CUDA graph keeps the earlier collective.
Measured on GB300, B300 and H200 at DP 2-8 with host tables:

- Prefill, 512 to 65,536 tokens per rank, uniform or skewed: `all_to_all` was the fastest of the
  three in 134 of 144 shapes, and in all 96 from 8,192 tokens per rank up, where it was 8-62%
  faster than the all-reduce. Below that, another choice was ahead by at most 85 us.
- Decode under CUDA graphs, 16 to 1,280 tokens per rank: from DP 4, `all_to_all` was up to 48%
  faster than the reduce-scatter decode used before, and at most 12 us behind at 64 tokens per rank
  or fewer; at DP 2 it was at most 20 us behind and up to 53 us ahead.

Every choice returns the same rows. `all_reduce` keeps the collectives used before `auto` (an
all-reduce for prefill, a reduce-scatter for decode), and an explicit `reduce_scatter` or
`all_to_all` applies to prefill and decode alike. Without DP attention the lookup is always an
all-reduce.

## Requirements and limits

- **`placement` `cpu`**: host RAM for the whole table across the node's ranks, and a longer load.
  With `replication` `none`, each rank maps its shard with 2 MiB transparent huge pages and logs
  the coverage it got; without them, lookups are several times slower.
- **`replication` `per_node` on CUDA**: one shared memory file per TP group, which the other ranks open
  through `/proc`. The TP group must sit on one node (`--nnodes 1`) and the ranks must share a PID
  namespace. This mapping usually gets no huge pages unless shmem transparent huge pages are on.
- **`replication` `group_shards`**: CUDA with fabric handles between all GPUs of the group (one
  NVLink domain, across nodes included). Set `group_size` to the total GPU count of the servers
  sharing the table, and `group_store` to a directory all of them see, empty for each deployment,
  for example `{"placement": "cpu", "replication": "group_shards", "group_size": 28,
  "group_store": "/shared/run-42/engram"}`; each GPU holds `1 / group size` of the table, and a
  server starts once every slice of the group is loaded. `lookup` is always `peer_read`. Pipeline
  parallelism is not supported, and a server that restarts needs the whole group restarted with a
  new store.
- **`lookup` `reduce_scatter` or `all_to_all`**: DP attention on CUDA; `all_to_all` also needs the
  hash columns to divide over `--tp-size`.
- **`lookup` `peer_read`**: CUDA with peer access between the GPUs (POSIX handles within a node,
  fabric handles across an NVLink domain); `auto` takes it only over NVLink. Each GPU holds
  `1 / tp_size` of the table. With TP1 there is no peer, and the setting has no effect.
- `--engram-config` applies to DeepSeek-V4.1 only; a DeepSeek-V4 checkpoint without Engram layers
  rejects it.

## Removed environment variables

Earlier releases chose the placement with environment variables. SGLang 1.0 removed them: a server
started with one of them set stops and names the replacement.

| Environment variables | `--engram-config` |
|---|---|
| `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` | `{"placement": "cpu"}` |
| plus `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank` | `{"placement": "cpu"}` |
| plus `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared` | `{"placement": "cpu", "replication": "per_node"}` |
| `SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS=1` | `{"lookup": "peer_read"}` |
