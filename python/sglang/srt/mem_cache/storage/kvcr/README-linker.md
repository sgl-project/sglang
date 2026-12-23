# KVCR direct linker

The KVCR linker is a backend of the unified cache external linker. It moves KV
pages between registered GPU slots, KVCR's DRAM on the same worker, and the DRAM
of a peer worker, over NIXL. Restores run layer by layer: each layer's pages are
delivered while the forward runs the earlier layers.

- **Offload.** Pages are deposited into local KVCR DRAM after the forward that
  wrote them.
- **Local restore.** A prefix found in local DRAM is delivered back into the
  slots the scheduler allocated.
- **Peer restore.** A request can carry a `kv.fetch` hint naming a source
  worker. Pages that the source holds are written from its DRAM straight into
  this worker's GPU slots.

## Requirements

- KVCR main at or after commit `9681c15`, which adds `MemoryRefBatch`
  deliveries and deposits (#272) and `probe()` (#265). Install it as in
  [README.md](README.md) (`--no-deps` in the SGLang image). Until the KVCR DRAM
  pool is page-locked, set `KVCR_LOCAL_CUDA_BATCH=0`: KVCR's CUDA batch copies
  from pageable memory are slower than its RDMA path.
- `load_mode=layer_wise` (the only supported mode).
- TP above 1 needs rank-replicated pools (MLA models) and
  `--enable-linker-mla-dedup`: each rank then reads 1/TP of the pages and every
  layer is all-gathered across the attention-TP group. Other TP>1 layouts keep
  local reuse but disable peer hints.
- Peer hints need CP1/PP1.

## Usage

Single GPU:

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-32B-FP8 --tp-size 1 --page-size 64 \
  --enable-unified-cache-external-linker \
  --unified-cache-external-linker-backend kvcr \
  --unified-cache-external-linker-config '{
    "kvcr_service_socket_path": null,
    "dram_size_gb": 8,
    "advertise_host": "192.0.2.10"
  }'
```

MLA model on TP4 (linker settings used for the DeepSeek-V4.1 measurements; take
the other serving flags from the model's cookbook page):

```bash
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V4.1-Flash --tp-size 4 --page-size 256 \
  --enable-unified-cache-external-linker \
  --unified-cache-external-linker-backend kvcr \
  --enable-linker-mla-dedup \
  --unified-cache-external-linker-config '{
    "kvcr_service_socket_path": null,
    "dram_size_gb": 8,
    "advertise_host": "192.0.2.10",
    "control_port": 19500,
    "nixl_port": 20500,
    "operation_timeout_ms": 20000,
    "abandon_timeout_ms": 60000,
    "trailing_capacity_divisor": 16,
    "replicated_source_rank_routing": true,
    "shard_replicated": true
  }'
```

Replace `192.0.2.10` with an address the other workers can reach. Each rank
binds `control_port + rank` and `nixl_port + rank`; give colocated workers
non-overlapping port ranges.

A peer restore is requested per request through `kv_hints`. The router (or a
test client) names the source worker's rank-0 control endpoint and the page
hashes it expects there:

```json
{
  "kv_hints": {
    "protocol_version": "0.1",
    "message_id": "<unique id>",
    "actions": [{
      "action_id": "load",
      "action_type": "kv.fetch",
      "action_version": "1.0",
      "payload": {
        "source_control_endpoint": "tcp://192.0.2.11:19500",
        "block_hashes": [1234567890123456789]
      }
    }]
  }
}
```

`block_hashes` are the first 16 hex digits of each page's storage hash, as
uint64. Hints are advisory: pages the source does not hold are computed.

## Options

Unknown option names fail startup.

| Option | Default | Meaning |
| --- | --- | --- |
| `kvcr_service_socket_path` | `/run/kvcr/memory.sock` | Guard service socket. `null` selects DRAM inside the serving process. |
| `dram_size_gb` | `1` | In-process DRAM per rank, in GiB. Not used with Guard. |
| `trailing_capacity_divisor` | `1` | Gives SWA/state pools 1/N of the pages in in-process DRAM, leaving more for full-prefix pools. |
| `control_host` | `0.0.0.0` | Address KVCR binds for peer control. |
| `advertise_host` | local hostname | Address peers use to reach this worker. |
| `control_port` | `19500` | Base control port; the global rank is added. |
| `nixl_port` | `20500` | Base NIXL port; the global rank is added. |
| `operation_timeout_ms` | `1000` | Deadline of one KVCR operation. |
| `abandon_timeout_ms` | `5000` | Failure-reporting deadline; at least twice `operation_timeout_ms`. |
| `startup_timeout_seconds` | KVCR default | KVCR runtime startup deadline. |
| `enable_telemetry` | `false` | Log KVCR timings, counters and state every five seconds and on close. |
| `replicated_source_rank_routing` | `false` | Each destination rank reads from the same rank of the source worker. Requires rank-replicated pools, single-node CP1/PP1, and sources with the same attention-TP size and consecutive control ports. |
| `shard_replicated` | `false` | With MLA dedup, each rank stores only the pages it owns, so a TP group keeps one copy. Requires `replicated_source_rank_routing`. |
| `guard_index` | `0` | Base Guard index; the global rank is added. |
| `compatibility_digest` | model/layout namespace | Must match the Guard service's digest. |
| `publish_inventory` | `false` | Report DRAM additions and removals in the KV event stream with `ownership="kvcr"`, as a KVCR HiCache backend does, for Dynamo's KV state agent. Needs `--kv-events-config` with `"format": "dynamo"` and a zmq endpoint bound to a wildcard or routable address, and a non-loopback `advertise_host`. In-process DRAM and single-node TP1/CP1/PP1 only; the linker cannot then be detached at runtime. |
| `gc_full_collection_threshold` | `1000000` | At the first load or offload, the linker freezes the existing Python objects out of GC and sets this full-collection threshold; `0` keeps the current thresholds. |
| `load_mode` | `layer_wise` | Only `layer_wise` is supported. |
| `load_layer_group` | `1` | Layers per delivery; a layer becomes ready when its group lands. |
| `trailing_probe` | `false` | Check a peer's SWA/state window with `KVCR.probe()` at lookup and deliver it at load, instead of copying it into local DRAM. A missing page still falls back to a shorter prefix. |

## Lookup, confirmation and failures

For layouts with SWA or Mamba state, ranks agree on a common prefix at match
time. Pages in local DRAM, and the trailing windows of SWA/state pools, are
fetched and held until the load; fetch also checks that the stored state is
complete. Full-prefix pages that KVCR reports on a peer are only queried and
then delivered from the peer straight into GPU slots during the load. Layouts
without SWA or Mamba state skip confirmation and deliver every page directly.

Neither the lookup nor the confirmation reserves the peer's copy. If the peer
evicts a page before the load reaches it, the delivery fails. A failed load is
reported on every rank after the forward, and the requests in it are aborted;
there is no automatic recomputation. Queued loads that have not started can be
cancelled; active transfers keep their GPU slots until KVCR reports them quiet.

`flush_cache` drains transfers but does not clear KVCR DRAM. Recovered KV is
valid only for unchanged weights and layout: after a weight update, restart with
cleared storage or a new model identity.

## Guard memory

With `kvcr_service_socket_path` set, workers claim DRAM from a `kvcr-service`
Guard instead of allocating it in process. A missing socket or refused
connection falls back to in-process DRAM; an incompatible or busy Guard, a
permission error, or an interrupted claim fails startup. Provision the service
with `kvcr-service --socket-path --pool-dir --guard-count --pool-sizes-gb
--compatibility-digest`; startup logs print the digest and pool layouts it must
match. Give every worker its own Guard index range.

## Tests

Unit tests, one process per file as in CI:

```bash
python -m pytest test/registered/unit/mem_cache/test_kvcr_direct_linker.py -q
python -m pytest test/registered/unit/mem_cache/test_unified_cache_linker.py -q
python -m pytest test/registered/unit/mem_cache/test_linker_pool_assembler.py -q
```

Manual end-to-end checks (two GPUs on one host for `peer`; ports 19500/19600 and
20500/20600):

```bash
python test/manual/cache/test_kvcr_linker.py --model qwen3 --case local
python test/manual/cache/test_kvcr_linker.py --model qwen3 --case peer --profile
```

Local cases compare cached decode logprobs with a cold prefill; peer cases also
compare greedy tokens with a cold run on the source. Start peer checks with
empty DRAM on the destination, so an old local copy cannot pass for a peer
delivery.
