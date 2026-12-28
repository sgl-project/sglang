# EGM store: prefix KV in Grace memory, shared over NVLink (experimental)

A standalone KV store for GB200 / GB300 NVL72 that keeps page-sized objects in
Grace CPU memory (EGM: CUDA `HOST_NUMA` allocations exported as FABRIC handles)
and lets any GPU client in the same NVLink domain read and write them directly.
Data transfers go through `kv_peer_read`
(`python/sglang/srt/mem_cache/storage/supernode/kv_peer_read.py`: CUDA FABRIC import, page-row
JIT kernel, grouped completion); otherwise it needs only an IMEX channel: no
Mooncake, etcd or metadata server. A domain master (`master.py`) is optional:
it adds a prefix directory, membership and placement.

## Pieces

| File | Role |
|---|---|
| `service.py` | Store service, one process per NUMA node, plus `StoreClient`. Owns the slab, hands out slots, pins objects for readers, evicts LRU unpinned objects. Control only: it never copies KV. Serves a Unix socket (same node) and optionally TCP with a job secret (other nodes). |
| `master.py` | Optional domain master (`Directory`, `serve`, `MasterClient`), one per NVLink domain. Metadata only: store registration and liveness, key -> store directory reported by the stores, and placement for pages that do not fit the local store. |
| `kv_peer_read` (outside this package) | The data plane: the service allocates the slab with `cuda_vmm_utils.create_host_numa_allocation` and hands each client a writable lease (`KvPeerExporter`); each client imports slabs through `KvPeerReader` and reads / writes pages directly. |

## Run

```bash
# Optional domain master (one per NVLink domain).
python -m sglang.srt.mem_cache.storage.supernode.egm_store.master \
  --tcp 0.0.0.0:29700 --secret-file /shared/job/egm.secret

# Each node: one service per NUMA node, seeing all GPUs (the slab is reached through the NUMA's entry GPU).
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m sglang.srt.mem_cache.storage.supernode.egm_store.service \
  --numa 0 --capacity-gib 64 --listen /tmp/egm-numa0.sock \
  --tcp 0.0.0.0:29600 --secret-file /shared/job/egm.secret \
  --master tcp://<master-host>:29700 --advertise <this-node-ip>
```

Minimal client usage (`StoreClient` + `KvPeerReader`):

```python
from sglang.srt.mem_cache.storage.supernode.kv_peer_read import KvPeerReader
from sglang.srt.mem_cache.storage.supernode.egm_store.service import StoreClient

reader = KvPeerReader(device=0)
client = StoreClient(
    "/tmp/egm-numa0.sock",
    device=0,
    reader=reader,
    writable=True,
)
token, offsets, deadline = client.alloc(["ns:page0"], size=4096)
# ... copy into client.region at offsets with reader.write(...) ...
client.commit(token)
client.close()
```

## Semantics

- **Write**: `alloc` skips keys already committed or reserved (`EXISTS`) and
  reserves 128-byte-aligned slots in the slab (returning `FULL` when `evict=False`
  or all candidates are pinned / part of the same batch's held prefix). Clients
  copy into the returned offsets via `kv_peer_read` and call `commit(token)`
  before the reservation deadline, or `abort(token, quarantine=...)` on failure.
- **Read**: `acquire` pins every requested key atomically under a deadline and
  returns their slot offsets (or `None` if any key is missing); `renew` extends
  a live lease before its deadline and `release` unpins it early.
- **Quarantine & Liveness**: leases and reservations carry monotonic deadlines
  enforced inside `SlotStore` on `commit`, `renew`, and background `reap`.
  Because CUDA FABRIC mappings cannot be unilaterally revoked from an exporter,
  reservations aborted with `quarantine=True`, expired past deadline, or
  orphaned on client disconnect are **quarantined indefinitely by default**
  (fail-closed: never returned to the free list within the same slab epoch).
  Operators who prioritize slab capacity recovery over strict fail-stop
  isolation may explicitly pass `--quarantine-ms <ms>` to opt into timed
  cooldown reuse (assuming any late GPU copy finishes within that window).

## Limits

- One NVLink domain. `StoreClient` and `Directory.register` compare
  `ClusterUUID` and refuse cross-domain configurations (FABRIC import is not
  permitted across domains).
- Control RPCs enforce bounded pre-auth frame sizes, pre-auth socket timeouts,
  and concurrent connection limits, and reject non-standard JSON constants
  (`NaN`, `Infinity`).
