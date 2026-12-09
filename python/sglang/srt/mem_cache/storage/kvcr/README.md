# KVCR HiCacheStorage backend

This optional backend uses KVCR's indexed-region public API and NIXL/UCX
transport. KVCR is not an SGLang dependency: install KVCR 0.2.0 or later from
PyPI. An older KVCR (0.1.x) is rejected at startup. Selecting another HiCache
backend does not import KVCR.

KVCR 0.2.0 needs NIXL 1.5.x. The SGLang image already has NIXL with its CUDA 13
binary, so install KVCR there without dependencies; otherwise pip also adds the
CUDA 12 NIXL binary:

```bash
pip install --no-deps "kvcr>=0.2.0"
python -c "import importlib.metadata as m; print(m.version('nixl'))"
```

`--no-deps` skips KVCR's NIXL requirement, and the image does not pin NIXL, so
check that the second command prints 1.5.x. `pip check` does not help here: the
image's `nixl` package always reports its missing CUDA 12 binary.

Elsewhere, `pip install "kvcr>=0.2.0"` also installs NIXL, msgspec and pyzmq.

## Ownership and data path

SGLang owns GPU memory, HiCache host pages, scheduling, and host-to-GPU copies.
KVCR owns its deposited DRAM cache:

- Backup: GPU -> HiCache host pages -> KVCR-owned DRAM.
- Restore: local or peer KVCR DRAM -> locked HiCache host pages -> GPU.

This is not a direct-HBM restore. Peer delivery does not require an
intermediate allocation in the target's KVCR DRAM cache. Unpinned SGLang host
pages are never offered as remote sources. By default every rank stores its own
shard, including rank-replicated MLA KV; `share_replicated_kv` keeps one copy
per replica instead (see Shared replicated KV).

## Configuration

Enable hierarchical caching and choose `--hicache-storage-backend kvcr`. KVCR
needs a `page_first` or `page_first_direct` host layout; a `layer_first`
request is switched to the page-first layout matching `--hicache-io-backend`.
Supply inline JSON through `--hicache-storage-backend-extra-config`, for
example:

```json
{
  "control_advertise_host": "<reachable-worker-host>",
  "control_port": 32100,
  "local_dram_bytes": 17179869184
}
```

This is an illustrative configuration, not a model-specific capacity
recommendation. Account separately for GPU cache, HiCache host staging, and
KVCR DRAM, which each rank allocates. Control ports must accommodate the rank
offsets and be reachable by peers. The control endpoint's TCP scheme does not
select the NIXL payload transport. The backend currently requires PP=1 and
DCP=1, rejects replica DP (`--dp-size`) combined with attention DP, and on a
decode worker rejects decode KV offload together with the decode radix cache
(both would bind the same ports).

Keys and defaults (ports are bases; each rank adds its DP/TP/CP offset):

- `control_advertise_host` (`127.0.0.1`): IPv4 address or host name peers and
  routers dial for this worker's control endpoint.
- `control_host` (`0.0.0.0` with remote hints, else `127.0.0.1`): IPv4 address
  or host name the control endpoint binds. KVCR 0.2.0's control channel is
  IPv4 only, so both hosts are rejected as IPv6 literals. The endpoint exists
  only with `enable_remote_hint` or `share_replicated_kv`; peers fetch through
  it without authentication, so bind it to the peer-facing interface where
  possible.
- `control_port` (`32100`): base control port.
- `nixl_listen_port` (`control_port + 1024`): base NIXL listen port. The
  default lies in Linux's ephemeral port range; prefer a base outside it, or
  reserve the ports (`ip_local_reserved_ports`).
- `local_dram_bytes` (8 GiB): KVCR DRAM per rank; each pool gets the same
  fraction of its host pages (bytes split in proportion to host bytes). For
  rank-replicated KV (MLA), every attention rank keeps its own copy of each
  page unless `share_replicated_kv` is on: TP x CP copies in DRAM and in backup
  traffic. The startup log names the multiplier.
- `local_dram_pool_pages` (`{}`): `{pool name: pages}`, an integer of at least
  1 per named pool, overriding that split.
- `operation_timeout_ms` and `abandon_timeout_ms` (derived): KVCR's deadlines,
  counted from each deposit or deliver call; KVCR requires abandonment to be
  at least twice the operation deadline. An operation not started by the
  operation deadline is a miss, and one in flight then fails. A transfer,
  local or remote, still in flight at the abandonment deadline is uncertain
  and ends the worker (see Failure handling). By default the operation
  deadline is the time one HiCache batch (128 pages of every pool, per rank)
  takes at 250 MB/s, and at least 5 s; abandonment is three times that, and at
  least 30 s. Setting only one derives the other, and the startup log prints
  both. Lower abandonment shortens a dead peer's stall; raise both for links
  slower than that rate.
- `enable_remote_hint` and `publish_inventory` (`false`): see below.
- `fetch_hinted_trailing` (`true`): let a hint vouch for trailing pools
  (SWA, Mamba); see below.
- `enable_telemetry` (`false`): log KVCR's transfer telemetry (see
  Telemetry).
- `share_replicated_kv` (`false`): one copy of rank-replicated KV per replica;
  see below.
- `extra_backend_tag` (unset): hashed into the storage namespace. The namespace
  keys on the served model name and the KV layout, not on the weights, so
  deployments that serve different weights under one served model name and
  share a router must set different tags.

An optional positive integer `startup_timeout_seconds` overrides KVCR's startup
budget; omitting it keeps KVCR's default. Unknown keys are ignored with a
warning.

With `--enable-metrics`, HiCache records its own prefetch and backup counters
for KVCR. They count tokens, not KVCR transfers; for those, enable telemetry.

## Telemetry

With `enable_telemetry`, each rank logs one line about every 5 s once KVCR
starts (at the first storage operation), idle or not, and a last one when the
backend is detached:

```text
KVCR telemetry rank=<rank> interval_s=<seconds> stats=<json>
```

Each line covers the interval since that rank's previous line: sum `.counter`,
`.count` and `.sum` fields across lines for totals. `.gauge` fields (such as
`kvcr_state[<resource>]`) are the state when the line was logged, and `.max` is
the interval's maximum. The rank is the rank's port offset. Keys are
`<metric>[<labels>].<field>`, for example:

- `kvcr_transfer_blocks[remote_deliver].counter`: blocks a reader received from
  peers; `[source_write]` on the source counts the blocks it sent.
- `kvcr_transfer_bytes[source_write].counter`: bytes a source sent, when NIXL
  reports them. KVCR counts no bytes on the reader side of a peer read.
- `kvcr_duration_seconds[<scope>,<result>].count`: operations by result, such
  as `success`, `partial` or `failed`.

With KVCR 0.2.0, a peer read that finds none of its pages counts as `failed`.
From KVCR 0.2.1, its result is `miss` when the peer does not hold the pages,
and blocks not delivered are counted by reason under
`kvcr_unserved_blocks[<scope>,<reason>].counter`.

## Remote hints

`enable_remote_hint` is off by default; without it, KVCR reads no other
replica's DRAM and, unless `share_replicated_kv` is on, binds no control
endpoint (each rank still binds its NIXL listen port). Add
`"enable_remote_hint": true` to the extra config to turn it on.
When on, lookups and reads consume the request's `kv_hints` (protocol version
0.1; `kv.fetch` actions, version 1.0, copy mode). An action whose `no_retain`
is anything but `false` or `null` is skipped without a log message, because
this version does not forward retention marks. A hint names a source replica's
`tcp://` control endpoint, and each rank fetches from the same shard offset
there. Hints are caller-supplied and unauthenticated: enable them only where
the request source is trusted and every advertised endpoint is a peer you
intend to read from. For salted or adapter-keyed requests, only pages bound to
the request's own event IDs are fetched. A query is advisory; terminal
delivery decides which pages are usable.

A hint names logical pages, and the inventory advertises only pools that hold
every page, so it cannot prove that the peer holds a trailing pool's (SWA,
Mamba) window. With `fetch_hinted_trailing` (the default), a hinted page counts
for trailing pools too, and the window is fetched from the peer with the rest of
the prefix. If the peer no longer holds it, the hybrid prefetch is discarded
whole and the request recomputes, as for a hinted full page that misses. With
it off, trailing pools count only pages in local DRAM, so a replica restores a
hinted prefix only up to where it last wrote that request's trailing state
itself, and a request new to the replica restores nothing. The option is an off
switch until router hints carry trailing-state residency.

Trailing windows are more likely to be present when each pool's
`local_dram_pool_pages` matches its share of the writes. The default split
follows the host pools, which can give SWA a much smaller share than SGLang
writes to it, so its windows age out first.

With an explicit `control_advertise_host`, remote hints also report the
worker's control endpoint to a router (see below). Without
`publish_inventory`, Dynamo's router then treats the worker's GPU and HiCache
host pages as fetchable too, but a peer's KVCR serves only its own DRAM, so
many of those hints miss and the target recomputes. Use `publish_inventory`
with Dynamo's `kvcr` worker-selection policy.

For models with trailing/checkpoint pools (SWA, Mamba, DeepSeek V4 states),
peer reuse is effectively disabled in this version. A hinted page does not
prove that the peer holds the checkpoint state, so those pools count only local
hits, and every restorable prefix must end where the checkpoint is in local
DRAM. Peer pages cannot extend a prefix past that point. Confirming peer
checkpoint state is left to a follow-up.

## Shared replicated KV

With `"share_replicated_kv": true`, a deployment whose KV is replicated across
attention TP ranks (MLA: DeepSeek V2/V3/V4, GLM and Kimi DSA indexers) keeps
one copy of those pools per replica, on the rank HiCache elects as their writer
(TP rank 0), as HiCache's other backends do. The other ranks hold no KVCR DRAM
for them: they restore each page from the writer's KVCR on the same host,
through its control endpoint, and defer lookups to the writer (HiCache takes
the minimum hit across ranks). Pools HiCache keeps per rank (Mamba/KDA state,
MHA draft pools) stay per rank. It applies only with one node per worker
(`--nnodes 1`) and attention CP=1; otherwise, or when it is off, the startup log
warns that every rank keeps a copy.

Costs: each rank's control endpoint exists (bound to `127.0.0.1` unless remote
hints or `control_host` say otherwise), unauthenticated to anything that can
reach it. Every non-writer read is a peer pull from the writer: a restore of a
shared pool no longer runs TP local reads in parallel, but goes through the
writer's one KVCR source, which serves its own read and every sibling's pull of
the same pages at once (and remote replicas' ranks, with remote hints). On
DeepSeek-V2-Lite at TP2 with `sm` in `UCX_TLS`, restores took about 1.5 times
as long as with a copy per rank; the cost grows with TP. A replica reads pages
its writer lacks from the router-hinted replica only after the writer answers.
The default deadlines stay per rank (one batch at 250 MB/s); raise
`operation_timeout_ms` if the writer's link cannot serve TP batches at once
well within it. With KVCR 0.2.0, a writer whose progress stalls past
`operation_timeout_ms` stops serving peers until restart (logged as an error):
its replica then misses in L3 for the shared pools. Include `sm` in `UCX_TLS`
so same-host pulls use shared memory.

## Inventory publication (Dynamo KV state agent)

With `"publish_inventory": true`, each rank reports what its KVCR DRAM
actually holds as KV events, so a KV-aware router (Dynamo's KV state agent)
can tell KVCR residency apart from SGLang's own GPU and HiCache host pages and
send `kv.fetch` hints that name a peer which really holds the prefix. It
requires remote hints and an explicit, peer-reachable, non-loopback
`control_advertise_host`; startup fails otherwise:

```json
{
  "enable_remote_hint": true,
  "publish_inventory": true,
  "control_advertise_host": "<reachable-worker-host>",
  "control_port": 32100
}
```

KV events must be on, with a ZMQ publisher in Dynamo format, e.g.
`--kv-events-config '{"publisher": "zmq", "endpoint": "tcp://*:5557",
"topic": "kv-events", "format": "dynamo"}'`. A wildcard bind is advertised on
`control_advertise_host`; the raw-event endpoint must be reachable from the
state agent's host as well. Startup fails for another format, a null or
connect-mode publisher, an IPC endpoint or a loopback bind.

The KVCR-owned events go out on the worker's ordinary KV event stream: the
`/owner/<id>` topic suffix only separates engine incarnations, so any
subscriber to the configured topic (or to all topics) receives them.
sgl-router and sgl-kv-indexer skip events that carry an `ownership`, so they
keep routing on the worker's own GPU and HiCache pages; Dynamo's state agent
is what reads them.

What SGLang reports at startup (`scheduler_infos` of the engine):

- `kv_hint_sources`: one source per DP replica, from its first shard:
  `dp_rank`, `source_control_endpoint` (`tcp://host:port`), `capabilities`
  `["router_hint"]` whenever remote hints are on with an explicit
  `control_advertise_host`, plus `"kvcr_inventory"` and a `cache_owner_id`
  when publishing. The owner ID is Dynamo's `CacheOwnerId`,
  `<ns[:32]>:<ns[32:]>/0000000000000000/<uuid>`: the indexer domain is the
  64-hex storage namespace, the cluster field is fixed, and the incarnation is
  a per-process UUID, since KVCR's DRAM does not survive the process.
- `kv_event_sources`: per DP replica, the publisher's endpoint, `topic`
  (the configured topic plus `/owner/<sha256 of the owner>`), `block_size`
  and `format`.

Only the Python engine's `scheduler_infos` carries these: the Rust frontend's
gRPC `GetServerInfo` reports `kv_event_sources` without `format` and has no
`kv_hint_sources`, so attach owners from `scheduler_infos`.

Events are `BlockStored`/`BlockRemoved` with `ownership: "kvcr"` and medium
`CPU_PINNED`, published from KVCR's native residency (not from an acknowledged
write). Each page is decided on its own; like SGLang's other events, the stream
may combine consecutive pages into one event (a parent-to-child chain of
stores, or removals). A page is stored once every attention TP x CP shard holds
it (the writer alone with `share_replicated_kv`) in every pool that must hold
all pages (trailing SWA/Mamba/state pools are not advertised), and removed as
soon as any shard drops it. `/flush_cache` leaves KVCR DRAM and these events in
place: its `AllBlocksCleared` carries no ownership, and Dynamo clears only the
worker's own residency for it. Event identities come from the HiCache tree
backups and prefetches that move a page; a page resident only through a
decode-side offload backup is not advertised.

End to end with Dynamo: start `python -m dynamo.kv_state_agent` in the
workers' namespace, then the frontend with the `kvcr` worker-selection policy,
which is what sends `kv.fetch` hints (with only `--router-mode kv`, the default
policy sends none):

```yaml
# worker-selection.yaml; add prefill/decode roles for disaggregated serving.
worker_selection:
  aggregated:
    type: kvcr
    parameters:
      shared_cache_multiplier: 0.5  # > 0 credits prefixes fetchable from a peer
```

```bash
python -m dynamo.frontend --router-mode kv --router-policy-config worker-selection.yaml
```

Keep the frontend's event-driven local indexer (no predict-on-route), which
fetch-source discovery requires. Then start `python -m dynamo.sglang` workers
with HiCache, this backend and the options above, KV events on. Each worker
attaches its owners to the state agent from this startup metadata. The router
then routes on, and hints from, actual KVCR residency, and a worker fetches
hinted pages from that peer's KVCR DRAM. See Dynamo's SGLang README
("KVCR-owned inventory") and router docs ("KV Fetch Hints").

Limits of this version: with remote hints or inventory, each worker runs on one
node (`--nnodes 1`; peers may be on other hosts), and the backend must be
configured at launch (no runtime attach or detach). Dynamo's state agent also
requires one tokenizer worker for inventory: with `--tokenizer-worker-num` above
1, Dynamo serves each tokenizer worker as its own router instance (gateway
mode), and it rejects the attach.
Inventory is process-local and starts empty: each page is announced once, so
pages stored before the worker attaches to the state agent stay unknown to the
router, and a dropped event (a ZMQ sequence gap) stops the inventory until the
worker restarts. Warm KVCR only after the worker is attached. With KVCR 0.2.0,
a rank whose progress stalls past `operation_timeout_ms` stops serving peers
until restart (logged as an error), but its residency stays advertised, so the
router keeps hinting it: restart such a worker.

## Failure handling

Successful or missed operations must reach terminal native completion before
HiCache can reuse their buffers. If native transfer state is uncertain, the
worker exits (`os._exit(1)`) because HiCache cannot quarantine pages that NIXL
may still access. Startup, progress and shutdown failures likewise must not
release registered memory while native access may remain possible. The `kvcr`
version and the options are checked when the backend is created; the per-pool
DRAM split and the control and NIXL listen ports when the cache attaches its
host pools, which fails the launch if a port is taken (the ports stay reserved
until KVCR starts). Memory registration happens on the first storage operation
(a draft sidecar pool may still register until then), where a failure
terminates the worker.

A peer that dies or hangs during a fetch is the main case of an uncertain
transfer. Nothing fails fast: the reading rank's prefetch IO waits until
`abandon_timeout_ms`, and then the worker exits, because KVCR cannot prove that
the source will not still write into the HiCache host pages. The fetch becomes
a miss only if the peer answers KVCR's probe before it has started writing, or
its write finishes within `abandon_timeout_ms` of the read. A peer that
restarted mid-transfer still leaves the pull uncertain: proving a restarted
source dead needs KVCR's guard, which this backend does not run. A source whose
own write is still running past its abandonment deadline exits as well.

## Validation

```bash
python test/registered/unit/mem_cache/test_kvcr_storage.py -v
python test/registered/unit/mem_cache/test_kvcr_endpoints.py -v
python test/registered/unit/mem_cache/test_storage_inventory.py -v
```

These CPU tests replace the native transport with a byte-copying fake; none of
them start real KVCR or cover peer reads across hosts, model accuracy or
inference performance.
