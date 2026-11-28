# Durable session ledger

The durable ledger is available through the opt-in `/v1/durable` HTTP API. The
existing `/generate` contract and streaming Session API retain their own behavior.
The endpoint reconstructs committed tokens in a fresh request. Compatible native
DSV4.1 workers can publish and restore boundary checkpoint artifacts.

`durable_store.SessionStore` defines the storage boundary;
`sqlite_store.SQLiteSessionStore` is the single-owner reference backend. It uses
only the standard library and does not import torch. Its synchronous methods
belong in the separate session service. Serving uses the asynchronous JSON client
and coordinator, never a database connection per GPU worker.

## Service and HTTP API

Provision a private directory on a reliable local volume, then start the ledger
independently of serving:

```bash
python -m sglang.srt.session.durable_service \
  --database /var/lib/sglang/sessions/facts.db \
  --socket /var/lib/sglang/sessions/ledger.sock

python -m sglang.launch_server --model-path MODEL_PATH \
  --durable-session-store-socket /var/lib/sglang/sessions/ledger.sock \
  --durable-session-model-identity IMMUTABLE_MODEL_TOKENIZER_RECIPE_ID \
  --durable-session-tenant-id tenant-a
```

The identity must cover immutable weights, tokenizer and compute recipe. It is
assigned by the deployment, not accepted from an inference request. The server
also binds weight version, dtype and quantization. Hot weight/version updates
are refused on a serving process configured for durable replay; change its
identity when restarting with different weights. Tenant scope is assigned by
the server and inherits the HTTP server's API-key policy.

The Unix socket has mode 0600. Only one service may own its socket or database;
restarting after a crash can replace its stale socket. RPC uses a closed set of
JSON records and operations, with a 32 MiB frame limit and finite timeout. No
pickle or arbitrary method/class lookup crosses this boundary. An unavailable
ledger returns an error, never an invented durable acknowledgement.
Run the ledger and its workers from the same revision. The ledger migrates
the SQLite schema when it starts.

Create a session with `POST /v1/durable/sessions`:

```json
{"session_id":"s1"}
```

The response contains `key.incarnation_id`. Supply that incarnation on every
write. Generate a turn with `POST /v1/durable/generate`:

```json
{
  "session_id":"s1",
  "incarnation_id":"INCARNATION_FROM_CREATE",
  "branch_id":"main",
  "turn_id":"t1",
  "expected_head_version":0,
  "idempotency_key":"s1-main-t1",
  "input_mode":"append",
  "input_ids":[100,200],
  "input_revision":"tokenized-v1",
  "sampling_params":{"temperature":0,"max_new_tokens":16},
  "stream":false
}
```

`input_ids` is always the new suffix; the service prepends committed history.
It does not guess whether an input is a suffix or a complete prompt. This first
surface accepts one tokenized text sequence, with native sampling/grammar
parameters; it does not combine with multimodal input, embeddings, beam search,
parallel samples or legacy Session parameters. Prompt replacement/compaction
needs an explicit future mode. Automatic truncation is refused. Requests can
use a colocated worker or a Decode worker with a configured Prefill peer.

The final response has `meta_info.durable_session` containing `commit_id`,
`head_version`, `event_seq`, `durable=true` and
`checkpoint_status="unavailable"`. Streaming chunks before commit contain
`durable=false`. Their tokens are provisional and are not guaranteed after a
crash. A completed retry with the original key, payload and expected version
returns the saved response, including when the branch has since advanced.
No inference or tool is re-executed to produce that response.

`GET /v1/durable/sessions/s1?include_tokens=true` returns the current head and
committed token IDs. Add `include_checkpoints=true` to see published per-rank
descriptors for that head, with `tp_rank` and `tp_size` when present in the
descriptor. Older descriptors without rank metadata return `null` for both
fields. `complete_rank_set` identifies descriptors in a published group that
covers every rank within one compatible layout and boundary. Restore also
verifies the referenced cache objects. `POST /v1/durable/sessions/s1/close` takes
`{"incarnation_id":"..."}`. Harness events use
`POST /v1/durable/sessions/s1/events`, with `incarnation_id`, `idempotency_key`,
`kind` and a JSON-object `payload`. The optional `branch_id` defaults to `main`.

### Branches at committed turns

Create a branch with `POST /v1/durable/sessions/s1/branches`:

```json
{
  "incarnation_id": "INCARNATION_FROM_CREATE",
  "branch_id": "explore",
  "source_branch_id": "main",
  "source_commit_id": "COMMIT_FROM_RECEIPT",
  "checkpoint_boundary": 512
}
```

Supply both source IDs to fork from a committed ancestor of the named live branch
in the same session incarnation. Omit both to create an empty branch.
`checkpoint_boundary` is optional. When supplied, the source commit must have
published a complete rank set at that boundary. The fork retains the rank-set
manifests and their private state objects through checkpoint TTL while the
fork's claim is live. Native HiCache retention controls the availability of
C1/C2 pages. The worker can replay the committed history if a cache dependency
is missing.

The fork starts at head version zero with the ancestor's committed token
history. Its turns, writer epochs and event sequence advance independently.
Repeating the same creation returns the existing branch and its current head.
To append, use `branch_id: "explore"` and the branch's expected head version.

`GET /v1/durable/sessions/s1/events?branch_id=explore` lists the branch's
events. Pass `through_commit_id` to read the events of a reachable ancestor's
source branch through that commit's event sequence. The response preserves
the original sequence numbers and branch IDs.

Close one branch with `POST /v1/durable/sessions/s1/branches/explore/close`
and the incarnation ID in the body. Close fences its writer immediately.
After grace, GC retains the closed branch's facts through the last commit
reachable from any surviving branch and reclaims its unreferenced tail.
Closed branch IDs remain reserved within the incarnation.

The coordinator renews the writer during inference, closes cancelled inference
generators, and releases the writer before yielding the final response. The
scheduler's ordinary request retirement owns GPU slots; waiting for a ledger
commit does not retain an old Session/Req or request-private GPU allocation.
When an acquisition is cancelled or its reply is lost, the coordinator checks
and releases the lease by owner and epoch. If the ledger stays unreachable,
the lease deadline bounds how long that attempt can hold the writer.

### Optional DSV4.1 checkpoint publication and restore

Set `--durable-session-checkpoint-dir` on a colocated DSV4.1 CUDA worker
with native C1/C2 HiCache storage, an explicit compatible L3 namespace,
`--hicache-write-policy write_through` and `--disable-overlap-schedule`.
The checkpoint directory stores private SWA state. Ordinary HiCache writes
supply the immutable C1/C2 generations. The worker captures an eligible
non-speculative target step only when it actually reaches a page boundary.
The background publisher associates each rank's artifacts with the turn after
the ledger commits it. The final generation receipt confirms the turn facts.

On a later turn, a compatible colocated worker can read the exact C1/C2
generations and the SWA state from a prior committed boundary. Each rank
validates its artifacts and active writer attempt before admission. The
worker installs the prefix in newly allocated private slots after every rank's
copy completes, then prefills from that boundary. When a dependency, lease or
reservation is unavailable, the worker uses ordinary HiCache and token replay.
The continuation uses the stored token IDs in either case.

### Prefill–Decode deployments

Run both workers with access to the same durable ledger socket and set the
same durable tenant, immutable model identity and bootstrap port on both.
On Decode, set `--durable-session-prefill-url` to the Prefill worker's HTTP
base URL and send `/v1/durable/generate` to Decode. The reference ledger
socket supports same-host deployments. Configure matching worker auth keys
when using HTTP authentication. The Prefill handoff uses the standard
admin-optional auth policy and validates the ledger attempt before inference.

Decode holds the writer lease and commits the final accepted tokens. Prefill
reads the admitted input and sampling settings in one fenced ledger snapshot,
revalidates the attempt after the read, and returns after native KV and state
transfer. Decode checks the writer epoch after native transfer and any local
HiCache load-back complete. With compatible
artifacts, Prefill restores its private checkpoint and computes the remaining
tokens. If only Decode's native prefix pages survive, Prefill reconstructs and
transfers fresh SWA and request state. A failed cached handoff can retry once
with a new writer epoch and isolated cache salt before any output is exposed.

## Required facts

The ledger stores normalized append-suffix token IDs, model identity, prompt and
interaction provenance, sampling parameters, accepted output IDs, displayed text,
finish reason, usage and independent harness events. Callers must supply the
actual normalized input and the final accepted output after stop/grammar
truncation. The ledger does not perform tokenization, sampling, truncation, or
tool execution.

`model_identity` must identify immutable model weights and adapters and the
compatibility of the input representation. A mutable repository name alone is
insufficient. `prompt_metadata_json` carries position/segment and prompt revision
information. `interaction_json` can retain raw messages/tool schema or stable
external event references whose retention covers the session. Neither a
temporary media URL nor a placeholder token is a durable multimodal input; the
first integration is text-only.

```python
from sglang.srt.session.durable_types import TurnRequest, TurnResult
from sglang.srt.session.sqlite_store import SQLiteSessionStore

# The parent directory must already exist on a reliable local volume.
with SQLiteSessionStore("/var/lib/sglang/sessions.db") as store:
    session = store.create_session("tenant-a", "session-1")
    lease = store.acquire_writer(
        session.key, "main", "worker-incarnation-1",
        expected_head_version=0, lease_seconds=60,
    )
    request = TurnRequest(
        turn_id="turn-1",
        idempotency_key="request-1",
        input_ids=(100, 200),  # Append suffix, never guessed from its length.
        model_identity="immutable-model-and-adapter-fingerprint",
        input_revision="prompt-template-revision-1",
    )
    admission = store.begin_turn(
        lease, request, expected_head_version=0, attempt_id="attempt-1",
    )
    receipt = store.commit_turn(
        lease, admission,
        TurnResult(output_ids=(300,), output_text="response", finish_reason="stop"),
    )
    # Only now may a caller acknowledge this turn as durable.
    store.release_writer(lease)

# New service / new worker: required history is independent of every KV cache.
with SQLiteSessionStore("/var/lib/sglang/sessions.db") as store:
    session = store.get_current_session("tenant-a", "session-1")
    assert store.read_history(session.key, "main") == (100, 200, 300)
    assert store.get_turn(session.key, "main", "request-1").receipt == receipt
```

The full normalized input is durable when `begin_turn` returns. An admitted turn
does not advance the branch head. `read_turn_input` recovers that input even
before an output commits. `read_history` returns only the selected committed
history. It raises `HistoryCorrupted` for missing or corrupt required content;
there is no fallback that substitutes another prompt.

## Concurrency and retries

- A head version identifies the parent used by admission and is checked again
  during the output transaction. Exactly one turn can advance a given version.
- Writer epochs persist across restarts. Acquisition and explicit release fence
  prior writers; renewal retains the epoch. Lease expiry uses the service's
  clock. An owner must include its worker incarnation.
- Replacing an unfinished attempt requires a new writer epoch. A delayed duplicate
  admission cannot switch an active turn back to a superseded attempt.
- A turn key binds the complete input facts and expected parent version. Changed
  payloads raise `IdempotencyConflict`. Completed retries return the original
  receipt even if the old lease expired or the branch has since advanced.
- The output transaction atomically inserts the immutable commit, accepted-token
  delta, ordered event and idempotency result, and updates the branch head. A
  receipt is returned only after SQLite commits.
- Harness events have their own idempotency namespace and sequence positions;
  they do not advance the head version. Unknown tool execution status remains
  unknown. This library never executes or retries a tool.
- Close publishes a tombstone and invalidates leases. Reusing a session name
  creates a fresh incarnation; old callbacks cannot revive it. TTL expiry rejects
  reads and writes. Periodic collection fences expired incarnations and reclaims
  their unshared history after a grace period.

## Storage and durability

Tokens are immutable, tenant-scoped, content-addressed chunks linked to their
parent chain. Each turn adds only its new input/output deltas. Session deletion
does not delete content shared by another live session. Chunk checksums and
lengths, admission input digests, and immutable commit digests are validated on
read. Deduplicated chunks are checked before a new reference is acknowledged.

Required facts are in SQLite, with WAL, FULL synchronization, foreign keys and
transactional schema initialization. The initial database directory entries are
also synchronized. Only this application's known schema is accepted; unrelated
databases and unknown versions fail closed. The reference backend must have one
service owner; its connection cannot be inherited across a fork or shared across
threads. This is not a multi-node database service or an NFS deployment contract.

CPU tests establish process-crash recovery, including SIGKILL before publication
and after commit, and exercise the real service/HTTP boundary with inference
replaced. The model integration test is
`test/registered/e2e/session/test_durable_replay.py`: it restarts both serving and
ledger, with radix cache disabled, then checks the exact committed history and
the new worker's prompt length. Neither suite establishes host power-loss safety,
storage-node failure tolerance or replication. The full DSV4.1 P/D fault and
performance matrix remains required for phase 1 completion.

`BoundaryCheckpoint` holds fixed-generation prefix pages and separately
checksummed, rebuildable private state. The internal ledger can associate a
verified descriptor with its immutable turn and producing attempt. The
DSV4.1 codec derives the required state from the native layout and verifies
both the prefix and state before offering them to the device restore caller.

Fixed-generation lookup on File requires a `dsv4_cache_namespace` with
`checkpoint_id` and `compute_recipe`, as on Mooncake. File uses a versioned
subdirectory of the configured storage directory. Legacy File deployments
retain their ordinary prefix lookup behavior.

The physical snapshot profile covers the native paged SWA tail at a fully
materialized, page-aligned target boundary with all C2 pairs complete.
Separate CUDA events mark when a caller can release source pages and staging.
Host-to-device restore stages FULL and SWA pages independently of the request
row. The scheduler can service other requests and aborts while the copy runs.
It installs the new row after every TP rank acknowledges the copy and the
ledger revalidates the writer. An aborted or expired restore keeps its host
and device allocations until all ranks finish. Publisher shutdown drains
started D2H and file writes before dropping their buffers.

## Retention and capacity

Set policy on the ledger service. The limits apply to the whole database.

| Ledger option | Behavior |
| --- | --- |
| `--required-history-max-bytes` | Limits retained UTF-8 facts payloads. The service rolls back a new admission, turn commit or harness event that exceeds the limit and returns HTTP 507. Completed retries still return their saved receipt. |
| `--metadata-max-branches` | Limits branch records, including the main branch of each session and closed branches. Under pressure the ledger reclaims the oldest fully collected session incarnations. It returns HTTP 507 for a new session or branch if active and grace-period records exhaust the limit. |
| `--checkpoint-max-bytes` | Limits distinct prefix and state bytes referenced by checkpoint manifests. It also caps private files, including orphan and staging files, during upload. Quota refusal leaves committed facts available for replay. |
| `--checkpoint-max-count` | Limits published manifests. Each TP rank publishes one manifest. Allow enough room for a new full rank set to finish while its predecessor is retained. |
| `--checkpoint-ttl-seconds` | Expires unclaimed optional manifests by publication time. The ledger retains the latest eligible complete rank set per branch and compatible storage profile, plus complete boundaries explicitly referenced by forks. |
| `--retention-grace-seconds` | Defaults to 300 seconds. Retains the facts of a tombstoned session through the grace period. Unreferenced state files get a grace period from the first scan that observes them. |
| `--gc-interval-seconds` | Defaults to 60 seconds. Controls how often the ledger checks for expired facts, prunes optional descriptors and sweeps managed private files. |
| `--checkpoint-dir` | Enables physical GC for the same-host directory also supplied to workers through `--durable-session-checkpoint-dir`. The directory belongs to one ledger. |

The service reclaims only token chunks unreachable from every surviving
committed or admitted turn. With a branch metadata limit, an expired record
can be removed once the entire session's grace period and payload collection
are complete. Requests for a removed incarnation report `SessionNotFound`.
Closed branch IDs remain reserved while their incarnation is live, and a
recreated session name always receives a fresh incarnation. Lowering the
limit preserves live sessions and their branch records. New records can
be admitted when sufficient capacity becomes available. Without a metadata
limit, the ledger keeps the tombstones of purged incarnations.

The history limit measures serialized payloads. The branch limit measures
metadata records. SQLite reuses freed database pages, and the database and
WAL file sizes also include allocator, index and journal overhead.

Private state readers and publishers hold cross-process File leases. Before
unlinking an orphan, the collector takes the exclusive lease and reads current
references from the ledger. Native C1/C2 generations remain under the File or
Mooncake backend's own retention policy. Restore verifies that all required
objects are still available.

When a namespaced DSV4.1 File backend opens, it reclaims abandoned temporary
payloads and manifests from its `.dsv41-staging` directory. Active writers
hold a lock on each staging file through the atomic rename. Completed native
pool files and their publication manifests count against the configured
File LRU capacity for their storage owner. A capped backend adopts the
existing manifests it can identify in its namespace when it opens.

SQLite schema v5 records the end of a tenant-scoped, immutable page chain in
each checkpoint manifest. Appending pages with an unchanged prefix adds only
new chain links and page descriptors. When a backend publishes a replacement
generation, the ledger can retain both exact versions and share unchanged page
descriptors. Restore verifies the chain and reconstructs its ordered bundle
references before the native backend reads them. Collection retains links
reachable from any surviving manifest and releases unused generations from the
ledger's quota accounting. Opening an older ledger migrates its valid manifests
transactionally and preserves the exact generations they named.

Schema v6 records a short publication hold when a native multi-rank snapshot
publishes successfully. The hold lets an incomplete rank set survive a GC pass
during the publisher's retry window. Restore still requires the complete set.
Explicit checkpoint TTL and quota still apply during publication.

The local `retention_usage` RPC reports `required_history_bytes`, `prefix_bytes`,
`boundary_state_bytes`, `draft_bytes`, `orphan_bytes`, `staging_bytes` and
`checkpoint_count`. Prefix and boundary-state usage counts distinct referenced
objects. The two filesystem counters come from the last completed sweep.
`staging_bytes` covers unfinished files. The supported codec has no draft state.
Binaries without explicit capacity limits default to unlimited accounted bytes
and manifest count.
