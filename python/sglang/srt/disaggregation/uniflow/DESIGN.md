# UniFlow KV transfer backend

`--disaggregation-transfer-backend uniflow` selects a native KV transfer backend
for prefill/decode disaggregation built on the `uniflow._core` binding. Transfers
are prefill-driven: decode publishes where each request's KV pages, aux data, and
state must land, and prefill writes them into decode memory with one-sided
UniFlow `put()`. Control messages use the `CommonKVManager` ZMQ side channel, and
rank discovery reuses `CommonKVBootstrapServer` unchanged.

## Scope

The backend transfers paged KV, aux data, and mamba, SWA, or DSA state over
one-to-one prefill/decode rank routing: each prefill rank serves one decode rank
and each decode rank waits for one prefill response. This covers equal attention
TP sizes, and MLA models without linear-attention layers with a larger prefill TP
whose extra prefill ranks are dummy ranks: they get METADATA with empty KV and aux
frames, move no data, and send no STATUS.

The manager raises `ValueError` at construction for:

- attention CP != 1, PP != 1, or decode context parallelism (`--dcp-size` > 1);
- hisparse or `SGLANG_MOONCAKE_CUSTOM_MEM_POOL`;
- a state type other than mamba, SWA, or DSA, or a state type count that differs
  from the number of state components;
- a non-positive `SGLANG_DISAGGREGATION_UNIFLOW_TRANSFER_TIMEOUT_MS`;
- mismatched pointer and length counts for KV, aux, or state buffers.

If `uniflow._core` cannot be imported, it raises `ImportError` before
`CommonKVManager.__init__`, so no socket or thread is created. Routing that is
not one-to-one is rejected per request at receiver init: the room fails with a
reason and decode sends ABORT, so prefill does not hold the KV until its bootstrap
timeout.

## Design principles

- Build on the common manager, sender, receiver, and bootstrap server; override
  only the transfer path, the control messages, and status and failure handling.
  `CommonKVSender` sends and polls, and `CommonKVReceiver` registers, publishes
  metadata, and polls, through the manager hooks UniFlow implements
  (`add_transfer_request` and the REGISTER and METADATA message builders).
- Keep the object model small. `UniflowKVManager` (one per engine rank) is the
  protocol: it owns the side-channel threads, the decode peer cache, per-room
  transfer state, and the transfer timeout, and plans every put as `Copy` byte
  ranges over `UniflowBufferKey` names (`buffers.py`). `UniflowTransport`
  (`transport.py`) implements the per-backend `Transport` interface
  (`disaggregation/transport/base.py`) and owns the UniFlow agent, registered
  segments and export ids, imported peer segments, connections, puts, and the
  accept loop. `UniflowKVSender` adds only parked-abort intake and worker
  wake-ups on `abort()` and `clear()`; `UniflowKVReceiver` adds the one-to-one
  routing check, its own ABORT frame, and an immediate failure when no prefill
  peer resolved.
- Fail fast at init on an unsupported configuration or a missing binding, and
  surface every later failure as `KVPoll.Failed` with a reason, raised as
  `KVTransferError`, rather than hanging or silently falling back.

## Transfer contract

1. When decode resolves a prefill peer it has not cached, it sends REGISTER with
   its agent id and the export ids of its KV, aux, and state segments.
2. Per request, decode sends METADATA to each prefill peer: destination KV page
   indices, aux index, state indices, and decode prefix length. Decode's waiting
   timeout starts here.
3. The prefill transfer worker waits, up to the bootstrap timeout, until the
   room's METADATA and its decode peer's REGISTER have both arrived, then
   connects to the decode agent and imports its segments on first use.
4. For each chunk, the worker synchronizes the chunk's ready event when the
   scheduler attached one for an early send, then puts the KV pages in one batch
   with one request per KV segment per run of pages contiguous on both sides.
5. On the last chunk, the worker puts aux (required when aux segments are
   registered) and state, even when the chunk has no KV pages.
6. Prefill reports only the terminal status: STATUS with Success, or with Failed
   and its reason. Until it arrives, the receiver's `poll()` returns
   `WaitingForInput`.

Prefill pushes because it knows when each chunk's KV is ready. KV, aux, and state
are separate put batches; each must complete within
`SGLANG_DISAGGREGATION_UNIFLOW_TRANSFER_TIMEOUT_MS` (milliseconds, default 30000).

## Wire protocol

| Message | Direction | Frames | Notes |
|---|---|---|---|
| REGISTER | decode to prefill | 3 | JSON agent id and base64 export ids |
| METADATA | decode to prefill | 10 | empty KV and aux frames: dummy rank; aux index -1: no aux |
| ABORT | decode to prefill | 6 | room, reason, and the decode address for the ack |
| STATUS | prefill to decode | 5 | common status message, `GUARD` tag, reason frame |
| ABORT_ACK | prefill to decode | 3 | common deferred-release ack, not `GUARD`-framed |

Every message except ABORT_ACK starts with `GUARD`; the `conn.py` module
docstring gives the layout. UniFlow speaks only the legacy control-plane wire
(Header Ver 0), which is what it advertises on `/route`. Prefill logs and drops messages without it, and
REGISTER, ABORT, or METADATA messages with fewer than 3, 3, or 8 frames. An
ABORT's reason and decode address, and a METADATA's state indices and decode
prefix length, are optional. Prefill ignores unknown message types without
logging.

With `SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE` (on by default), decode
holds the pages of a failed or aborted room until every prefill rank acks its
ABORT or `SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT` expires.
Prefill answers an ABORT that carries the decode address, including one for a
concluded room, with ABORT_ACK once every put queued before the ABORT has
returned, unless a put for the room failed (see
[Failure and abort semantics](#failure-and-abort-semantics)).

## Threads and ordering

Both roles run an accept thread. Prefill runs a message thread (REGISTER,
METADATA, ABORT) and one FIFO transfer worker that runs chunks and ABORT_ACKs in
enqueue order, so the scheduler never blocks on put completion. Decode runs a
message thread (STATUS, ABORT_ACK) and the common heartbeat checker, which fails
in-flight rooms of a prefill whose bootstrap server stops answering `/health`.

One worker keeps per-room chunk order, confines connection use to one thread, and
orders each ABORT_ACK after every put queued before the ABORT. The cost is
head-of-line blocking: a chunk waiting for metadata (up to the bootstrap
timeout), a put waiting for completion (up to the transfer timeout), or an RDMA
shutdown after a failed put (no deadline) delays every room queued behind it. The
worker skips queued chunks of rooms that already concluded.

## Failure and abort semantics

- Failed is terminal: status never leaves Failed, and a last chunk that completes
  after its room failed reports Failed to decode, not Success.
- A failed put keeps a reason already recorded for its room, such as a decode
  abort that raced it, and sender and receiver `abort()` keep an existing reason
  over the generic one.
- Timeouts (seconds, default 300): prefill fails a room still bootstrapping
  `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` after its sender was created, and the
  worker's metadata wait uses the same bound; decode fails a room
  `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` after METADATA and sends ABORT.
- A decode ABORT for a live room clears its transfer info and fails it with the
  decode's reason. One that arrives before the prefill sender exists is parked (at
  most 4096, oldest evicted) and the sender's constructor fails the room. Before
  the KV put, and before the aux and state puts of a last chunk, the worker skips
  a room that was stopped meanwhile.
- A failed put (error, timeout, or binding exception) poisons the room's
  ABORT_ACK, as a failed Mori or NIXL write does, drops the cached decode peer,
  and calls the connection's `shutdown()` before anything is reported. If
  shutdown returns, decode is told Failed; if it raises, prefill does not send
  Failed and leaves decode to its timeouts. Either way decode releases the pages
  at its deferred-release timeout (without deferred release: on Failed, or at its
  waiting timeout), without proof that the writes stopped. A new request on the
  same room is acked again. The next transfer to that decode agent reconnects.
- Other errors, such as a segment count mismatch or a missing aux index, fail the
  room and notify decode at once.
- A prefill sender abort tells decode Failed, as the common sender does for every
  backend. While the worker is putting that room's pages, the abort leaves the
  notice to the worker, which sends it once the put returns, so a decode without
  deferred release never frees pages a put still targets.

## Transport tiers and failed-put shutdown

UniFlow picks one transport per put batch, using a tier only if every request in
the batch has a handle for it on both sides; the backend sets no transport
override. A VRAM-to-VRAM batch on the agent's device tries the intra-host GPU peer
tier (P2P/XGMI on AMD, NVLink on NVIDIA), then RDMA, then TCP; any other batch,
including aux in host memory, tries RDMA, then TCP. TCP is compiled in only when
UniFlow is built with TCP enabled, as its HIP build is, and registered only when a
non-loopback bind address resolves.

| Tier | What `shutdown()` waits for |
|---|---|
| Intra-host GPU peer | nothing; queued GPU copies still complete |
| RDMA | pending and in-flight work to drain, with no deadline |
| TCP | local lanes and threads; bytes handed to the kernel may still land |

So an ack after a failed put would be safe only on the RDMA tier. The backend
cannot tell which tier carried a batch, so it never acks a room whose put failed.

Decode does not always wait for either message. With
`SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE`, it releases an aborted
request's device pages without an ack once
`SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT` (default 30 s) expires.
That equals the default transfer timeout, and RDMA shutdown has no deadline, so on
any tier a put that stalls to its deadline can still be writing when decode
releases the pages. A deferred-release timeout well above the transfer timeout
narrows this window but does not close it.

## Transport interface

`UniflowTransport` maps the `Transport` methods onto the binding:

| Method | UniFlow |
|---|---|
| `register(key, ptr, length, device)` | one-entry `register_all()` |
| `deregister(keys)` | drops the registered segments; destroying a segment deregisters it |
| `write` / `write_all` | one `put()` batch per call, with one request per range row |
| `status` | polls the batch's future without blocking |
| `close` | shuts down the connections it opened and drops every registration |

Its other methods are UniFlow-specific. `register_all(registrations)` takes the
same `Registration(key, ptr, length, device)` entries as the Mooncake and NIXL
transports and calls `register_segment` per entry, as VRAM on `device` or as DRAM
with device id -1 for host memory (`device` -1); there is one segment and export id
per key, because REGISTER carries an export id per buffer. `create()` builds the agent,
`export_ids()` feeds REGISTER, `import_registration()` imports a decode peer's
segments and then connects, `disconnect()` shuts a peer's connection down,
`wait_all()` blocks on put batches up to a deadline, and `start_accepting()` runs
the accept loop. `wait_all()` waits inside the binding, which releases the GIL, so a
transfer worker does not poll `status()` from Python while the scheduler runs.

The manager keeps every protocol decision: it keeps KV, aux, and state in
separate `write_all()` calls, so device KV keeps the intra-host GPU peer tier
while host aux does not; it applies the transfer timeout through `wait_all()`;
and it decides to drop and shut down a decode peer after a failed put. A
zero-length buffer, such as an elided DSA index-K layer, is not registered,
exports an empty id, and moves nothing, as in the other backends.

## Correctness requirements

- KV pages, aux data, and state transfer bit-exactly; the last chunk carries aux
  and state even when it has no KV pages.
- The i-th source page index of a chunk writes the i-th destination index of the
  same slice; a slice size mismatch fails the room.
- Missing metadata, put failure or timeout, decode abort, and decode timeout reach
  Failed on both sides without deadlocking the transfer worker.

## Testing

- `test/registered/unit/disaggregation/test_uniflow_backend.py`: CPU tests of
  the connector over a real `UniflowTransport` and a fake `uniflow._core`
  (`python/sglang/test/uniflow_utils.py`).
- `test/registered/unit/disaggregation/test_uniflow_transport.py`: CPU tests of
  `UniflowTransport` alone over the same fake binding.
- `test/registered/amd/disaggregation/test_uniflow_transfer_engine_gpu.py`: KV,
  aux, and state transfer between two GPUs on the real binding.
- `test/registered/amd/disaggregation/test_uniflow_transfer_engine_e2e.py`:
  prefill and decode servers on separate GPUs, with output compared against a
  non-disaggregated server.
