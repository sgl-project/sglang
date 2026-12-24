# sglang-server

`sglang-server` is SGLang's Rust HTTP frontend and request-processing pipeline. It exchanges typed requests and responses with the Python scheduler while keeping latency-sensitive work outside Python.

## Code review principles

1. **Use strongly typed boundaries.** Model every supported protocol shape with structs, enums, and validated newtypes; avoid opaque values such as `serde_json::Value` and `rmpv::Value` in production paths.
2. **Keep one canonical schema.** Rust and Python must derive their wire contracts from one source of truth, aligned with `io_struct.py`, instead of independently duplicating field names, order, defaults, or validation.
3. **Make protocol declarations minimal and declarative.** A reviewer should be able to understand the wire format from its type declarations alone, without tracing fillers, conversion code, macros, or repeated field lists.
4. **Use one representation per semantic stage.** Separate external input, normalized domain data, and wire data, and convert between them once at explicit boundaries; do not keep multiple overlapping representations of the same state.
5. **Design compatibility and safety explicitly.** Version protocols, reject unsupported or malformed inputs clearly, validate lengths and resource bounds before allocation, preserve invariants in types, and test compatibility across the real Rust and Python codecs.

## api.v1 engine instance identity

**Contract.** `GetServerInfoResponse.instance_id` (proto field 16) is an opaque string owning-runtime boot identity. The embedded Rust serving runtime mints a nonempty random UUIDv4 once when constructing `CoreHandle` / `CoreInner`, stores it on `CoreInner`, and exposes it through typed `ServerInfo` and the gRPC info mapper. HTTP `/server_info` carries the same typed field; typed fields override stale `launch_fields` snapshots, including a stale `launch_fields.instance_id`.

**Lifecycle.** The id is stable for one owning runtime across repeated reads, `CoreHandle` clones, and HTTP/gRPC adapters that share that handle. Reconnecting transports or restarting an out-of-process sidecar must not change it. A fresh owning runtime, even with the same host/port/model/version, mints a new value. It is never derived from version, topology, PID, or startup duration, and never minted per RPC. Do not reuse `PortArgs.instance_id` (shared IPC/load snapshot namespace across DP scheduler children; may be reused on worker recovery).

**Distributed scope.** Scope is the embedded Rust runtime that serves this listener and owns the scheduler process. Multiple protocol listeners sharing one `CoreHandle` share the id. Independent DP/node owning runtimes each have their own id. This is not a cluster-wide epoch and does not prove that every TP follower restarted. Server info still uses its normal scheduler round-trip; this field alone is not a health check or request-cleanup proof. An empty field from an older peer means identity is unsupported/unknown; clients must not replace it with static model metadata.

**Compatibility.** Older peers omit field 16; current decoders treat that as an empty id. Legacy readers ignore the new field and keep their `version`. `sglang-api-types` is bumped to 0.2.0 for the schema change.

**Validation.** Deterministic fake-transport coverage lives in the existing Rust unit tests (no GPU/model required):

```bash
cargo test -p sglang-server --lib server_info_instance_id
cargo test -p sglang-api-types get_server_info_instance_id_is_wire_compatible
cargo test -p sglang-api-types --test json_parity
```

These tests are written but have not been executed. Only code generation and
static checks have run; compilation, CPU execution, live engine restart and GPU
validation remain pending. Tracking: https://github.com/sgl-project/sglang/issues/38075.

## api.v1 Decode stream resume

Set `SGLANG_GRPC_DECODE_RESUME=1` on the native Decode listener. Check that
`GetServerInfo.decode_resume` is true before using `Generate.enable_resume`.
The opt-in accepts one streaming text sequence and sends incremental output.
Apply the same P/D bootstrap and rank selection as for ordinary `Generate`.
The verification client accepts the deferred-placement wire contract from
[#58704](https://github.com/sgl-project/sglang/pull/58704). When Prefill
advertises `prefill_start`, it waits for the first `PrefillStarted` before
contacting Decode. That event carries no replay cursor. Older listeners use
early placement. The runtime change to emit this signal is tracked separately.

1. Read `Attached` and retain its opaque handle, fence, and confirmed cursor.
   If the connection drops before this message, the outcome is unknown. Avoid
   retrying `Generate` automatically.
2. Commit each frame, including its terminal, before ACKing the highest
   consecutive `sequence`. Deduplicate by `(handle, sequence)`. ACKs are
   idempotent, including after the terminal was acknowledged.
3. After a disconnect, call `ResumeGenerate` with the last confirmed cursor on
   the same Decode instance and rank. Use the fence from the new `Attached`.
   It invalidates the previous subscription, including its ACKs and aborts.
   A cursor mismatch returns `FAILED_PRECONDITION` with the confirmed cursor
   in `sglang-acknowledged-through` metadata. If that cursor is within the
   client's committed range, retry resume there and deduplicate any replay.
4. To cancel, pass the current lease to `Abort`. Ordinary RID and `abort_all`
   selectors apply only to ordinary executions. The ACK and cancel requests
   are scoped by the API bearer key when configured. Treat the handle as a
   capability. Resume state ends when its listener exits.

The limits below are per listener unless specified. Byte limits count the
encoded frames, including space reserved for a terminal failure. At the
execution limit, a new opt-in gets `RESOURCE_EXHAUSTED` before admission.
Exhausting a live execution's replay budget retains a `REPLAY_LIMIT` terminal
and cancels the original call. A terminal ACK releases the slot and payload
while leaving a bounded record for retrying the ACK.

| Environment variable | Default |
| --- | --- |
| `SGLANG_GRPC_RESUME_MAX_EXECUTIONS` | 32 |
| `SGLANG_GRPC_RESUME_MAX_FRAMES` | 4,096 per execution |
| `SGLANG_GRPC_RESUME_MAX_BYTES` | 4 MiB per execution |
| `SGLANG_GRPC_RESUME_TOTAL_BYTES` | 64 MiB |
| `SGLANG_GRPC_RESUME_LEASE_SECS` | 30 seconds detached |
| `SGLANG_GRPC_RESUME_TERMINAL_SECS` | 30 seconds for terminal replay and ACK retries |
| `SGLANG_GRPC_RESUME_EXECUTION_SECS` | 600 seconds of execution |

Run the loopback Tonic tests with `cargo test --locked -p sglang-server --lib
grpc_resume_`. `cargo run --locked -p sglang-server --example
verify_decode_resume` prints the arguments for testing a native P/D pair.

## api.v1 per-rank load

`GetLoad` reads the scheduler snapshot used by the Rust `/v1/loads` endpoint.
It reports the listener's actual DP rank, the same owning-runtime identity as
`GetServerInfo`, and the scheduler's original sample time in UTC Unix seconds.
Clients discover other listeners with `GetServerInfo` and may send the expected
DP rank as an assertion. A rank mismatch returns `INVALID_ARGUMENT`.

The RPC does not enqueue scheduler work. It returns `UNAVAILABLE` until a
snapshot is usable, including when shared-memory publication is disabled or a
publisher holds the snapshot lock. Clients can use the sample time to reject
stale load data according to their own routing policy.

For a new resumable Decode request, set `include_decode_replay_capacity` on
`GetLoad`. A caller can skip a listener reporting zero `available_slots` and try
another. An omitted `decode_replay_capacity` means the budget is unknown.
Reports with the same `pool_id` draw on the same slots and should be counted
once. The listener samples its pool during the RPC. Another caller can claim
the last slot before `Generate`, which then returns `RESOURCE_EXHAUSTED`.
Send `ResumeGenerate` and ACKs to the original owner even when its pool is
full. With `--require-replay-slot`, `verify_decode_resume` checks candidate
`--decode-endpoint` values in order at placement time (before Prefill for early
placement, after `PrefillStarted` for deferred placement). It skips unknown or
full pools, rejects instance/rank changes, and never switches endpoints after
issuing Decode `Generate`, even if admission fails.
