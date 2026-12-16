# Session KV cache orchestration

The optional Router orchestrator lets an application prepare KV for a later
request in the same task or branch. The Router uses the requested worker when
provided. Otherwise it prefers the task's last routed worker and checks
available workers for prefix compatibility and support for the action. The
Engine executes supported actions through its radix cache and external linker.

Enable Engine KV control with `--kv-control-config`. Enable the external linker for storage hints.
Use a shared Mooncake namespace for storage transfers. Configure the Router
with `--kv-orchestration-config <FILE>` pointing to a protected JSON file such
as:

```json
{
  "caller_id": "router-kv-orchestrator",
  "control_bearer": "replace-with-control-token",
  "queue_capacity": 64,
  "max_operations": 128,
  "max_workers": 8,
  "max_engine_bytes": 8388608,
  "rpc_timeout_ms": 5000,
  "poll_ms": 100,
  "operation_ttl_ms": 60000,
  "limits": {
    "max_sessions": 128,
    "max_branches": 512,
    "max_requests": 2048,
    "max_token_material_bytes": 67108864,
    "max_claims": 512,
    "max_intents": 256,
    "max_identifier_bytes": 128,
    "max_components": 64
  }
}
```

Send its `control_bearer` as an `Authorization: Bearer <control_bearer>` header
on Router KV control and lifecycle requests.

| Action | Use |
| --- | --- |
| `sglang.pin` | Acquire, renew, or release eviction protection for a resident GPU prefix. |
| `sglang.prefetch` | Hint SSD-to-DRAM promotion through Mooncake. |

Send lifecycle events to `POST /v1/kv/session/events`. Each event carries a
`task` with `session_id` and `incarnation`, an `event_id`, and a monotonic
`revision`.

1. Send `task_started`. A child task can name its active `parent` using that
   parent's task identity.
2. Record the rendered input with `request_observed` or by supplying
   `kv_context` on inference, including `/v1/responses`. The metadata carries
   `session_id`, `incarnation`, `branch_id`, `revision`, `branch_revision`,
   `request_id`, and `request_incarnation`. The Router strips it before
   forwarding inference. Association records a logical prefix.
3. Send `prepare` or `resume` to prefetch the prefix along a path the worker advertises.
4. Send `request_finished` with its request ID and incarnation to unbind the
   request and retain the latest branch prefix.
5. Send `task_finished` or `task_cancelled` to remove the active task and start
   cleanup. Set `cascade: true` to include active descendants. Later commands
   that require the task return `task_started required`. Use a fresh
   incarnation for a new task.

Submit an action directly to `POST /v1/kv/control` using a task identity and
`message_id`. The target freezes at admission. A `session` selector (the
default) takes all latest branch prefixes. A `branch` selector uses
`branch_id` and selects the latest prefix only. A `request` selector uses
`request_id` and `request_incarnation`. A `prefix` selector supplies the
concrete Engine prefix and compatibility. For an explicit page digest, supply
the matching `worker_url`. Receipts report both the original
input length and the controlled page-aligned length, up to 65,536 tokens.

```json
{
  "kind": "submit",
  "task": {"session_id": "session-1", "incarnation": "task-1"},
  "message_id": "keep-branch",
  "action": "sglang.pin",
  "target": {"kind": "branch", "branch_id": "main"},
  "worker_url": "http://worker-a:30000",
  "location": {"tier": "gpu"},
  "mode": "acquire",
  "claim_id": "keep",
  "revision": 1,
  "ttl_seconds": 3
}
```

Use `query` and `cancel` with the original task and message ID. For work
created by a lifecycle event, use the event ID as the message ID. A repeated
submit or event with the same ID and payload returns its retained receipt.
A different payload with that ID reports a conflict.

Query exposes each child's Engine receipt and any PIN claim returned by the
Engine. Cancellation asks the Engine to stop in-flight transfers. Routing to a
different worker cancels obsolete PREFETCH on the previous worker. PIN claims
can be renewed or explicitly released using the same task, claim ID, prefix,
and a newer PIN revision. Cancel and task cleanup also release PINs. A
confirmed Engine epoch change marks jobs from the previous epoch as
`owner_lost` and quiescent while retaining their last receipt.

Terminal transfer receipts and settled cleanup receipts expire automatically
after `operation_ttl_ms`. Completed request-triggered PREFETCH can be removed
earlier under admission pressure. Active PIN intents stay tracked until
release, cleanup, or owner loss. Router limits bound sessions, branch and request
bindings, token material, claims, and intents. A full budget returns a capacity
error.

To request PREFETCH on the inference worker, send `kv_context` with
`x-kv-control-authorization: Bearer <control_bearer>`. The Router consumes
this header locally. The same credential is required to receive
`x-sgl-worker-url` in an inference response. Inference can use a separate
`Authorization` credential. The Router queues preparation for the reusable
page-aligned prefix and forwards the full inference input immediately.

The Router discovers the Engine protocol at `GET /v1/kv/capabilities` and
sends version `1.0` actions in a version `0.1` envelope to
`POST /v1/kv/control`. See the
[Engine control README](../../python/sglang/srt/managers/kv_control/README.md)
for Engine setup and command envelopes.

For workers advertising full storage page hashes, the Router keeps aligned
digests for pages of at least 16 tokens. It sends the final digest for PIN
and the page sequence for PREFETCH. Legacy workers retain token targets.
Routing converts the original salt using the discovered worker namespace.
Only the Engine applies this encoding to the forwarded inference request.
