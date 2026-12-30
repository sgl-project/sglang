# Session KV cache orchestration

The optional Router orchestrator lets an application prepare KV for a later
request in the same task or branch. The Router uses the requested worker when
provided. Otherwise it prefers the task's last routed worker and checks
available workers for prefix compatibility and support for the action. The
Router uses the existing worker registry and inference policy. The direct
linker connects to the Router's ZMQ ROUTER socket as a DEALER. If a separate
Store receiver registers for the same pool, tenant, namespace and layout,
the Router prefers it for the actions it supports. Each hint goes to one
receiver. Inference never waits for a receipt.

## Configuration

Pass a protected file to `--kv-orchestration-config`. Keep the endpoint on a
trusted network. HMAC authenticates the messages but does not encrypt them.
Use one Router per storage domain for overlapping TTL claims.

```json
{
  "caller_id": "router-kv-orchestrator",
  "control_bearer": "replace-with-control-token",
  "hint_endpoint": "tcp://127.0.0.1:28899",
  "hint_secret": "replace-with-random-key",
  "session_idle_ms": 1800000,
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

Enable the Mooncake direct linker and native session radix cache. Set
`session_hints` in the external linker configuration to a protected JSON file
path. Each worker uses its own URL. The receiver derives the layout from the
physical writers. CP and DCP sharding are unsupported in this adapter.

```json
{
  "endpoint": "tcp://127.0.0.1:28899",
  "secret": "replace-with-random-key",
  "workers": ["http://worker-a:30000"],
  "pool": "shared-master",
  "namespace": "model-and-revision"
}
```

The linker advertises only actions supported by its client. Mooncake's
`ExistOptions.prefetch_to_memory` enables exact SSD prefetch. Session membership,
PIN, unpin and close require the client and Master RPCs from
[Mooncake #4519](https://github.com/kvcache-ai/Mooncake/pull/4519). Whole-session
prefetch requires both APIs. Check `GET /v1/kv/capabilities` before submitting.

Registrations carry a backend name, a role (`linker` by default or `store`),
`workers`, `domain`, `actions` and optional `tiers` with `source`, `destination`,
`location` and `protection`. Explicit constraints must match the selected receiver.
Store-only delivery requires an external receiver. Omit `session_hints` on
the linker and set `enable_ssd_prefetch: true` on each SSD holder. Enable
`session_membership` when the session RPCs are available.

## API

Send the Router's `control_bearer` as an `Authorization: Bearer <control_bearer>` header
on Router KV control and lifecycle requests.

| Action | Use |
| --- | --- |
| `sglang.pin` | Protect a stored session, or manage an exact TTL claim on a receiver advertising `pin`. |
| `sglang.prefetch` | Prepare an exact prefix or a stored session using an advertised transfer path. |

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
  "message_id": "prepare-branch",
  "action": "sglang.prefetch",
  "target": {"kind": "branch", "branch_id": "main"},
  "worker_url": "http://worker-a:30000",
  "source": {"tier": "storage_ssd"},
  "destination": {"tier": "storage_dram"}
}
```

Use `query` and `cancel` with the original task and message ID. For work
created by a lifecycle event, use the event ID as the message ID. A repeated
submit or event with the same ID and payload returns its retained receipt.
A different payload with that ID reports a conflict.

A request containing only `session_id` and `action: "prefetch"` addresses the
entire stored session. A full task can opt in with `target: {"kind":"stored_session"}`.
This can include older branches. Use unique session IDs within a tenant.
For coarse control, send `tool_wait`, `prepare` or `resume`, `request_started`
and `session_finished` to the event endpoint with that session ID. Session
protection lasts until explicit unpin or close. The Router initiates cleanup
on idle expiry. After a Router crash, the application must arrange cleanup
of any remaining session protection. Master restart loses session membership.

The Mooncake linker does not advertise object-level TTL PIN. A receiver
supporting `pin` can acquire, renew and release a claim using the same task,
claim ID and frozen prefix with increasing revisions. The Router sends the
latest deadline for each overlapping object. A cancelled read may already
have reached storage. Mooncake's `submitted` count reports matching objects
on a prefetch probe. Verify residency separately. An unknown delivery outcome
does not trigger a blind resend. Settled receipts expire after `operation_ttl_ms`.
A full admission budget returns HTTP 429.

To request PREFETCH on the inference worker, send `kv_context` with
`x-kv-control-authorization: Bearer <control_bearer>`. The Router consumes
this header locally. The same credential is required to receive
`x-sgl-worker-url` in an inference response. Inference can use a separate
`Authorization` credential. The Router queues preparation for the reusable
page-aligned prefix and forwards the full inference input immediately.

The control path uses full chained storage SHA-256 digests, including the
native cache salt namespace. KV events continue to use their routing IDs.
Unsupported or ambiguous targets appear as admission gaps. An exact request
never expands to an entire stored session.
