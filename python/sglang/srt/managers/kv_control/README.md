# Engine KV cache control

Standalone KV control is disabled by default. With
`--kv-control-config '{"namespace":"model-weights-v1","max_pinned_gpu_ratio":0.25}'`,
an Engine using the built-in unified radix cache can protect resident GPU KV.
The namespace identifies the model and weights used to produce the KV. Each
worker can use one tensor parallel group on one node.

| Action | Availability and effect |
| --- | --- |
| `sglang.pin` | Holds an existing GPU prefix out of eviction for a TTL. The cap defaults to 25% of the GPU token pool and counts overlapping claims once. Session close does not release control claims. |
| `sglang.prefetch` | Asks a compatible linker to promote SSD objects to its DRAM on a best-effort basis. `hinted_scope` reports the suffix covered by the hint. |

Enable the external linker with `--enable-unified-cache-external-linker` for
PREFETCH. The Mooncake linker advertises this action when its SDK exposes
`ExistOptions` and its configuration enables `enable_ssd_prefetch`. Set the
option in `--unified-cache-external-linker-config` or use
`MOONCAKE_ENABLE_SSD_PREFETCH=1`. A hint allocates no GPU slots and returns
before Mooncake confirms DRAM residency.

Use `GET /v1/kv/capabilities` to discover action paths, PIN protections, and
the prefix layout. Send commands to `POST /v1/kv/control`, or call
`Engine.kv_control(command)` or `async_kv_control(command)`. Include the
discovered Engine ID, epoch, namespace, and your caller ID in the command
context. Use the admin bearer token when the server configures one.

Submit an envelope with `kind: "submit"`. Each action supplies a complete
prefix, either as a `tokens` target with the namespace and token IDs or a
`prefix` target with compatibility metadata from discovery. For example, a
PIN action payload is:

```json
{
  "target": {"kind": "tokens", "namespace": "model-weights-v1", "token_ids": [1, 2, 3, 4]},
  "location": {"tier": "gpu"},
  "mode": "acquire",
  "claim_id": "prefix-1",
  "revision": 1,
  "ttl_seconds": 30,
  "required_protection": "eviction_exclusion"
}
```

Use a higher revision to renew or release a claim. Renew starts a fresh TTL;
release omits it. Both may omit the target. The Engine retains retired claim
revisions for the message replay window and reserves a record per live claim
so releases cannot exhaust the lease table. The Engine rejects `priority` and
`required_protection: "eviction_priority"`.

Use `query` to inspect a submitted message and `include_claim_id` to include
a current claim view. Replaying an identical message returns its recorded
result. Reusing the same message ID with a changed payload returns a
conflict. Cache flushes and weight-version changes rotate the Engine epoch,
so callers must rediscover it before submitting new work.

When the worker advertises `hash_only_execution`, a `prefix` can use
`page_hashes` with the advertised `page_hash_scheme` instead of `token_ids`.
Use the complete lowercase SHA-256 storage digests for the discovered worker
namespace, layout and salt. PIN takes the last page digest. PREFETCH takes
one per page, in order from zero. A truncated KV event ID is insufficient.
After epoch changes, rediscover the owner before reusing any digest.

Set `cache_limits.pin_handoff_timeout_s` to a positive number of seconds
(up to 300, disabled by default) to let a matching queued request retain
the protected prefix at lease expiry. The original claim expires on time.
The scheduler releases its reference when the request leaves the queue
or the handoff timeout elapses. Explicit release never initiates a handoff.
