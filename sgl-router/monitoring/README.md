<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
SPDX-License-Identifier: Apache-2.0
-->

# sgl-router monitoring

Grafana dashboard for sgl-router's Prometheus metrics, exposed
on `/metrics` (text/plain, version 0.0.4) on the router's serving port
(default `30000`).

## Files

- `grafana-dashboard.json` — importable Grafana dashboard, **SGLang Router**
  (uid `sgl-router-experimental`, kept so existing imports update in place).

## Metrics covered

Families the router emits. The dashboard graphs all of them except the
`sgl_router_kv_*` series, whose panels ship separately:

| Metric | Type | What it shows |
|---|---|---|
| `sgl_router_requests_total` | Counter | **Edge intake** — every request received at the router HTTP boundary, by `route`, `method`, counted before worker dispatch (true intake) |
| `sgl_router_responses_total` | Counter | **Edge responses** — every response returned, by `route`, `method`, `status_code` (incl. early-exit 400/413/503). `requests_total - responses_total` = received-but-not-answered |
| `sgl_router_worker_requests_total` | Counter | Per-worker **dispatches** by `worker_url`, `model_id`, `mode`, `outcome` (recorded after dispatch; blind to pre-dispatch drops). See [Dispatch outcomes](#dispatch-outcomes) |
| `sgl_router_request_duration_seconds` | Histogram | End-to-end request latency by `model_id` |
| `sgl_router_ttft_seconds` | Histogram | Time to first token (streaming) by `model_id` |
| `sgl_router_stream_outcome_total` | Counter | Streaming outcomes by `worker_url`, `model_id`, and `outcome` (`ok`, `stream_error_event`, `upstream_error`, `client_disconnect`, `expired`, or `aborted`). Counts committed 2xx streams only — non-2xx responses are counted by status in `responses_total` |
| `sgl_router_active_load` | Gauge | Per-worker prefill-token / decode-block load |
| `sgl_router_workers` | Gauge | Registered worker count by `mode` |
| `sgl_router_worker_health` | Gauge | Per-worker health (1=breaker admits, 0=open) |
| `sgl_router_worker_cb_state` | Gauge | Per-worker circuit breaker state (0=closed, 1=open, 2=half_open) |
| `sgl_router_worker_inflight_requests` | Gauge | In-flight requests per worker |
| `sgl_router_stale_requests_total` | Counter | Stale-request cancellations |
| `sgl_router_decode_affinity_total` | Counter | PD decode-affinity outcomes |
| `sgl_router_sticky_total` | Counter | Sticky-session selection outcomes |
| `sgl_router_kv_events_total` | Counter | KV-cache events the pump consumed, by `event` and storage `medium` |
| `sgl_router_kv_event_blocks_total` | Counter | Block hashes those events carried, by `event` and `medium` |
| `sgl_router_kv_tree_blocks` | Gauge | Blocks the tree attributes to a `worker_url` / `dp_rank`, by storage `tier` |
| `sgl_router_kv_block_size` | Gauge | Tokens per block hash, as established from the fleet (0 until a worker reports) |
| `sgl_router_kv_event_batches_lost_total` | Counter | KV-event batches dropped in transit, from gaps in each publisher's sequence |
| `sgl_router_kv_event_replays_total` | Counter | Sequence gaps sent to the engine's replay socket, by `outcome` (`repaired`, `incomplete`, `failed`) |
| `sgl_router_cache_pending_prefix_hits_total` | Counter | Prefix lookups where a prompt routed within `--cache-pending-prefix-ttl-ms` matched deeper than any confirmed prefix |
| `sgl_router_cache_pending_prefix_followed_total` | Counter | Requests routed to a worker because of its pending stake |
| `sgl_router_cache_pending_prefix_capped_total` | Counter | Prefix lookups that `--cache-pending-prefix-max-followers` left without a pending candidate |
| `sgl_router_kv_tree_accounting_errors_total` | Counter | Occupancy-bookkeeping contradictions, by `reason`. Always 0 on a correct tree |
| `sgl_router_kv_tree_maintained` | Gauge | 1 when this router maintains its own KV tree, 0 under an external Indexer |
| `sgl_router_kv_bootstrap_peers` | Gauge | Ready sibling router replicas peer bootstrap could pull a tree snapshot from. Emitted only with `--kv-peer-selector` |
| `sgl_router_kv_bootstrap_peers_synced` | Gauge | 1 once peer discovery has reported at least once; a 0 that never becomes 1 means the peer watch is not delivering (check EndpointSlice RBAC). Emitted only with `--kv-peer-selector` |
| `sgl_router_kv_tree_nodes` | Gauge | Nodes in this replica's cache-aware tree. 0 after bootstrap settles means the replica is routing cache-blind. Emitted only with `--kv-peer-selector` |
| `sgl_router_kv_bootstrap_settled` | Gauge | 1 once initial peer bootstrap settled (every rank terminal, or the `--kv-bootstrap-timeout-ms` deadline). Settling says nothing about success — join with `sgl_router_kv_peer_snapshot_total` |
| `sgl_router_kv_bootstrap_seed_failed` | Gauge | 1 when the last sweep over a non-empty candidate set timed out: siblings were there and their tree could not be pulled. Emitted whether or not `--kv-bootstrap-seed-required` gates on it |
| `sgl_router_kv_bootstrap_state` | Gauge | Per-rank bootstrap state by `worker_url` / `dp_rank`: 0 pending (events held back, heading for overflow), 1 recovered, 2 failed (routing on live deltas alone) |
| `sgl_router_kv_peer_snapshot_total` | Counter | Peer snapshot fetches by `outcome` (`accepted` / `unreachable` / `cold_peer` / `rejected`). A fleet pinned at `unreachable` with warm siblings means the per-fetch bound is too small for the body |
| `sgl_router_kv_bootstrap_rank_total` | Counter | Final per-rank bootstrap verdicts by `outcome` (`warm`, `warm_unwitnessed`, `from_origin`, `gap`, `uncovered`, `abandoned`, `overflow`, `publisher_reset`, `tree_rejected`); one count per rank per incarnation |
| `sgl_router_kv_bootstrap_sweep_total` | Counter | Peer sweeps by `result` (`found` / `no_peers` / `fleet_cold` / `timed_out` / `ranks_resolved`) — what separates a healthy early settle on a cold fleet from burning the whole deadline |

The legacy `sgl_router_overlap_blocks` metric was removed with the
`cache_aware_zmq` policy and has no direct replacement. Remove queries, alerts,
and dashboard panels that depend on this metric before upgrading.

The `sgl_router_workers` / `sgl_router_worker_*` gauges are sampled from the
live worker registry on every scrape, so a removed worker stops emitting
series immediately rather than leaving a stale value. The `sgl_router_kv_*`
series are pulled from the KV-event index the same way.

`sgl_router_kv_tree_blocks * sgl_router_kv_block_size` for one worker and
tier, divided by that pod's own occupancy of the tier (device:
`sglang_kv_used_tokens + sglang_kv_evictable_tokens`; host:
`sglang_hicache_host_used_tokens`; `tp_rank="0"`), is the tree's coverage of
that tier. Scope both sides to the same deployment before dividing — block
size and fleet membership both vary between them, and an unscoped ratio
divides one fleet's tree by another's occupancy.

Read it as: about 1, the tree mirrors the engine; about 0, the engine holds a
tier routing cannot see; **above 1, the tree holds tiers a worker has already
released** — check `sgl_router_kv_event_batches_lost_total`, because a tagged
removal clears only its own tier and a lost batch strands the rest.

`sgl_router_kv_events_total` renders every `(event, medium)` cell including
zeros, so a `CPU_PINNED` row pinned at 0 on a hierarchical-cache fleet is
visible rather than absent. A nonzero `block_stored/unknown` row is the
upgrade signal: the engine is publishing a storage tier this build cannot
rank, so the tree drops those stores rather than filing them under a guess. Comparing `sgl_router_kv_event_blocks_total` for
`block_stored/CPU_PINNED` against the engine's `sglang_hicache_backup_tokens_total`
needs `sum without(pool)` on the engine side, and the two are not equal
anyway: the engine also evicts device blocks it never backed up.

## Prometheus scrape config

Point Prometheus at the router's `/metrics` endpoint:

```yaml
scrape_configs:
  - job_name: sgl-router
    metrics_path: /metrics
    static_configs:
      - targets:
          - '127.0.0.1:30000'   # router host:port
```

## Import into Grafana

1. **Dashboards → New → Import**.
2. Upload `grafana-dashboard.json` (or paste its contents).
3. When prompted, select your Prometheus data source for the `Datasource`
   variable. The dashboard uses a templated data source, so it imports into
   any Grafana without editing the JSON.

The top bar exposes `model_id` and `worker_url` template variables (both
default to *All*) to scope the panels.

## Regenerating

The JSON is generated programmatically to keep the ~20 panels consistent. If
the metric surface changes, update the generator and overwrite the JSON
rather than hand-editing — hand-edits drift from the panel conventions.

## Dispatch outcomes

`sgl_router_worker_requests_total{outcome}` is derived from the status the
client saw, not from whether the router's internal dispatch returned `Ok` — a
worker error the router forwards is a successful *proxy* operation and a failed
*request*.

| `outcome` | Source | Counts as a worker fault? |
|---|---|---|
| `success` | 2xx | no |
| `client_error` | 4xx except 429 | no — the caller sent something invalid |
| `backpressure` | 429, 503 | no — responsive but at capacity |
| `error` | 5xx except 503, plus transport failures, timeouts and incomplete bodies | **yes** |
| `cancelled` | the router's own stale-request deadline, or a PD decode dispatch dropped because prefill failed first | no |

`error` is the only bucket that means *this worker failed*, which is why the
Error-ratio panel uses it alone. The split matters during an incident: a
saturated fleet answering with its own queue-full 503s registers as
`backpressure`, and the circuit breaker likewise declines to open on those
statuses — so the two agree, and the error ratio keeps pointing at genuine
faults instead of pegging at 100% exactly when it is being read.

A hung worker surfaces as `error` (the router's upstream timeout), *not* as
`cancelled`. Two things produce `cancelled`: the stale-request deadline, which
`sgl_router_stale_requests_total{outcome="expired"}` counts the same events of,
and a PD decode worker whose dispatch was dropped because prefill failed first —
the client's status is then prefill's, booked against the prefill worker, so
decode's abandoned dispatch is counted here rather than disappearing.

## Access log

The router emits one `http_request` event per request from a single middleware,
so requests that never reach a handler (a body-limit 413, an unrouted 404, a
panic-500) are logged too. Fields: `pod_id`, `request_id`, `method`, `path`,
`status`, `outcome`, `worker`, `model`, `stream`, `latency_ms`.

`worker` and `model` are empty when the request was rejected before dispatch or
hit a route that does not dispatch — that is normal, not a gap. Successful infra
polls (`/healthz` and `/readyz`, their aliases `/health`, `/liveness`, and
`/readiness`, `/health_generate`, and `/metrics`) log at DEBUG so they do not
bury real traffic; a *failing* probe keeps the INFO line. For a stream the line
is written when the response head is ready, so `status=200` there does not mean
the stream finished — `sgl_router_stream_outcome_total` carries that.

## Distributed tracing

The router exports OpenTelemetry spans to a collector over OTLP gRPC. Export is
off by default; nothing is created, sent or logged until it is enabled.

```bash
./target/release/sgl-router \
  --model-id qwen3 \
  --worker-urls http://worker-0:30000 \
  --enable-trace \
  --otlp-traces-endpoint http://otel-collector:4317
```

| Flag | Meaning |
|---|---|
| `--enable-trace` | Export spans. |
| `--otlp-traces-endpoint` | OTLP gRPC endpoint (an `http://` URL; TLS is not supported). Unset, the exporter reads `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, then `OTEL_EXPORTER_OTLP_ENDPOINT`, then defaults to `http://localhost:4317`. |
| `--trace-sampler-ratio` | Fraction of requests whose spans are exported, `0.0` to `1.0`. A request that arrives with a sampled `traceparent` is always exported. Unset, the sampler comes from `OTEL_TRACES_SAMPLER` and `OTEL_TRACES_SAMPLER_ARG`. |

`OTEL_SERVICE_NAME` names the service (default `sgl-router`) and
`OTEL_RESOURCE_ATTRIBUTES` adds resource attributes.

### Context propagation

The router reads the W3C `traceparent` and `tracestate` request headers, so a
request traced by the caller continues that trace. Every request the router
sends to a worker carries a `traceparent` for the span it was sent under,
and a `tracestate` when that span has one, replacing the caller's headers, so
spans exported by the worker join the router's trace.

### Spans

| Span | Covers |
|---|---|
| `router.http` | One HTTP exchange, from the request until the response body has ended. |
| `router.grpc` | One served `SglangService.Generate` call. |
| `router.dispatch` | One attempt to send a request to a worker, up to its response. |
| `router.prefill` | The prefill leg of a PD request. |

A request that is retried has one `router.dispatch` span per attempt. The
prefill span and the span of the worker that answers are both children of
`router.dispatch`.

Attributes on `router.http` and `router.grpc` follow OpenTelemetry semantic
conventions (`http.request.method`, `url.path`, `http.route`,
`http.response.status_code`; `rpc.system`, `rpc.service`, `rpc.method`,
`rpc.grpc.status_code`, the gRPC status code). `router.dispatch` carries `gen_ai.request.model`,
`sgl_router.worker.url` and, in PD mode, `sgl_router.prefill.worker.url`.
A response with HTTP status 5xx, or a gRPC status other than `OK`, marks the
span as an error.

Successful requests to `/healthz`, `/readyz` and their aliases, `/metrics` and
`/health_generate` are not traced, because they are polled continuously.

The access log and the gRPC request log carry `trace_id` and `span_id` fields.
They are `-` when the request has no trace context, which includes every
request while export is off.
