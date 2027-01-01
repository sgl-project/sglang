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
| `sgl_router_cache_aware_decisions_total` | Counter | Final Cache-Aware routing decisions by `model_id` and `decision` (`cache_hit`, `cache_miss`, `affinity_load`, `cache_worker_queued`, `all_queued`, `idle_spill`) |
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

The router exports OpenTelemetry spans to a collector over OTLP gRPC or OTLP
HTTP. Export is off by default; no span is created or sent until it is
enabled. The access log always carries `trace_id` and `span_id` fields, which
are `-` while tracing is off.

```bash
sgl-router \
  --model-id qwen3 \
  --worker-urls http://worker-0:30000 \
  --enable-trace \
  --otlp-traces-endpoint http://otel-collector:4317
```

Over OTLP HTTP, with fewer spans per request:

```bash
sgl-router \
  --model-id qwen3 \
  --worker-urls http://worker-0:30000 \
  --enable-trace \
  --otlp-traces-protocol http/protobuf \
  --otlp-traces-endpoint https://otel-collector:4318/v1/traces \
  --trace-level 2
```

### Configuration

| Flag | Meaning |
|---|---|
| `--enable-trace` | Export spans. |
| `--otlp-traces-endpoint` | Collector endpoint. An `http://` URL sends the spans in clear text; an `https://` URL over TLS (see [Limits](#limits)). The endpoint is used as it is, so over `http/protobuf` pass the full path, such as `http://otel-collector:4318/v1/traces`. Unset, the exporter reads `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, then `OTEL_EXPORTER_OTLP_ENDPOINT`, then `http://localhost:4317` over gRPC and `http://localhost:4318/v1/traces` over HTTP. |
| `--otlp-traces-protocol` | Transport: `grpc` (default) or `http/protobuf`. Unset, it comes from `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL`, then `OTEL_EXPORTER_OTLP_PROTOCOL`. |
| `--trace-sampler-ratio` | Fraction of requests whose spans are exported, `0.0` to `1.0`. A request that arrives with a sampled `traceparent` is always exported. Unset, the sampler comes from `OTEL_TRACES_SAMPLER` and `OTEL_TRACES_SAMPLER_ARG`. |
| `--trace-level` | How much of a request's handling is traced, `0` to `3`; see [Trace level](#trace-level). Unset, it comes from `SGLANG_TRACE_LEVEL` and defaults to `3`; a blank or invalid value there is taken as unset, as the engine takes it, so a shared environment never stops the router. |

`OTEL_SERVICE_NAME` names the service (default `sgl-router`) and
`OTEL_RESOURCE_ATTRIBUTES` adds resource attributes.

The sampling ratio and the trace level answer two different questions.
`--trace-sampler-ratio` decides how many requests are traced;
`--trace-level` decides how much of a traced request's handling is traced.

The path of the endpoint depends on the transport and on where the
endpoint comes from:

| Where the endpoint comes from | `grpc` | `http/protobuf` |
|---|---|---|
| `--otlp-traces-endpoint` | Used as it is. | Used as it is. Pass the full path, such as `http://otel-collector:4318/v1/traces`. |
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | Used as it is. | Used as it is. Pass the full path, such as `http://otel-collector:4318/v1/traces`. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Used as it is. | The exporter adds `/v1/traces`. |

These environment variables are read when `--enable-trace` is passed:

| Variable | Effect |
|---|---|
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, `OTEL_EXPORTER_OTLP_ENDPOINT` | Collector endpoint, unless `--otlp-traces-endpoint` is passed. |
| `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL`, `OTEL_EXPORTER_OTLP_PROTOCOL` | Transport, unless `--otlp-traces-protocol` is passed: `grpc` or `http/protobuf`. |
| `SGLANG_TRACE_LEVEL` | Trace level, unless `--trace-level` is passed. A blank or invalid value is taken as unset. |
| `OTEL_EXPORTER_OTLP_TRACES_HEADERS`, `OTEL_EXPORTER_OTLP_HEADERS` | Headers sent with every export, for collector authentication. |
| `OTEL_EXPORTER_OTLP_TRACES_TIMEOUT`, `OTEL_EXPORTER_OTLP_TIMEOUT` | Deadline of one export, in milliseconds; ten seconds by default. |
| `OTEL_BSP_MAX_QUEUE_SIZE`, `OTEL_BSP_SCHEDULE_DELAY`, `OTEL_BSP_MAX_EXPORT_BATCH_SIZE`, `OTEL_BSP_EXPORT_TIMEOUT`, `OTEL_BSP_MAX_CONCURRENT_EXPORTS` | Batching: how many spans wait in memory, how often they are sent, and how long one export may take. |
| `OTEL_TRACES_SAMPLER`, `OTEL_TRACES_SAMPLER_ARG` | Sampler, unless `--trace-sampler-ratio` is passed. |
| `OTEL_SERVICE_NAME` | Service name of the exported resource (default `sgl-router`). |
| `OTEL_RESOURCE_ATTRIBUTES` | Further resource attributes. |

Spans are buffered and exported in batches off the request path. When the
queue is full, new spans are dropped and requests are not delayed.

### Trace level

The trace level decides how much of a request's handling is traced. Each
stage of the handling has a level and is traced when the configured level is
at least its own, so a higher level traces more of the handling. The numbers
mean what they mean for the engine's `SGLANG_TRACE_LEVEL`.

| Level | Handling that is traced |
|---|---|
| `0` | Nothing. |
| `1` | The request and the calls that reach a worker: `router.http` or `router.grpc`, `router.dispatch`, `router.prefill`, `router.decode_admit`. |
| `2` | Level 1, plus the routing stages: `router.prepare`, `router.select`, `router.prefix_lookup`, `router.abort`. |
| `3` | Level 2, plus the router's conversions between API formats: `router.convert`. |

A span whose level is above the configured one is not created, and the spans
inside it attach to the nearest exported span above it.

### Limits

- Spans are sent uncompressed. `OTEL_EXPORTER_OTLP_COMPRESSION` and
  `OTEL_EXPORTER_OTLP_TRACES_COMPRESSION` have no effect.
- A collector behind TLS is supported only when its certificate chains to a
  root of the Mozilla root store, which is compiled into the router. A
  certificate issued by a private CA is not supported: it is not accepted, and
  no flag or environment variable adds a CA to the trust store.

### Context propagation

The router reads the W3C `traceparent` and `tracestate` request headers, so a
request traced by the caller continues that trace. Every request the router
sends to a worker carries a `traceparent` for the span it was sent under,
and a `tracestate` when that span has one, replacing the caller's headers, so
spans exported by the worker join the router's trace. The caller's `baggage`
header is forwarded with them.

### Spans

| Span | Kind | Level | Covers |
|---|---|---|---|
| `router.http` | server | 1 | One HTTP exchange, from the request until the response body has ended. |
| `router.grpc` | server | 1 | One served `SglangService.Generate` call. |
| `router.prepare` | internal | 2 | Parsing the request, rendering the chat template and tokenizing it. |
| `router.select` | internal | 2 | Choosing a worker: the prefix-cache lookup and the routing policy. |
| `router.prefix_lookup` | internal or client | 2 | Asking which workers hold a prefix of the prompt. `internal` for the router's own radix tree, `client` for a call to a remote KV indexer. Absent when neither is configured. |
| `router.dispatch` | client | 1 | One attempt to send a request to a worker, from the choice of the worker to its response. |
| `router.decode_admit` | internal | 1 | Waiting for a decode slot. PD mode only, when `--decode-dispatch-limit` is set and the router minted the engine request id itself, which it does not for a request that carries a caller-set `rid` or fans out. |
| `router.prefill` | client | 1 | The prefill leg of a PD request. |
| `router.abort` | client | 2 | The request that asks a worker to cancel an engine request the router has stopped waiting for: a stream the client disconnected, or a dispatch that failed. |
| `router.convert` | internal | 3 | One conversion of a request or a reply between two API formats: `/v1/responses` or `/v1/messages` to a chat completion, and back. A streamed reply is converted under one span for the whole stream. |

A request that is retried has one `router.select` and one `router.dispatch`
span per attempt; `sgl_router.select.attempt` counts the attempts from `0`.
`router.prepare`, `router.select` and `router.dispatch` are children of the
root span. `router.prefix_lookup` is a child of the `router.select` span it
was made for. `router.prefill` and `router.decode_admit` are children of the
`router.dispatch` span of their attempt, and `router.abort` is a child of the
span the cancelled request was sent under, which is usually a
`router.dispatch` span that has ended by then.

Requests to `/healthz`, `/readyz`, `/health`, `/liveness`, `/readiness`,
`/health_generate` and `/metrics` are not traced, because they are polled
continuously. Every other path has a `router.http` span, whatever its status.
The spans described below belong to the generation APIs only: `/generate`,
`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/classify`,
`/v1/rerank`, `/v1/responses` and `/v1/messages`. A request to any other
path, such as `/v1/models`, `/v1/tokenize` or `/flush_cache`, is exported as
a `router.http` span with no span under it.

### Attributes

Spans carry the OpenTelemetry semantic convention attributes of their kind and
the router's own, which are namespaced `sgl_router.`. The names are declared
once, in the `attr` module of `src/server/spans.rs`.

| Attribute | Span | Value |
|---|---|---|
| `http.request.method` | `router.http`, `router.dispatch`, `router.prefill`, `router.abort` | The method of the request on `router.http`; `POST` on a call to a worker. Absent on a call the router makes over gRPC. |
| `url.path` | `router.http` | The path of the request, without its query. |
| `url.query` | `router.http` | The query of the request; absent when it has none. |
| `url.scheme` | `router.http` | The scheme the request arrived with: the `proto` parameter of the first element of `Forwarded`, else `X-Forwarded-Proto`, else `http`. |
| `http.route` | `router.http` | The route the request matched, such as `/v1/chat/completions`. |
| `url.full` | `router.dispatch`, `router.prefill`, `router.abort` | The URL of the call to the worker, without the credentials a worker URL may hold. Absent on a call the router makes over gRPC. |
| `server.address`, `server.port` | `router.dispatch`, `router.prefill`, `router.abort`, `router.prefix_lookup` | The host and the port the call goes to. `server.port` is the port of the URL when it names one, and the port of the scheme on an HTTP call that leaves it out. A gRPC target that names no host, such as a `unix:` socket, is recorded in `server.address` as it is configured, with no port. `router.prefix_lookup` carries them only for a remote KV indexer. |
| `rpc.system.name` | `router.grpc`, and the calls the router makes over gRPC | `grpc`. |
| `rpc.method` | `router.grpc`, and the calls the router makes over gRPC | The fully qualified method: `sglang.api.v1.SglangService/Generate`, `sglang.api.v1.SglangService/Abort` or `kv_indexer.v1.KVIndexer/MatchExternalKvPrefix`. |
| `rpc.status_code` | `router.grpc`, and the calls the router makes over gRPC | The name of the gRPC status code the call ended with, such as `OK` or `UNAVAILABLE`. Absent when no RPC ended with a code: a call that failed before it was sent, a `router.abort` call that timed out, and a `router.prefix_lookup` whose client kept no code. |
| `error.type` | every span | The class of the error that ended the span; see [Errors](#errors). Absent when the span is not an error. |
| `sgl_router.time_to_first_token_ms` | `router.http`, `router.grpc` | Milliseconds from the request's arrival to the first chunk of a streaming response. Absent when the response is not streamed. |
| `sgl_router.stream.outcome` | `router.http`, `router.grpc` | How a streaming response ended: `ok`, `stream_error_event`, `upstream_error`, `client_disconnect`, `expired` or `aborted`. Any value other than `ok` marks the request span as an error. Absent when the response is not streamed. |
| `sgl_router.endpoint` | `router.prepare` | The path the request was sent to, such as `/v1/chat/completions`; `/sglang.api.v1.SglangService/Generate` for a gRPC request. |
| `sgl_router.request.input_tokens` | `router.prepare` | Number of tokens in the prompt. |
| `sgl_router.policy` | `router.select` | The `--policy` name, such as `cache_aware`. |
| `sgl_router.prefix.query_blocks` | `router.prefix_lookup` | Number of blocks the prompt was split into for the prefix lookup. |
| `sgl_router.prefix.matched_blocks` | `router.prefix_lookup` | Longest prefix any one worker holds, in blocks; absent when no worker holds any. |
| `sgl_router.worker.url` | `router.select`, `router.dispatch`, `router.decode_admit`, `router.prefill`, `router.abort` | URL of the worker. On `router.select` and `router.dispatch` it is the worker that answers the client: the decode worker in PD mode, otherwise the only worker. |
| `sgl_router.prefill.worker.url` | `router.select`, `router.dispatch` | URL of the prefill worker. PD mode only. |
| `gen_ai.request.model` | `router.dispatch` | The model name sent to the worker. |
| `http.response.status_code` | `router.http`, `router.prepare`, `router.select`, `router.dispatch`, `router.decode_admit`, `router.prefill` | The HTTP status of the answer, or of the error that ended the stage. On `router.http` it is the status the router answered its caller with. On a call to a worker (`router.dispatch`, `router.prefill`) it is the status the worker answered with, and it is absent when the worker answered none or when the call was made over gRPC. |
| `sgl_router.decode_admit.outcome` | `router.decode_admit` | `admitted`, `prefill_failed` (the wait was abandoned because prefill had failed) or `expired` (the request expired while waiting; the span then carries the status of the error and is marked as an error). |
| `sgl_router.pd.bootstrap_room` | `router.prefill` | The bootstrap room shared by the prefill and the decode request, as a decimal string. |
| `sgl_router.request.rid` | `router.abort` | The engine request id the router asks the worker to cancel. |
| `sgl_router.convert.from`, `sgl_router.convert.to` | `router.convert` | The API formats converted from and to: `chat.completions`, `openai.responses` or `anthropic.messages`. |

A `router.convert` span carries `http.response.status_code` only when the
conversion failed: the status of the error that ended it, or `502` when a
reply from the worker could not be converted.

A call to a worker over gRPC (`router.dispatch`, `router.prefill`,
`router.abort`) records no HTTP status: it records the gRPC status the call
ended with, when the call reached the engine and ended with one.

### Errors

A span that covers a failed operation is marked as an error and records
`error.type`, the class of the failure. The router leaves the description of
the status empty, because `error.type` and the status code already say what
went wrong. Only the router marks a span as an error: an event recorded inside
a span never changes the status of that span. A span carries the router's INFO
and WARN events. ERROR events are not exported; they stay in the router's
logs, where the access log line of the request carries its `trace_id` and
`span_id`. The detail of a failure, such as the chain of an internal error, a
malformed worker URL from discovery or a failed tokenize, is therefore read
from the logs rather than from the span.

| Span | Error | `error.type` |
|---|---|---|
| `router.http` | The router answered 5xx. A 4xx answer is not an error of the request. | The status code, as a string, such as `503`. |
| `router.http`, `router.grpc` | A streaming response ended with an outcome other than `ok`. | The outcome, such as `upstream_error`; the same value `sgl_router.stream.outcome` carries. |
| `router.grpc` | The router answered `UNKNOWN`, `DEADLINE_EXCEEDED`, `UNIMPLEMENTED`, `INTERNAL`, `UNAVAILABLE` or `DATA_LOSS`. The other codes are not errors of the request. | The name of the gRPC status code. |
| `router.prepare`, `router.select`, `router.decode_admit`, `router.convert` | The stage failed with a 5xx status. | The status code, as a string. |
| `router.dispatch`, `router.prefill` over HTTP | The worker answered 4xx or 5xx. | The status code, as a string. |
| `router.dispatch`, `router.prefill` over gRPC | The RPC ended with a code other than `OK`. | The name of the gRPC status code. |
| `router.dispatch`, `router.prefill` over gRPC | The RPC completed, and the engine reported an error in the item it answered with. | The status of the item, as a string; `rpc.status_code` stays `OK`. |
| `router.dispatch`, `router.prefill` | The call was sent and ended with no status code. | `no_response`. |
| `router.dispatch`, `router.prefill` | The router never sent the call the span covers: the worker's circuit breaker was open, the worker was misconfigured, or, on `router.dispatch`, the attempt failed before the transport. | `not_sent`. |
| `router.dispatch`, `router.prefill` over HTTP | The worker answered with a status below 400, then dropped the body before it completed; `http.response.status_code` is the status it answered with. | `upstream_body_incomplete`. |
| `router.dispatch`, `router.prefill` | A PD prefill leg failed with no status code that shows it, such as an error event in a 200 stream. | `prefill_failed`. |
| `router.abort` over HTTP | The request that cancels the engine request failed. | `engine_abort_failed`. |
| `router.abort` over gRPC | The RPC ended with a code other than `OK`, or timed out. | The name of the gRPC status code, or `engine_abort_timeout`. |
| `router.prefix_lookup` | The lookup in the remote KV indexer failed. | `kv_index_unreachable`, `kv_index_timeout`, `kv_index_overloaded`, `kv_index_query_too_large`, or the name of the gRPC status code the indexer rejected the query with. |

### Log fields

The access log and the gRPC request log carry `trace_id` and `span_id` fields.
They are `-` when the request has no trace context, which includes every
request while export is off. While export is on, log lines written inside a
span also show its `otel.kind` field.
