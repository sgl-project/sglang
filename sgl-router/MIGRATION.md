# Migrating from sgl-model-gateway to sgl-router

SGLang 1.0 replaces `sgl-model-gateway` with `sgl-router`. The old gateway ran
as the `sgl-model-gateway` binary or through the `sglang-router` Python package
(`smg launch`, `sglang-router launch`, or
`python -m sglang_router.launch_router`). If you used `smg server` or
`python -m sglang_router.launch_server`, start your engines separately. Drop
the `router-` prefix from the old gateway options before applying the mapping
to the standalone `sgl-router` command.

- [What changes](#what-changes)
- [Flag mapping](#flag-mapping)
- [PD disaggregation](#pd-disaggregation)
- [DP-aware routing](#dp-aware-routing)
- [Cache-aware routing](#cache-aware-routing)
- [Unsupported features](#unsupported-features)
- [Check the migration](#check-the-migration)

The examples migrate the gateway from SGLang
[v0.5.23](https://github.com/sgl-project/sglang/tree/v0.5.23/sgl-model-gateway)
to the router shipped in the [SGLang v1.0.0 images](https://github.com/sgl-project/sglang/releases/tag/v1.0.0).
The image and the standalone `sgl-router` 0.1.0 release (`pip install
sgl-router==0.1.0` or `lmsysorg/sgl-router:v0.1.0`) both report version
`0.1.0`. The defaults and API availability below refer to these two released
builds. Check `sgl-router --help` on the binary you deploy.

Later changes on `main` make `reorg` the default chat routing path, raise the
default to two dispatch attempts, and add runtime worker management and
`--decode-dp-rank-policy`. Use the [router reference](REFERENCE.md) from the
same checkout as your build.

| Behavior | SGLang v1.0.0 image | Standalone sgl-router 0.1.0 |
| --- | --- | --- |
| Gateway-only flags | Error names the replacement or says the flag is unsupported. | Generic `unexpected argument` error. |
| `--dp-rank-policy least_tokens` | Supported with worker load reports. | Use `least_in_flight` or `round_robin`. |

## What changes

- **One model per router.** `--model-id` is required. It is the `model` name
  clients send and must match the engines' served model name, which is their
  `--served-model-name`, or their `--model-path` when that flag is not set.
  Multi-model routing (`--enable-igw`) is gone: run one router per model.
- **Engines describe themselves.** The router reads each engine's `/server_info`
  and `/model_info` to learn its served model, PD role, prefill bootstrap port,
  DP size, and KV-event and load-report endpoints. `--pd-disaggregation`,
  `--prefill URL [PORT]` and `--decode URL` are replaced by one `--worker-urls`
  list. The engines' own flags still decide their roles; the router only reads
  them.
- **Two routing paths.** `--chat-routing legacy` (the default, with `--policy
  round_robin` by default) and `--chat-routing reorg` (`--policy power_of_two`
  by default) are two implementations inside `sgl-router`. Reorg accepts only
  `power_of_two`, `cache_aware`, and
  `session_aware`, and requires `--decode-policy power_of_two`. The router
  [architecture guide](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/ARCHITECTURE.md)
  describes reorg, and the examples below use it.
- **Different defaults.** The gateway listened on `0.0.0.0` by default and
  `sgl-router` on `127.0.0.1`. The gateway defaulted to `--policy cache_aware`, five
  attempts per request, a 1800 s request timeout, a 512 MiB request body cap, and
  Prometheus on port 29000. `sgl-router` defaults to `round_robin` (legacy) or
  `power_of_two` (reorg), one attempt (no retries), a 300 s request timeout, a
  32 MiB body cap, and `/metrics` on its main port. Metric names change from
  `smg_*` to `sgl_router_*`; see [monitoring/README.md](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/monitoring/README.md).
- **No client authentication or rate limiting in the router.** See
  [Authentication](#authentication).
- **No dynamic worker API.** Workers come only from `--worker-urls` or
  Kubernetes discovery.

## Flag mapping

These flags keep their name and meaning: `--port`, `--worker-urls`,
`--service-discovery`, `--service-discovery-namespace`, `--selector`,
`--prefill-selector`, `--decode-selector`, `--dp-aware`, `--tokenizer-path`,
`--log-level`,
`--retry-initial-backoff-ms`, `--disable-circuit-breaker`.

### Renamed or replaced

| sgl-model-gateway | sgl-router | Notes |
| --- | --- | --- |
| `--host` | `--host` | Default `0.0.0.0` in the gateway, `127.0.0.1` in `sgl-router`. Pass `--host 0.0.0.0` to accept connections from other hosts. |
| `--model-path PATH` | `--model-id NAME`, plus `--tokenizer-path PATH` if the tokenizer is not at `NAME` | `--tokenizer-path` defaults to `--model-id`. `--model-alias NAME` rewrites that client model name to `--model-id` on forwarded requests. |
| `--pd-disaggregation` | remove | The engine's `/server_info` determines its PD role. Kubernetes selectors supply the initial role when discovering EndpointSlices. |
| `--prefill URL [BOOTSTRAP_PORT]`, `--decode URL` | `--worker-urls URL...`, prefill and decode together | The bootstrap port comes from the prefill engine's `/server_info` (its `--disaggregation-bootstrap-port`, default 8998). |
| `--prefill-policy P` | `--policy P` | `--policy` applies to plain and prefill engines. |
| `--decode-policy P` | `--decode-policy power_of_two` | The only other value is `legacy_host_affinity`, legacy path only. `cache_aware` never selects decode engines. |
| `--decode-dispatch-limit N` | `--decode-dispatch-limit N` | Now per prefill DP rank instead of per prefill worker; see [PD disaggregation](#pd-disaggregation). |
| `--request-timeout-secs` | `--request-timeout-secs` | Default 1800 in the gateway, 300 in `sgl-router`. For streaming chat it bounds the time to the first token; see [retries](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/REFERENCE.md#retries). |
| `--retry-max-retries N` | `--retry-max-attempts N` | Both count the first attempt. Default 5 in the gateway, 1 in `sgl-router`. |
| `--disable-retries` | `--retry-max-attempts 1` | Already the default. |
| `--retry-max-backoff-ms` | `--retry-max-backoff-ms` | Default 30000 in the gateway, 2000 in `sgl-router`. |
| `--cb-failure-threshold N` | `--cb-threshold N` | Consecutive failures that open the breaker. Default 10 in the gateway, 3 in `sgl-router`. |
| `--cb-timeout-duration-secs S` | `--cb-cool-down-secs S` | Default 60 in the gateway, 30 in `sgl-router`. |
| `--json-log` | `--log-format json` | |
| `--log-dir DIR` | remove | Logs go to stdout. |
| `--prometheus-port`, `--prometheus-host` | remove | `/metrics` is served on `--host` and `--port`. Update scrape targets. |
| `--max-payload-size BYTES` | `SGLANG_ROUTER_MAX_BODY_BYTES=BYTES` (environment variable) | Default 32 MiB instead of 512 MiB; larger bodies get `413`. See [request body size](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/REFERENCE.md#request-body-size). |
| `--tokenizer-cache-enable-l1`, `--tokenizer-cache-l1-max-memory BYTES` | `--tokenizer-l1-cache-mb MB` | Size in MiB; `0` (default) disables the cache. |
| `--chat-template` | set it on the engines | Give the router the same model files and chat-template settings as the engines, or pass `--disable-input-ids-forwarding`; see [chat rendering](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/REFERENCE.md#chat-rendering). |
| `--reasoning-parser`, `--tool-call-parser` | set them on the engines | The engines parse. When the router serves a chat over `/generate` itself, it applies the parsers the engines report; see [OpenAI over /generate](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/REFERENCE.md#openai-over-generate). |
| `--worker-startup-timeout-secs`, `--worker-startup-check-interval` | remove | Workers register as they come up; `/readyz` returns `503` until the model can be served. |
| `--service-discovery-port`, `--bootstrap-port-annotation` | remove | Ports come from the EndpointSlices and from `/server_info`. |
| `--policy manual`, `--max-idle-secs`, `--assignment-mode` | `--policy sticky`, `--sticky-idle-secs`, `--sticky-fallback-policy` | Legacy path only. See [routing keys](#routing-keys) to preserve the client header. |

### No equivalent

| sgl-model-gateway | What to do |
| --- | --- |
| `--cache-threshold` | Remove. `--cache-affinity-min-matched-tokens` and `--cache-affinity-min-match-ratio` set the minimum match, in a different unit; see [Cache-aware routing](#cache-aware-routing). |
| `--balance-abs-threshold`, `--balance-rel-threshold` | Remove. Reorg's `--affinity-mode balanced` with `--affinity-load-factor` and `--affinity-load-gap` is the closest control. |
| `--eviction-interval` (binary), `--eviction-interval-secs` (Python), `--max-tree-size` | Remove for cache-aware routing. The prefix index follows the engines' KV events, including evictions. Legacy sticky routing has its own `--sticky-eviction-interval-secs`. |
| `--policy prefix_hash`, `--prefix-token-count`, `--prefix-hash-load-factor` | Choose `cache_aware`, `session_aware`, or `power_of_two`. |
| `--policy consistent_hashing` | Use `session_aware` for keyed affinity and update the [routing key](#routing-keys). |
| `--policy bucket`, `--bucket-adjust-interval-secs` | Configure static buckets with `--bucket-config`. |
| `--api-key` | See [Authentication](#authentication). `--worker-api-key` alone does not replace it. |
| `--max-concurrent-requests`, `--queue-size`, `--queue-timeout-secs`, `--rate-limit-tokens-per-second` | Apply deployment-wide limits and queueing at an ingress. Reorg admission flags such as `--max-inflight-requests` and `--max-waiting-requests` cap each engine. The router returns `503` when all eligible engines are at a cap. |
| `--health-*`, `--disable-health-check` | Remove, including `--health-failure-threshold` and `--health-success-threshold`. The [circuit breaker](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/REFERENCE.md#circuit-breaker) takes failing workers out of routing. |
| `--cb-success-threshold`, `--cb-window-duration-secs`, `--retry-backoff-multiplier`, `--retry-jitter-factor` | Remove. A single success closes the breaker, and the retry backoff doubles with a fixed jitter. |
| `--enable-igw` | Run one router per model. |
| `--tls-cert-path`, `--tls-key-path` | Terminate client-facing TLS at an ingress. |
| `--client-cert-path`, `--client-key-path`, `--ca-cert-paths` | Plan worker-side TLS separately. The router has no flags for a client certificate or private CA trust. |
| `--jwt-*`, `--control-plane-api-keys`, `--disable-audit-logging` (binary), `--control-plane-audit-enabled` (Python) | Not supported. |
| `--backend` (binary alias `--runtime`), `grpc://` worker URLs | Remove the backend flag and use HTTP or HTTPS URLs for SGLang engines. The released router can expose [native gRPC](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/REFERENCE.md#native-grpc) to clients with `--grpc-port`. |
| `--prometheus-duration-buckets` | The router uses fixed latency buckets. |
| `--history-backend`, `--oracle-*`, `--postgres-*`, `--redis-*`, `--mcp-config-path`, `--enable-wasm` | Not supported; the router stores no responses or conversations. |
| `--enable-mesh`, `--mesh-*` | Not supported. Router replicas share no state and run independently behind a load balancer. |
| `--enable-trace`, `--otlp-traces-endpoint` | Not supported. `traceparent` and `tracestate` are forwarded to the engines. |
| `--request-id-headers` | Not supported. `x-request-id` and `x-request-id-*` are forwarded to the engines. |
| `--shutdown-grace-period-secs` | Not supported. See `--shutdown-drain-secs` and `--termination-grace-secs` in `sgl-router --help`. |
| `--cors-allowed-origins`, `--pool-idle-timeout-secs`, `--pool-max-idle-per-host`, `--connect-timeout-secs`, `--tcp-keepalive-secs`, `--tokenizer-cache-enable-l0`, `--tokenizer-cache-l0-max-entries`, `--mini-lb`, `--test-external-dp-routing` | Not supported. |

### Routing keys

Gateway clients using `manual` or `consistent_hashing` may send
`x-smg-routing-key`. To keep that header, use one of these combinations:

- Reorg: `--chat-routing reorg --policy session_aware --session-id-header x-smg-routing-key`.
  Its default header is `x-session-id`.
- Legacy: `--chat-routing legacy --policy sticky --routing-key-header x-smg-routing-key`.
  Its default header is `x-sgl-routing-key`. Set `--sticky-idle-secs 14400`
  and `--sticky-fallback-policy random` to carry over the gateway's default
  idle timeout and fallback. Sticky otherwise defaults to 600 seconds and
  `round_robin`.

### Authentication

The gateway's `--api-key` did two things: clients had to send it as
`Authorization: Bearer <key>`, and the gateway sent it to the workers listed in
`--worker-urls`. `sgl-router` checks no client keys:

- It forwards the caller's `Authorization` header with every request it passes
  to an engine (chat, completions, `/generate`, and the others). Engines started
  with `--api-key` still reject requests without the key.
- `--worker-api-key KEY` is only for the router's own requests to the engines,
  such as reading `/server_info`. Set it when the engines run with `--api-key`,
  or the workers cannot register; see
  [engines with `--api-key`](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/REFERENCE.md#engines-with---api-key).
- The routes the router answers itself, such as `/v1/models`, `/v1/tokenize`,
  `/v1/messages/count_tokens`, `/metrics`, and `/readyz`, need no key.

A gateway that shared one key with its engines therefore maps to
`--worker-api-key KEY` with the engines unchanged: clients keep sending the same
key, and the engines check it. If the engines ran without a key, or no route may
be reachable without one, put authentication in an ingress in front of the router.
If the engine has `--admin-api-key`, clients calling `POST /flush_cache` must
send that key. The router still uses `--worker-api-key` for discovery calls
such as `/server_info`.

## PD disaggregation

Start the prefill and decode servers on separate GPUs. This single-host
example uses NIXL with UCX. The SGLang v1.0.0 CUDA 13 image includes NIXL and
UCX. For a custom CUDA 13 environment, install the CUDA 13 variant with
`pip install nixl nixl-cu13 --no-deps`. When running the engines in separate
containers on one host, use Docker's `--ipc=host` for UCX shared memory and make
the HTTP and prefill bootstrap ports reachable.

Run each engine command in its own terminal. Wait for both engines to finish
startup before starting the router. See
[PD disaggregation](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/pd_disaggregation.mdx)
for installation and additional transfer backends.

```bash
CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B \
  --disaggregation-mode prefill --disaggregation-transfer-backend nixl --port 31000
CUDA_VISIBLE_DEVICES=1 python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B \
  --disaggregation-mode decode --disaggregation-transfer-backend nixl --port 32000
```

Before:

```bash
python -m sglang_router.launch_router \
  --pd-disaggregation \
  --prefill http://127.0.0.1:31000 8998 \
  --decode http://127.0.0.1:32000 \
  --policy power_of_two \
  --host 0.0.0.0 --port 8000
```

After:

```bash
sgl-router \
  --model-id Qwen/Qwen3-0.6B \
  --worker-urls http://127.0.0.1:31000 http://127.0.0.1:32000 \
  --chat-routing reorg --policy power_of_two \
  --no-tokenizer \
  --host 0.0.0.0 --port 8000
```

- `--no-tokenizer` leaves tokenization to the engines for `power_of_two` and
  `session_aware`. Drop it to use `cache_aware`.
- Give each prefill engine on the same host a unique
  `--disaggregation-bootstrap-port` (default 8998). The router reads it from
  `/server_info`.
- The optional `--decode-dispatch-limit N` now applies per prefill DP rank.
  It requires prefill to report a positive `--optimistic-prefill-attempts` or
  deferred decode allocation. The deferred option,
  `--disaggregation-decode-allocation-policy prefill_complete`, requires
  Mooncake and must be set on both prefill and decode. Use the NIXL example
  above with the limit unset. See [DP-rank routing](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/REFERENCE.md#dp-rank-routing).

On Kubernetes, the gateway watched Pods and read the bootstrap port from the
`sglang.ai/bootstrap-port` annotation. Create a Service for each engine role
with labels and an HTTP port so Kubernetes creates EndpointSlices. The
`--prefill-selector` and `--decode-selector` values are equality matches
(`key=value` or `key==value`) against the labels copied from each Service.
The router's service account needs `get`, `list`, and `watch` on
`endpointslices` in the `discovery.k8s.io` API group.
This Kubernetes configuration has not been verified in a cluster.

```bash
sgl-router \
  --model-id Qwen/Qwen3-0.6B \
  --service-discovery --service-discovery-namespace inference \
  --prefill-selector app=qwen,role=prefill \
  --decode-selector app=qwen,role=decode \
  --chat-routing reorg --policy power_of_two --no-tokenizer \
  --host 0.0.0.0 --port 8000
```

## DP-aware routing

`--dp-aware` makes the router also pick the DP rank inside each engine. It
sends the rank as the `X-Data-Parallel-Rank` header for chat and as the
`routed_dp_rank` body field for native `/generate`, replacing the caller's
rank. It applies when the engines run several DP ranks. The router counts an engine's
ranks as `dp_size x attn_dp_size` from its `/server_info`, so either engine flag
works:

- `--dp-size N`: N full model replicas in one server, each on its own GPUs. The
  [DP and DPA guide](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/dp_dpa_router_guide.mdx)
  recommends separate servers behind the router over this mode.
- `--attn-dp-size N`: attention data parallelism inside the TP group, mainly for
  MLA and MoE models such as DeepSeek; `--tp-size` must be divisible by N.

The engines reject `--dp-size` above 1 combined with `--attn-dp-size` above 1.
This example uses one engine with two DP ranks on two GPUs. Wait for the engine
to finish startup before starting the router.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B \
  --dp-size 2 --host 127.0.0.1 --port 31000 --log-level debug
```

Before:

```bash
python -m sglang_router.launch_router \
  --worker-urls http://127.0.0.1:31000 \
  --policy power_of_two --dp-aware --port 8000
```

After:

```bash
sgl-router \
  --model-id Qwen/Qwen3-0.6B \
  --worker-urls http://127.0.0.1:31000 \
  --chat-routing reorg --policy power_of_two \
  --dp-aware --dp-rank-policy round_robin --host 0.0.0.0 --port 8000
```

The router picks the rank from, in order: a hash of the session or sticky key,
the rank with the longest cached prefix, then `--dp-rank-policy`:
`least_in_flight` (default), `round_robin`, or `least_tokens` (SGLang v1.0.0
image). In the two released builds, decode ranks use only the last step. See
[DP-rank routing](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/REFERENCE.md#dp-rank-routing).

### Using engine load reports with least_tokens

For the two-rank engine above, add these flags to the engine and set
`--dp-rank-policy least_tokens` on the router:

```bash
--kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:5557","topic":"kv"}' \
--load-publish-endpoint auto
```

In this example, ranks 0 and 1 publish KV events on ports 5557 and 5558 and
load reports on 5559 and 5560. See [Cache-aware routing](#cache-aware-routing)
for port planning. With two ranks, the router prefers the rank with lower
reported KV load, including tokens committed to queued requests and estimated
load from its own recent dispatches. It uses in-flight request counts to
break a tie or when fresh load reports are unavailable.

## Cache-aware routing

The gateway's `cache_aware` kept its own prefix tree of the request text it had
routed and stayed with the matching worker while at least `--cache-threshold`
(default 0.3) of the request matched. `sgl-router`'s `cache_aware` builds its
prefix index from KV events the engines publish, so it follows what each engine
actually holds. It needs:

- Every engine started with `--kv-events-config`. Without it, the router has no
  prefix data for that engine.
- A tokenizer in the router: `--tokenizer-path`, or the Hugging Face tokenizer of
  `--model-id` (set `HF_TOKEN` for gated models). `--no-tokenizer` does not work
  with `cache_aware`.
- Optionally, `--load-publish-endpoint auto` on every engine. The load reports
  feed the `power_of_two` fallback, balanced affinity, and the engine-reported
  admission caps.

KV events say which prefix blocks an engine holds; load reports say how busy it
is. Neither carries KV data through the router.

Start two engines. On a single host, give each engine its own GPU, HTTP port,
and KV-event ports. Wait for both engines to finish startup before starting
the router.

```bash
CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B \
  --host 127.0.0.1 --port 31000 --enable-cache-report \
  --kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:5557","topic":"kv"}' \
  --load-publish-endpoint auto
CUDA_VISIBLE_DEVICES=1 python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B \
  --host 127.0.0.1 --port 32000 --enable-cache-report \
  --kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:5567","topic":"kv"}' \
  --load-publish-endpoint auto
```

`--load-publish-endpoint auto` requires a wildcard TCP KV-event bind endpoint
such as `tcp://*:5557`. The wildcard host can be `*`, `0.0.0.0`, or `::`.
It packs the load ports after the KV-event ports, skipping any overlapping
replay range. Reserve one KV-event port and one load port per DP rank
(`dp_size x attn_dp_size` ranks), plus one replay port per rank if replay is
enabled. Keep each co-hosted engine's ranges separate. Also leave room for
derived internal ports when using attention DP. Check that `/server_info`
advertises both `endpoint_port_base` and `load_endpoint_port_base`.

```bash
curl -fsS http://127.0.0.1:31000/server_info \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["kv_events"])'
```

Before:

```bash
python -m sglang_router.launch_router \
  --worker-urls http://127.0.0.1:31000 http://127.0.0.1:32000 \
  --policy cache_aware --cache-threshold 0.3 --port 8000
```

After:

```bash
sgl-router \
  --model-id Qwen/Qwen3-0.6B \
  --worker-urls http://127.0.0.1:31000 http://127.0.0.1:32000 \
  --chat-routing reorg --policy cache_aware \
  --cache-affinity-min-matched-tokens 1024 \
  --host 0.0.0.0 --port 8000
```

- A request goes to the engine holding its longest cached prefix if the match is
  at least `--cache-affinity-min-matched-tokens` tokens (default 1024) and, when
  set, `--cache-affinity-min-match-ratio` of the prompt. Otherwise it falls back
  to `power_of_two`. The gateway's ratio does not translate into a token count;
  choose the minimum from the length of your shared prefixes.
- `--affinity-mode prefer` (default) keeps the prefix owner whenever it passes
  admission. `--affinity-mode balanced` moves a request off a busy owner, the
  closest match to the gateway's balance thresholds; see
  [prefer or balanced](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/EXAMPLES.md#prefer-or-balanced).
- In PD, `cache_aware` selects the prefill engine; decode uses `power_of_two`.
- A restarted router starts with an empty index, because engines do not
  re-announce blocks they already hold; see [gotchas](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/EXAMPLES.md#gotchas). On
  Kubernetes, `--kv-peer-selector` copies the index from a running replica; see
  [peer bootstrap](https://github.com/sgl-project/sglang/blob/v1.0.0/sgl-router/REFERENCE.md#peer-bootstrap-kubernetes).
- With attention DP across nodes, `/server_info` advertises one host for the KV
  publishers, so the router reaches only the head node's ranks. SGLang logs a
  warning at startup ([#50751](https://github.com/sgl-project/sglang/pull/50751)).
  Subscribing to every publishing rank is a "Multi-node cache-aware routing" item
  on the [SGLang 1.0 tracker](https://github.com/sgl-project/sglang/issues/50045).

## Unsupported features

| Gateway feature | In sgl-router |
| --- | --- |
| Several models behind one gateway (`--enable-igw`) | One model per router. |
| Client API keys, JWT, control-plane keys, client-facing TLS | Use an ingress. Engines still check the forwarded `Authorization` header. |
| Router-to-worker client certificates, private CA trust | See the TLS flags in [Flag mapping](#flag-mapping). |
| Rate limits and a request queue | None; use an ingress. Reorg admission caps answer `503`. |
| Active worker health checks | None; the circuit breaker takes failing workers out of routing. |
| Adding and removing workers over HTTP | None; use `--worker-urls` or Kubernetes discovery. |
| OpenAI and other non-SGLang backends, gRPC workers | None. |
| Stored responses, conversations, history databases, MCP, WASM | Unavailable in both builds. |
| Mesh and HA state sync | None; router replicas share no state. |
| OpenTelemetry export | None. |
| Separate metrics port, `smg_*` metrics | `/metrics` on the main port, `sgl_router_*` names. |

HTTP routes in the two released builds covered here:

| Gateway route | In sgl-router |
| --- | --- |
| `/generate`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/classify`, `/v1/rerank`, `/v1/models`, `/v1/tokenize`, `/v1/detokenize`, `/flush_cache`, `/server_info`, `/model_info`, `/get_server_info`, `/get_model_info`, `/health_generate`, `/health`, `/liveness`, `/readiness` | Served. |
| `POST /v1/responses` | `501`. |
| `/v1/responses/{id}` and its subroutes, `/v1/conversations` and its subroutes, `/v1/loads` | `501`, error code `unsupported_endpoint`. |
| `/workers`, `/get_loads`, `/engine_metrics`, `/parse/reasoning`, `/parse/function_call`, `/v1/tokenizers`, `/wasm`, `/ha/*` | `404`. |

New routes include `/healthz`, `/readyz`, `/v1/messages`, and
`/v1/messages/count_tokens`. The tokenize and detokenize routes require a
router tokenizer. Embeddings, classification, and reranking require plain
workers.

## Check the migration

The checks below cover static workers on one host. The legacy examples were
checked for CLI parsing. Kubernetes discovery and peer bootstrap, cross-node
PD and cache-aware routing, attention DP, and prefix-based DP rank selection
have not been verified at runtime.

1. `sgl-router --version` and `sgl-router --help` show the version you deploy
   and accept your flags.
2. `/readyz` returns `200` once the workers are registered, and `/v1/models`
   lists `--model-id`:

   ```bash
   curl -fsS http://127.0.0.1:8000/readyz
   curl -fsS http://127.0.0.1:8000/v1/models
   ```

3. A chat request works, with and without `"stream": true`:

   ```bash
   curl -sS http://127.0.0.1:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32}'
   ```

4. For PD, send a successful chat. Check that the series with
   `mode="prefill",outcome="success"` and `mode="decode",outcome="success"`
   each increase by one.

   ```bash
   curl -fsS http://127.0.0.1:8000/metrics | grep '^sgl_router_worker_requests_total'
   ```

   For DP-aware routing with `round_robin`, send four sequential chats. Look
   for alternating `Direct routing to DP rank 0` and
   `Direct routing to DP rank 1` in the engine's debug logs. The router's
   worker request counter aggregates all ranks in the same engine.

   To check `least_tokens`, use the two-rank configuration with
   `--policy power_of_two --no-tokenizer` and omit routing keys. Keep one
   request active on each rank by submitting directly to the engine's
   `/generate` endpoint with `routed_dp_rank`. Give one request a much longer
   prompt. With fresh load reports and both requests still active, send
   short chats through the router and check the engine's rank logs. Swap the
   long and short prompts between ranks and repeat. The selected rank should
   follow the lower KV load.

   For cache-aware routing, use fresh engine caches and wait for the router
   to register both workers before warming. Send a different prefix of more
   than 1024 tokens directly to each engine. Poll the device-tier
   `sgl_router_kv_tree_blocks` gauge until it increases for both workers.

   ```bash
   curl -fsS http://127.0.0.1:8000/metrics | grep '^sgl_router_kv_tree_blocks'
   ```

   With no other traffic, send six sequential non-streaming chats through the
   router using the two prefixes in the order A, A, B, A, B, B, with a fresh
   suffix for each request. After each chat, the metrics command for PD should
   show one additional `mode="plain",outcome="success"` dispatch for the
   worker warmed with that prefix. Check that the response reports at least
   1024 reused tokens in `usage.prompt_tokens_details.cached_tokens`.

5. Authentication, rate limits, and TLS are in place at the ingress; Prometheus
   scrapes the main port; dashboards and alerts use the `sgl_router_*` names.
6. Request bodies stay under the 32 MiB cap, or `SGLANG_ROUTER_MAX_BODY_BYTES`
   is raised.
7. Set `--retry-max-attempts` and `--request-timeout-secs` for your traffic.
   The gateway defaulted to five attempts and 1800 seconds. The router
   releases covered here default to one attempt and 300 seconds.
