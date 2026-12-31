# sglang-server

`sglang-server` is SGLang's Rust HTTP frontend and request-processing pipeline. It exchanges typed requests and responses with the Python scheduler while keeping latency-sensitive work outside Python.

## Code review principles

1. **Use strongly typed boundaries.** Model every supported protocol shape with structs, enums, and validated newtypes; avoid opaque values such as `serde_json::Value` and `rmpv::Value` in production paths.
2. **Keep one canonical schema.** Rust and Python must derive their wire contracts from one source of truth, aligned with `io_struct.py`, instead of independently duplicating field names, order, defaults, or validation.
3. **Make protocol declarations minimal and declarative.** A reviewer should be able to understand the wire format from its type declarations alone, without tracing fillers, conversion code, macros, or repeated field lists.
4. **Use one representation per semantic stage.** Separate external input, normalized domain data, and wire data, and convert between them once at explicit boundaries; do not keep multiple overlapping representations of the same state.
5. **Design compatibility and safety explicitly.** Version protocols, reject unsupported or malformed inputs clearly, validate lengths and resource bounds before allocation, preserve invariants in types, and test compatibility across the real Rust and Python codecs.

## TLS listener (`--ssl-port`)

`--port` is always plaintext, and every `--ssl-*` flag configures the
`--ssl-port` listener:

| Flags | `--port` | `--ssl-port` |
|---|---|---|
| no `--ssl-*` flag | plaintext | not served |
| `--ssl-port` with `--ssl-certfile` and `--ssl-keyfile` (`--ssl-client-auth none`, the default) | plaintext | HTTPS, no client certificate requested |
| plus `--ssl-client-auth required`, `--ssl-ca-certs` and `--ssl-allowed-client-identities` | plaintext | HTTPS; the client certificate must chain to the CA and carry an allowed identity |
| plus `--plaintext-listener-routes probe` | to other hosts only probes, `/metrics`, the PD bootstrap registry and the DP relay | as above |
| `--ssl-certfile` without `--ssl-port` | refused at startup | not served |

With `--ssl-port`, each listener also serves the same app over TLS 1.3 on
`--ssl-port` plus its DP port offset. With `--ssl-client-auth required`, every
TLS client must present a certificate that chains to `--ssl-ca-certs` and
carries one of `--ssl-allowed-client-identities`; any other client fails the
handshake. A `ClientIdentityExtractor` reads the identities (by default the
URI SANs without their query); an embedding package installs its own with
`Server::start_with_extensions`. The single value `*` accepts any client
certificate that chains to `--ssl-ca-certs` and skips the extractor, with a
warning at startup: use it only with a private CA that signs nothing but your
serving fleet, since with a company-wide CA it admits any holder of a
certificate. With `--enable-ssl-refresh`, a background task reads the
certificate and key every 10 s and swaps in the new pair when their content
changed (whatever their mtimes), the key matches the leaf certificate and the
leaf is valid now; otherwise the loaded pair keeps serving, and the failure is
logged once per content. Handshakes never read the files. With metrics on,
`sglang:frontend_tls_certificate_expiry_timestamp_seconds` exports the loaded
leaf's notAfter and `sglang:frontend_tls_certificate_reloads_total` counts the
reloads by `outcome`. ALPN offers `h2` only with `--enable-http2`. Requests
carry an `AcceptedOn` extension naming the listener. `tls_client_config` is the
same certificate's client side, for an embedding package's calls to a peer
engine's TLS listener: it presents the certificate (reloaded as the listener
reloads it) and accepts a peer whose certificate chains to `--ssl-ca-certs` and
names the dialed host, with no identity check. It needs `--ssl-client-auth
required`, which alone sets `--ssl-ca-certs`.

`--plaintext-listener-routes probe` limits what the plaintext listener serves
to peers on other hosts: health probes and `/metrics`, the PD bootstrap
registry, and the peer-token-checked DP relay. Every other route answers 403
there. Peers on the same host (loopback, or the listener's own address) keep
every route. It needs `--ssl-client-auth required`, so no route is served
unauthenticated, and refuses `--grpc-port`, whose listener has no TLS. The code
is in `api_server/http/{tls,listener_routes}.rs`.

The Python frontend keeps its legacy TLS for now: `--ssl-certfile` and
`--ssl-keyfile` serve HTTPS on `--port`, and it refuses `--ssl-port` and
`--ssl-client-auth required`.

## api.v1 engine instance identity

**Contract.** `GetServerInfoResponse.instance_id` (proto field 16) is an opaque string owning-runtime boot identity. The embedded Rust serving runtime mints a nonempty random UUIDv4 once when constructing `CoreHandle` / `CoreInner`, stores it on `CoreInner`, and exposes it through typed `ServerInfo` and the gRPC info mapper. HTTP `/server_info` carries the same typed field; typed fields override stale `launch_fields` snapshots, including a stale `launch_fields.instance_id`.

**Lifecycle.** The id is stable for one owning runtime across repeated reads, `CoreHandle` clones, and HTTP/gRPC adapters that share that handle. Reconnecting transports or restarting an out-of-process sidecar must not change it. A fresh owning runtime, even with the same host/port/model/version, mints a new value. It is never derived from version, topology, PID, or startup duration, and never minted per RPC. Do not reuse `PortArgs.instance_id` (shared IPC/load snapshot namespace across DP scheduler children; may be reused on worker recovery).

**Distributed scope.** Scope is the embedded Rust runtime that serves this listener and owns the scheduler process. Multiple protocol listeners sharing one `CoreHandle` share the id. Independent DP/node owning runtimes each have their own id. This is not a cluster-wide epoch and does not prove that every TP follower restarted. Server info still uses its normal scheduler round-trip; this field alone is not a health check or request-cleanup proof. An empty field from an older peer means identity is unsupported/unknown; clients must not replace it with static model metadata.

**Compatibility.** Older peers omit field 16; current decoders treat that as an empty id. Legacy readers ignore the new field and keep their `version`. `sglang-api-types` 0.1.1 added the instance ID. Version 0.3.0 adds the administrative Shutdown schema.

**Validation.** Deterministic fake-transport coverage lives in the existing Rust unit tests (no GPU/model required):

```bash
cargo test -p sglang-server --lib server_info_instance_id
cargo test -p sglang-api-types get_server_info_instance_id_is_wire_compatible
cargo test -p sglang-api-types --test json_parity
```

These tests are written but have not been executed. Only code generation and
static checks have run; compilation, CPU execution, live engine restart and GPU
validation remain pending. Tracking: https://github.com/sgl-project/sglang/issues/38075.

### Administrative Shutdown

With `--grpc-port`, an administrator may configure `--admin-api-key` to protect management
methods. Shutdown additionally requires `SGLANG_ENABLE_NATIVE_SHUTDOWN_RPC=1` and the owning
runtime's `instance_id`. Its acknowledgement means the operation was accepted. The supervisor
observes the launcher's exit: 0 for a confirmed clean RPC shutdown, 75 (`EX_TEMPFAIL`) if the
listener could not confirm quiescence or a scheduler had to be killed. An ordinary SIGTERM
keeps its existing process-exit behavior.

Shutdown and SIGTERM share the listener drain. The additional P/D checks are opt-in
so existing deployments keep their SIGTERM behavior and Mooncake bookkeeping.
They require the RPC flag, gRPC port and admin key above, single-rank Mooncake
with deferred decode KV release, and no role switching.

On these listeners the local drain gives KV transfers the configured
`SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT` after frontend work finishes,
with a 2-second minimum so an idle scheduler can report once after drain starts.
Allow extra termination grace for active requests, the launcher's scheduler-exit window (15 seconds)
and process teardown.

### Ownership fencing

`SGLANG_ENABLE_NATIVE_OWNERSHIP_FENCING=1` (with `--grpc-port` and `--admin-api-key`) lets
one external controller own a listener at a time. The supervisor calls `TransferOwnership`
with the admin bearer key, the listener's `instance_id` and `dp_rank`, and the epoch it last
saw. Exactly one transfer from that epoch succeeds and returns the new epoch and an opaque grant.
The new controller sends the grant as `sglang-ownership-grant` metadata on Generate, Abort
and the Ollama, Anthropic, Score and Responses RPCs. A missing grant is `UNAUTHENTICATED`;
a grant already stale on arrival is `FAILED_PRECONDITION`, before anything is submitted or
cancelled. A request whose grant goes stale after it arrives (while a pause holds it, say)
is refused when it registers; the Anthropic, Responses and Score adapters report that in
their own status mapping.

A transfer cancels the old owner's generations that Intake has not accepted yet. Accepted
work keeps running, and the new owner can abort it by rid. gRPC Abort takes the grant, not
the admin key; the supervisor can still abort through HTTP `/abort_request`, pause, and the
other admin-key RPCs. HTTP generation carries no grant and is always refused, so `--warmups`
is refused at launch. Sessions and KvEvents are not fenced. Ownership is per listener: send
the grant to the listener that issued it, not through a router. A restart mints a new
`instance_id` and starts at epoch 0 with no owner.

## Chat completions and tokenize rendering (`sglang-processor`)

`RenderedChat` aliases `sglang_processor::PreparedChat`, and both `/v1/chat/completions` (lowered and non-lowered/fallback paths) and `/v1/tokenize` chat requests render through `sglang-processor`'s strict chat preparation pipeline (`ChatPrepareOptions { allow_unverified_schema_regex: true }` for standalone serving without a Python fallback engine):

- **Raw chat history and message-level tools:** Text chats with SGLang-valid shapes outside `dynamo-protocols`' typed message schema — extended roles (`latest_reminder`, plus `root` for SGLang/MiniMax-M3 validation parity), non-system message-level `tools`, optional non-user `content`/`tool_call_id`/`name`, assistant `thinking`/`reasoning` or `tool_reference` content parts, and flexible `tool_calls` shapes — validate and render through `ValidatedChat` even when OpenAI chat lowering is unavailable, while generation options and effective tool declarations are parsed separately via borrowed map deserialization. Templates that fall back to typed compatibility rendering (`prepare_chat_compat`) remain bounded by `dynamo-protocols`' typed message schema.
- **Chat tokenization (`/v1/tokenize`):** Chat (`messages`) requests validate `model` as a string (default `"default"`), normalize tokenize reasoning effort and chat options (`normalize_tokenize_effort`, `normalize_tokenize_chat_options`), and render through `ValidatedTokenizeChat` (default chat semantics, forwarding `model_config.is_multimodal` to legacy BOS encoding) or `prepare_chat_format` (explicit `add_generation_prompt` + `add_special_tokens`, default `false`). When the strict formatter declines, `render_or_compat` falls back to typed compatibility rendering (`ValidatedTokenizeChat::prepare_compat` or `prepare_chat_format_compat`) without cloning whole request bodies or repeating validation. Supplied `input_ids` skip template rendering after running schema/tool/format validation (`validate_chat_input` / `validate_chat_format`), model-level validation (`validate_pretokenized_chat`), and `model_config.is_multimodal` media checks; non-`input_ids` requests reject unsupported media content parts after validation on both text-only and multimodal deployments.
- **Pre-tokenized `input_ids` and `ignore_eos`:** When `input_ids` is supplied on `/v1/chat/completions`, the server still validates the original message metadata, effective tools, model-level pretokenized rules (`validate_pretokenized_chat`), and prompt broadcast budget (`check_prompt_copies` sized by actual element byte width) before admitting the IDs directly without injecting legacy template stop strings. On raw chat prompts, `ignore_eos` is validated as a Pydantic boolean (rejecting `null`) before request logging, propagated to `sampling_params.ignore_eos`, and skips legacy template stop strings when `true`.
- **Formatter selection:** `load_chat_support` forwards `tool_call_parser` and `reasoning_parser` into `sglang_processor::select_chat_formatter`. `--hf-chat-template-name` remains `None` and rejected at Rust server launch via `RUST_SERVER_UNSUPPORTED_ARGS` (`python/sglang/srt/arg_groups/validation_hook.py`).
- **Unified reasoning initial state:** `/v1/chat/completions`, `/v1/messages`, and `/v1/responses` all resolve initial reasoning state (`force_reasoning` / `require_reasoning`) and special-token retention (`skip_special_tokens`) through the shared `resolve_chat_reasoning_state` helper backed by `ChatModel::request_thinking` and `sglang_processor::prompt_starts_in_reasoning`, borrowing the already-built chat body without cloning `chat_template_kwargs` on `/v1/messages` and `/v1/responses`.
