// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Introspection for newly-discovered workers.
//!
//! Two concurrent requests, because the worker answers two different
//! questions on two different endpoints: `/model_info` reports the identity
//! the worker currently serves under (a weight update moves it), while
//! `/server_info` reports its launch configuration — kv-event publisher,
//! disaggregation role, and whether the engine serves cleartext h2c. The
//! result is dispatched by the manager: registry consumes
//! `served_model_name` and `enable_http2`, the optional `KvEventIndex`
//! consumes the resolved `EventConfig`.
//!
//! `served_model_name` is taken from `/model_info`, falling back to
//! `/server_info` for workers that predate the field there.
//!
//! # Failure semantics
//!
//! `fetch` is **infallible** — any error (network, non-2xx, JSON parse,
//! invalid worker URL) is logged and yields `None` for whatever that request
//! was carrying, so the caller can register the worker with empty `model_ids`
//! and no kv-events attachment. The two requests fail independently. Workers
//! that need accuracy around publisher availability use
//! `kv_events::discovery::fetch_event_config` directly (it returns
//! `Result<Option<EventConfig>>`); the manager intentionally doesn't.

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::time::Duration;

use reqwest::header::{HeaderValue, AUTHORIZATION};
use serde::Deserialize;
use sglang_processor::openai::OpenAiSettings;
use tracing::warn;
use url::Url;

use crate::state::kv_events::{format_tcp_endpoint, EventConfig, RankEndpoints};

/// Default timeout for `/server_info`. Conservative for a small JSON
/// payload served by SGLang's HTTP server.
pub(crate) const SERVER_INFO_TIMEOUT: Duration = Duration::from_secs(2);

/// Retry budget for transient `/server_info` failures (connect/timeout/5xx).
/// 4xx + JSON-parse errors short-circuit — they're authoritative.
/// EndpointSlice can flip ready=true before the worker's HTTP server is
/// actually serving; without retry, that race lands a worker in the
/// registry with empty model_ids and chat dispatch fails with 502.
const FETCH_MAX_ATTEMPTS: u32 = 3;
const FETCH_BACKOFF_BASE: Duration = Duration::from_millis(100);

/// Resolved per-worker bootstrap state.
///
/// `served_model_name` populates the registry; `event_config` is handed
/// to `KvEventIndex::add_worker` (skipping its own fetch);
/// `disaggregation_role` lets the worker manager override the discovery
/// backend's PD classification (and fill in `WorkerSpec.bootstrap_port`
/// for prefill workers) — see `manager::register_one`.
#[derive(Debug, Clone, Default)]
pub struct ServerInfo {
    pub served_model_name: Option<String>,
    pub event_config: Option<EventConfig>,
    pub disaggregation_role: Option<DisaggregationRole>,
    /// Whether the engine was launched with `--enable-http2` (Granian,
    /// serving cleartext h2c + HTTP/1.1), from the `/server_info` launch
    /// record. `Some(true)` ⇒ the router may forward over h2c;
    /// `Some(false)` / `None` ⇒ stay on HTTP/1.1 — which is also what a
    /// worker whose `/server_info` did not answer gets, so an unread
    /// protocol costs throughput and never correctness. Consumed by
    /// `manager::register_one` to set [`crate::workers::WireProtocol`].
    pub enable_http2: Option<bool>,
    /// DP ranks behind the endpoint, mirroring the engine's `num_dp_ranks_of`;
    /// an absent field counts as 1.
    pub dp_ranks: u32,
    /// The engine's OpenAI-layer server args; `None` when `/server_info` did not report them.
    pub openai: Option<OpenAiSettings>,
    /// The engine's native gRPC port (`--grpc-port`), served beside HTTP.
    pub grpc_port: Option<u16>,
    /// Whether a prefill engine computes a request before its decode peer
    /// bootstraps: `--optimistic-prefill-attempts` above 0 or
    /// `--disaggregation-decode-allocation-policy` set to `prefill_complete`,
    /// `prefill_start` or `just_in_time`.
    /// `--decode-dispatch-limit` holds decode back until earlier KV has
    /// arrived, so a prefill without either never starts. `None` when
    /// `/server_info` predates the field or did not answer.
    pub prefill_before_bootstrap: Option<bool>,
    /// Whether the engine's chat template renders a system message after the
    /// first; `false` when `/server_info` predates the field or did not answer.
    pub supports_inline_system: bool,
    /// Whether a prefill engine answers a request for at most one token with
    /// no decode; `false` when `/server_info` predates the field or did not answer.
    pub prefill_answers_alone: bool,
    /// `ServerArgs.disaggregation_transfer_backend` (e.g. `"mooncake"`,
    /// `"nixl"`, `"ascend"`, `"mori"`, `"fake"`), trimmed of whitespace.
    /// `None` when `/server_info` did not answer, predates the field, or
    /// reports `null` or an empty string.
    pub disaggregation_transfer_backend: Option<String>,
    pub media_url_policy: Option<crate::workers::worker::MediaUrlPolicy>,
    /// `/model_info`'s `has_*_understanding` verdicts; all `None` when the
    /// endpoint did not answer or the engine predates the fields.
    pub modality_support: crate::workers::worker::ModalitySupport,
    pub server_info_missing: bool,
}

/// PD classification derived from a worker's `/server_info` response.
///
/// `Some(_)` means the worker self-disclosed its role and we should trust
/// it over the discovery backend's classification. `None` (the
/// `ServerInfo::disaggregation_role` value, not a variant here) means the
/// worker didn't tell us — older SGLang, missing field, or a partial
/// response — and the backend's classification wins. See the resolution
/// table in `resolve_disaggregation_role`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisaggregationRole {
    Plain,
    Prefill { bootstrap_port: u16 },
    Decode,
}

/// Client for the router's own requests to workers, sending `auth` (from
/// `--worker-api-key`) as the `Authorization` header when set.
pub fn worker_client(timeout: Duration, auth: Option<HeaderValue>) -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(timeout)
        .default_headers(auth.map(|v| (AUTHORIZATION, v)).into_iter().collect())
        .build()
        .expect("worker http client builds")
}

/// Performs the two round-trips concurrently and projects the responses into
/// `ServerInfo`. Cheap to clone — wraps a `reqwest::Client` (which is
/// internally `Arc`-backed).
#[derive(Clone)]
pub struct WorkerIntrospector {
    client: reqwest::Client,
}

impl WorkerIntrospector {
    /// Build with an unauthenticated client and the given request timeout.
    pub fn new(timeout: Duration) -> Self {
        Self::with_client(worker_client(timeout, None))
    }

    /// Reuse a caller-owned `reqwest::Client`. Useful in tests that want
    /// to assert request shape via a fake HTTP transport, or to share a
    /// connection pool across components.
    pub fn with_client(client: reqwest::Client) -> Self {
        Self { client }
    }

    /// Fetch `/model_info` and `/server_info` for the worker, concurrently.
    /// Never returns an error: any failure is logged at `warn!` and yields
    /// `None` for the fields that request carried. Callers register the
    /// worker with empty model IDs and no event subscription on the
    /// failure path; future re-discovery will retry.
    ///
    /// Transient failures (network errors, 5xx) are retried up to
    /// `FETCH_MAX_ATTEMPTS` times with exponential backoff. 4xx
    /// responses and JSON-parse errors short-circuit immediately —
    /// the worker answered authoritatively, retrying won't help.
    pub async fn fetch(&self, worker_url: &str) -> ServerInfo {
        let base = worker_url.trim_end_matches('/');
        let server_info_url = format!("{base}/server_info");
        let model_info_url = format!("{base}/model_info");
        let (parsed, model_info) = tokio::join!(
            Self::fetch_with_retry::<serde_json::Value>(&self.client, &server_info_url, worker_url),
            Self::fetch_with_retry::<ModelInfoBody>(&self.client, &model_info_url, worker_url),
        );
        // A worker that answers one endpoint and not the other still gets
        // registered with whatever did answer.
        // Parsed apart, so an engine that reports them oddly loses only OpenAI lowering.
        let server_info_missing = parsed.is_none();
        let openai = parsed
            .as_ref()
            .filter(|info| info.get("incremental_streaming_output").is_some())
            .and_then(|info| OpenAiSettings::deserialize(info).ok());
        let parsed: ServerInfoBody = parsed
            .and_then(|info| {
                serde_json::from_value(info)
                    .map_err(|e| {
                        warn!(worker_url = %worker_url, error = %e,
                        "introspect: /server_info fields did not parse; treating it as absent")
                    })
                    .ok()
            })
            .unwrap_or_default();

        // `/model_info` is the effective identity; `/server_info` is the launch
        // record, kept as the fallback for workers that predate the field
        // there. An empty string is the same as absent on either.
        let modality_support = model_info
            .as_ref()
            .map(|body| crate::workers::worker::ModalitySupport {
                image: body.has_image_understanding,
                audio: body.has_audio_understanding,
                video: body.has_video_understanding,
            })
            .unwrap_or_default();
        let non_empty = |name: String| Some(name).filter(|name| !name.is_empty());
        let served_model_name = model_info
            .and_then(|body| body.served_model_name)
            .and_then(non_empty)
            .or_else(|| parsed.served_model_name.and_then(non_empty));
        if served_model_name.is_none() {
            warn!(
                worker_url = %worker_url,
                "introspect: no `served_model_name` on /model_info or /server_info; registering worker with empty model_ids"
            );
        }

        // EAGLE-family speculative decoding ⇒ the worker hashes KV blocks over
        // token bigrams, except on hybrid (Mamba/linear-attention) models.
        let is_bigram = crate::state::kv_events::classify_bigram(
            parsed.speculative_algorithm.as_deref(),
            worker_url,
        ) && !parsed.uses_mamba_radix_cache;
        let event_config = parsed
            .kv_events
            .map(|block| resolve_event_config(block, worker_url, is_bigram));

        let disaggregation_role = resolve_disaggregation_role(
            parsed.disaggregation_mode.as_deref(),
            parsed.disaggregation_bootstrap_port,
            worker_url,
        );

        ServerInfo {
            served_model_name,
            event_config,
            disaggregation_role,
            enable_http2: parsed.enable_http2,
            dp_ranks: parsed
                .dp_size
                .unwrap_or(1)
                .saturating_mul(parsed.attn_dp_size.unwrap_or(1)),
            openai,
            grpc_port: parsed.grpc_port,
            prefill_before_bootstrap: parsed.optimistic_prefill_attempts.map(|attempts| {
                attempts > 0
                    || matches!(
                        parsed.disaggregation_decode_allocation_policy.as_deref(),
                        Some("prefill_complete" | "prefill_start" | "just_in_time")
                    )
            }),
            supports_inline_system: parsed.supports_inline_system,
            prefill_answers_alone: parsed.prefill_answers_alone,
            disaggregation_transfer_backend: crate::workers::worker::normalize_transfer_backend(
                parsed.disaggregation_transfer_backend,
            ),
            media_url_policy: parsed.allow_private_media_hosts.map(|allow_private| {
                crate::workers::worker::MediaUrlPolicy {
                    allowed_domains: parsed.allowed_media_domains.unwrap_or_default(),
                    allow_private,
                    max_file_bytes: parsed
                        .media_url_max_file_size_mb
                        .filter(|&mb| mb > 0)
                        .map(|mb| mb.saturating_mul(1 << 20)),
                }
            }),
            modality_support,
            server_info_missing,
        }
    }

    /// Issue one introspection GET with bounded retry on transient errors.
    /// Returns `Some(body)` on success, `None` after exhausting retries or on
    /// an authoritative answer (4xx, unparsable JSON). The caller decides what
    /// a missing body costs — each endpoint carries different fields.
    async fn fetch_with_retry<T: serde::de::DeserializeOwned>(
        client: &reqwest::Client,
        url: &str,
        worker_url: &str,
    ) -> Option<T> {
        let mut delay = FETCH_BACKOFF_BASE;
        for attempt in 1..=FETCH_MAX_ATTEMPTS {
            match client.get(url).send().await {
                Err(e) => {
                    warn!(
                        worker_url = %worker_url,
                        url = %url,
                        attempt,
                        error = %e,
                        "introspect: request failed; will retry"
                    );
                }
                Ok(resp) if resp.status().is_server_error() => {
                    warn!(
                        worker_url = %worker_url,
                        url = %url,
                        attempt,
                        status = %resp.status(),
                        "introspect: returned 5xx; will retry"
                    );
                }
                Ok(resp) if !resp.status().is_success() => {
                    warn!(
                        worker_url = %worker_url,
                        url = %url,
                        status = %resp.status(),
                        "introspect: returned non-2xx; treating the endpoint as absent"
                    );
                    return None;
                }
                Ok(resp) => match resp.json::<T>().await {
                    Ok(body) => return Some(body),
                    Err(e) => {
                        warn!(
                            worker_url = %worker_url,
                            url = %url,
                            error = %e,
                            "introspect: JSON parse failed; treating the endpoint as absent"
                        );
                        return None;
                    }
                },
            }
            if attempt < FETCH_MAX_ATTEMPTS {
                tokio::time::sleep(delay).await;
                delay *= 2;
            }
        }
        warn!(
            worker_url = %worker_url,
            url = %url,
            attempts = FETCH_MAX_ATTEMPTS,
            "introspect: failed after retries; treating the endpoint as absent"
        );
        None
    }
}

/// Map the two `disaggregation_*` fields from `/server_info` into a
/// `DisaggregationRole`. Returns `None` when the worker hasn't told us
/// enough to be useful — the caller treats that as "defer to the
/// discovery backend's classification" instead of forcing Plain, which
/// preserves backwards compatibility with SGLang versions that predate
/// the field.
///
/// Resolution table:
///
/// | `disaggregation_mode`        | `disaggregation_bootstrap_port` | Result                              |
/// |------------------------------|----------------------------------|-------------------------------------|
/// | `None` (older SGLang)        | _any_                            | `None` — defer to backend           |
/// | `Some("null")`               | _any_                            | `Some(Plain)`                       |
/// | `Some("prefill")`            | `Some(p)`                        | `Some(Prefill { bootstrap_port: p })` |
/// | `Some("prefill")`            | `None`                           | warn + `None` — defer to backend    |
/// | `Some("decode")`             | _any_                            | `Some(Decode)`                      |
/// | `Some(other)`                | _any_                            | warn + `None`                       |
fn resolve_disaggregation_role(
    mode: Option<&str>,
    bootstrap_port: Option<u16>,
    worker_url: &str,
) -> Option<DisaggregationRole> {
    match mode {
        None => None,
        Some("null") => Some(DisaggregationRole::Plain),
        Some("prefill") => match bootstrap_port {
            Some(p) => Some(DisaggregationRole::Prefill { bootstrap_port: p }),
            None => {
                warn!(
                    worker_url = %worker_url,
                    "introspect: /server_info reports disaggregation_mode=\"prefill\" but \
                     disaggregation_bootstrap_port is missing; deferring to the discovery \
                     backend's classification"
                );
                None
            }
        },
        Some("decode") => Some(DisaggregationRole::Decode),
        Some(other) => {
            warn!(
                worker_url = %worker_url,
                disaggregation_mode = %other,
                "introspect: /server_info has unknown disaggregation_mode value; \
                 deferring to the discovery backend's classification"
            );
            None
        }
    }
}

fn is_wildcard_host(host: &str) -> bool {
    matches!(
        host,
        "*" | "0.0.0.0" | "::" | "[::]" | "::ffff:0.0.0.0" | "[::ffff:0.0.0.0]"
    )
}

/// Substitute a wildcard bind host (`*`, `0.0.0.0`, `::`, `[::]`) with
/// the host parsed from the worker URL — the router has to connect to
/// a routable address.  An unparsable worker URL leaves the host
/// unchanged: the subsequent ZMQ connect will fail visibly with the
/// wildcard literal, which is the same observable failure mode that
/// would occur today if the bind/connect were skipped.
pub(crate) fn resolve_event_config(
    block: KvEventsBlock,
    worker_url: &str,
    is_bigram: bool,
) -> EventConfig {
    let worker_host = Url::parse(worker_url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_owned));
    let allow_loopback = worker_host.as_deref().is_some_and(is_loopback_host);
    let trimmed_endpoint_host = block.endpoint_host.trim();
    let endpoint_is_wildcard = is_wildcard_host(trimmed_endpoint_host);
    let host = if endpoint_is_wildcard {
        match worker_host {
            Some(h) => h,
            None => {
                warn!(
                    worker_url = %worker_url,
                    "introspect: cannot parse worker_url for wildcard substitution; keeping advertised host"
                );
                trimmed_endpoint_host.to_owned()
            }
        }
    } else {
        trimmed_endpoint_host.to_owned()
    };
    let dp_rank_hosts = match block.dp_rank_hosts {
        Some(raw_hosts) if endpoint_is_wildcard && !raw_hosts.is_empty() => {
            if raw_hosts.len() != block.dp_size as usize {
                warn!(
                    worker_url = %worker_url,
                    dp_size = block.dp_size,
                    dp_rank_hosts_len = raw_hosts.len(),
                    "introspect: dp_rank_hosts length disagrees with dp_size; missing ranks fall back to default host"
                );
            }
            raw_hosts
                .into_iter()
                .enumerate()
                .map(|(dp_rank, raw)| {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() || is_wildcard_host(trimmed) {
                        return host.clone();
                    }
                    // Same trust boundary as `rank_endpoints`: a host that fails
                    // concrete-endpoint validation (loopback on a remote worker,
                    // malformed) falls back to the default host.
                    if validate_concrete_tcp_endpoint(&format_tcp_endpoint(trimmed, 1), allow_loopback)
                        .is_none()
                    {
                        warn!(
                            worker_url = %worker_url,
                            dp_rank,
                            advertised_host = %trimmed,
                            "introspect: dp_rank_hosts entry is not a dialable host; falling back to default host"
                        );
                        return host.clone();
                    }
                    trimmed.to_owned()
                })
                .collect()
        }
        _ => Vec::new(),
    };
    let rank_endpoints = block
        .rank_endpoints
        .map(|rows| resolve_rank_endpoints(rows, block.dp_size, worker_url, allow_loopback));
    EventConfig {
        host,
        port_base: block.endpoint_port_base,
        topic: block.topic,
        load_port_base: block.load_endpoint_port_base,
        load_topic: block.load_topic,
        replay_port_base: block.replay_endpoint_port_base,
        block_size: block.block_size,
        dp_size: block.dp_size,
        is_bigram,
        rank_endpoints,
        dp_rank_hosts,
    }
}

fn resolve_rank_endpoints(
    rows: Vec<RawRankEndpoints>,
    dp_size: u32,
    worker_url: &str,
    allow_loopback: bool,
) -> BTreeMap<u32, RankEndpoints> {
    let mut resolved = BTreeMap::new();
    for row in rows {
        if row.dp_rank >= dp_size || resolved.contains_key(&row.dp_rank) {
            warn!(
                worker_url,
                dp_rank = row.dp_rank,
                dp_size,
                "introspect: ignoring out-of-range or duplicate rank_endpoints row"
            );
            continue;
        }
        let check = |field: &'static str, raw: Option<String>| -> Option<String> {
            let raw = raw?;
            let valid = validate_concrete_tcp_endpoint(&raw, allow_loopback);
            if valid.is_none() {
                warn!(worker_url, dp_rank = row.dp_rank, field, endpoint = %raw, "introspect: rejecting invalid concrete TCP endpoint");
            }
            valid
        };
        let entry = RankEndpoints {
            endpoint: check("endpoint", row.endpoint),
            replay_endpoint: check("replay_endpoint", row.replay_endpoint),
            load_endpoint: check("load_endpoint", row.load_endpoint),
        };
        if entry.endpoint.is_some()
            || entry.replay_endpoint.is_some()
            || entry.load_endpoint.is_some()
        {
            resolved.insert(row.dp_rank, entry);
        }
    }
    resolved
}

fn is_loopback_host(host: &str) -> bool {
    let h = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.');
    h.eq_ignore_ascii_case("localhost")
        || h.parse::<Ipv4Addr>().is_ok_and(|ip| ip.is_loopback())
        || h.parse::<Ipv6Addr>().is_ok_and(|ip| {
            ip.is_loopback() || ip.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        })
}

/// Validate a concrete `tcp://<host>:<port>` endpoint advertised in `rank_endpoints`.
/// Rejects wildcards, port 0, whitespace, malformed authorities, ambiguous numeric
/// IPv4 shorthands, and loopback targets when the worker itself is non-loopback.
fn validate_concrete_tcp_endpoint(raw: &str, allow_loopback: bool) -> Option<String> {
    if raw.chars().any(char::is_whitespace) {
        return None;
    }
    let authority = raw.strip_prefix("tcp://")?;
    if authority.is_empty() || authority.contains(['/', '?', '#', '@']) {
        return None;
    }
    let (host, port_str, is_v6) = if let Some(rest) = authority.strip_prefix('[') {
        let (h, p) = rest.split_once("]:")?;
        (h, p, true)
    } else {
        let (h, p) = authority.rsplit_once(':')?;
        if h.is_empty() || h.contains(':') || h == "*" {
            return None;
        }
        (h, p, false)
    };
    if port_str.is_empty()
        || !port_str.bytes().all(|b| b.is_ascii_digit())
        || port_str.parse::<u16>().ok().is_none_or(|p| p == 0)
    {
        return None;
    }
    if is_v6 {
        let ip: Ipv6Addr = host.parse().ok()?;
        let unspec =
            ip.is_unspecified() || ip.to_ipv4_mapped().is_some_and(|v4| v4.is_unspecified());
        if unspec || (!allow_loopback && is_loopback_host(host)) {
            return None;
        }
        return Some(raw.to_owned());
    }
    if let Ok(ip) = host.parse::<Ipv4Addr>() {
        if ip.is_unspecified() || (!allow_loopback && ip.is_loopback()) {
            return None;
        }
        return Some(raw.to_owned());
    }
    let stripped = host.strip_suffix('.').unwrap_or(host);
    let numeric_shorthand = stripped.split('.').all(|lbl| {
        !lbl.is_empty()
            && (lbl.bytes().all(|b| b.is_ascii_digit())
                || lbl
                    .strip_prefix("0x")
                    .or_else(|| lbl.strip_prefix("0X"))
                    .is_some_and(|h| !h.is_empty() && h.bytes().all(|b| b.is_ascii_hexdigit())))
    });
    let valid_host = !stripped.is_empty()
        && !numeric_shorthand
        && stripped.split('.').all(|lbl| {
            !lbl.is_empty()
                && lbl.len() <= 63
                && !lbl.starts_with('-')
                && !lbl.ends_with('-')
                && lbl.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        });
    (valid_host && (allow_loopback || !is_loopback_host(stripped))).then(|| raw.to_owned())
}

/// Projection of `/model_info` used by the introspector: the identity the
/// worker currently serves under. `#[serde(default)]` so an engine that
/// predates the field still deserialises.
#[derive(Debug, Default, Deserialize)]
struct ModelInfoBody {
    #[serde(default)]
    served_model_name: Option<String>,
    /// Modality verdicts; absent is "no claim" (sglang#62720), kept as `None`
    /// so the router never gates on a field the engine did not send.
    #[serde(default)]
    has_image_understanding: Option<bool>,
    #[serde(default)]
    has_audio_understanding: Option<bool>,
    #[serde(default)]
    has_video_understanding: Option<bool>,
}

/// Projection of `/server_info` used by the introspector. Every field is
/// `#[serde(default)]` so a worker that exposes only some of them still
/// deserialises; downstream callers handle `None` as "absent".
#[derive(Debug, Default, Deserialize)]
struct ServerInfoBody {
    /// The launch record's value, and the fallback for a worker whose
    /// `/model_info` predates the field.
    #[serde(default)]
    served_model_name: Option<String>,
    #[serde(default)]
    kv_events: Option<KvEventsBlock>,
    /// Top-level `speculative_algorithm`. EAGLE-family values
    /// (EAGLE / EAGLE3 / FROZEN_KV_MTP) ⇒ the worker hashes KV blocks over
    /// token bigrams. Absent on workers without speculative decoding.
    #[serde(default)]
    speculative_algorithm: Option<String>,
    /// Hybrid (Mamba/linear-attention) models keep unigram KV keys even
    /// under EAGLE.
    #[serde(default)]
    uses_mamba_radix_cache: bool,
    /// Carries the value of `ServerArgs.disaggregation_mode`
    /// (`"null"` | `"prefill"` | `"decode"`). Absent on older SGLang
    /// versions that predate the field.
    #[serde(default)]
    disaggregation_mode: Option<String>,
    /// `ServerArgs.disaggregation_bootstrap_port`. Meaningful only when
    /// `disaggregation_mode == "prefill"`; the prefill server's
    /// bootstrap server binds to exactly this port (no internal offset).
    #[serde(default)]
    disaggregation_bootstrap_port: Option<u16>,
    /// `ServerArgs.enable_http2`. `true` ⇒ the engine runs Granian and
    /// serves cleartext h2c alongside HTTP/1.1, so the router may forward
    /// to it with prior knowledge. Absent on older SGLang versions that
    /// predate the flag.
    #[serde(default)]
    enable_http2: Option<bool>,
    #[serde(default)]
    dp_size: Option<u32>,
    /// Absent on engines that express attention DP through `dp_size`.
    #[serde(default)]
    attn_dp_size: Option<u32>,
    #[serde(default)]
    grpc_port: Option<u16>,
    /// `ServerArgs.optimistic_prefill_attempts`; absent on engines that predate it.
    /// Signed like the engine's unvalidated `int`, so a negative value reads as
    /// no optimistic prefill instead of failing the whole body.
    #[serde(default)]
    optimistic_prefill_attempts: Option<i64>,
    /// `ServerArgs.disaggregation_decode_allocation_policy`.
    #[serde(default)]
    disaggregation_decode_allocation_policy: Option<String>,
    /// `OpenAIServingChat.supports_inline_system`, which the engine's own
    /// `/v1/messages` acts on; only its HTTP `/server_info` reports it.
    #[serde(default)]
    supports_inline_system: bool,
    /// Set by engines that answer a hostless one-token PD prefill request.
    #[serde(default)]
    prefill_answers_alone: bool,
    /// `ServerArgs.disaggregation_transfer_backend`. Absent on older SGLang
    /// versions that predate the field.
    #[serde(default)]
    disaggregation_transfer_backend: Option<String>,
    #[serde(default)]
    allowed_media_domains: Option<Vec<String>>,
    #[serde(default)]
    allow_private_media_hosts: Option<bool>,
    #[serde(default)]
    media_url_max_file_size_mb: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct KvEventsBlock {
    // Forward-compatibility: the only publisher implementation
    // supported on the router side is ZMQ. Keeping the field optional
    // means a future SGLang that adds a non-ZMQ publisher string won't
    // fail deserialize; the resulting subscriber will still try to open
    // a ZMQ connection and fail visibly.
    #[allow(dead_code)]
    #[serde(default)]
    publisher: Option<String>,
    pub endpoint_host: String,
    pub endpoint_port_base: u16,
    #[serde(default)]
    pub topic: String,
    /// Base port of the dedicated load-snapshot socket range. Absent on
    /// workers that predate load publishing (`None` ⇒ no load subscriber).
    #[serde(default)]
    pub load_endpoint_port_base: Option<u16>,
    #[serde(default)]
    pub load_topic: Option<String>,
    #[serde(default)]
    pub replay_endpoint_port_base: Option<u16>,
    /// Per-DP-rank hosts when publishing ranks span multiple nodes (indexed
    /// by `dp_rank`). Absent or null on single-node workers and older engines.
    #[serde(default)]
    pub dp_rank_hosts: Option<Vec<String>>,
    pub block_size: u32,
    pub dp_size: u32,
    /// Authoritative per-rank concrete endpoints for multi-node engines.
    /// Absent on single-node engines and engines that predate the field.
    #[serde(default)]
    pub rank_endpoints: Option<Vec<RawRankEndpoints>>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct RawRankEndpoints {
    pub dp_rank: u32,
    #[serde(default)]
    pub endpoint: Option<String>,
    #[serde(default)]
    pub replay_endpoint: Option<String>,
    #[serde(default)]
    pub load_endpoint: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::get, Json, Router};
    use serde_json::{json, Value};
    use std::sync::Arc;
    use tokio::net::TcpListener;
    use tokio::sync::oneshot;

    /// A worker that serves `/server_info` only: an SGLang that predates
    /// `served_model_name` on `/model_info`.
    async fn spawn_fake_worker(body: Value) -> (String, oneshot::Sender<()>) {
        spawn_fake_worker_with_model_info(body, None).await
    }

    async fn spawn_fake_worker_with_model_info(
        server_info: Value,
        model_info: Option<Value>,
    ) -> (String, oneshot::Sender<()>) {
        let body = Arc::new(server_info);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let mut app = Router::new().route(
            "/server_info",
            get(move || {
                let body = body.clone();
                async move { Json((*body).clone()) }
            }),
        );
        if let Some(model_info) = model_info {
            let model_info = Arc::new(model_info);
            app = app.route(
                "/model_info",
                get(move || {
                    let model_info = model_info.clone();
                    async move { Json((*model_info).clone()) }
                }),
            );
        }
        let (tx, rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = rx.await;
                })
                .await;
        });
        (format!("http://127.0.0.1:{port}"), tx)
    }

    fn fast_introspector() -> WorkerIntrospector {
        WorkerIntrospector::new(Duration::from_millis(500))
    }

    /// An engine started with `--api-key` answers `/server_info` only to the key.
    #[tokio::test]
    async fn fetch_sends_worker_api_key() {
        let app = Router::new().route(
            "/server_info",
            get(|headers: axum::http::HeaderMap| async move {
                match headers.get(AUTHORIZATION) {
                    Some(v) if v == "Bearer k" => Ok(Json(json!({"served_model_name": "m"}))),
                    _ => Err(axum::http::StatusCode::UNAUTHORIZED),
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });

        let auth = Some(HeaderValue::from_static("Bearer k"));
        let keyed = WorkerIntrospector::with_client(worker_client(Duration::from_secs(1), auth));
        assert_eq!(
            keyed.fetch(&url).await.served_model_name.as_deref(),
            Some("m")
        );
        assert_eq!(
            fast_introspector().fetch(&url).await.served_model_name,
            None
        );
    }

    /// The PRIMARY `/server_info` path (the introspector, not the discovery.rs
    /// fallback) must flag `is_bigram` for an EAGLE worker so the policy picks
    /// the bigram hasher. Regression guard for the duplicated parse + the
    /// `resolve_event_config(.., is_bigram)` threading.
    #[tokio::test]
    async fn fetch_sets_is_bigram_for_eagle_worker() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "served_model_name": "m",
            "speculative_algorithm": "EAGLE",
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "*",
                "endpoint_port_base": 5557,
                "topic": "",
                "block_size": 64,
                "dp_size": 1,
            }
        }))
        .await;
        let cfg = fast_introspector()
            .fetch(&url)
            .await
            .event_config
            .expect("kv_events present");
        assert!(
            cfg.is_bigram,
            "EAGLE worker via the introspector must set is_bigram"
        );
    }

    /// A hybrid (Mamba/KDA) EAGLE worker keeps unigram KV keys, so it must
    /// NOT be bigram.
    #[tokio::test]
    async fn fetch_no_bigram_for_hybrid_eagle_worker() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "served_model_name": "m",
            "speculative_algorithm": "EAGLE",
            "uses_mamba_radix_cache": true,
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "*",
                "endpoint_port_base": 5557,
                "topic": "",
                "block_size": 64,
                "dp_size": 1,
            }
        }))
        .await;
        let cfg = fast_introspector().fetch(&url).await.event_config.unwrap();
        assert!(!cfg.is_bigram);
    }

    /// A non-speculative worker (no `speculative_algorithm`) must NOT be bigram.
    #[tokio::test]
    async fn fetch_no_bigram_without_speculative_algorithm() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "served_model_name": "m",
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "*",
                "endpoint_port_base": 5557,
                "topic": "",
                "block_size": 64,
                "dp_size": 1,
                "replay_endpoint_port_base": 5558,
            }
        }))
        .await;
        let cfg = fast_introspector()
            .fetch(&url)
            .await
            .event_config
            .expect("kv_events present");
        assert!(!cfg.is_bigram, "non-speculative worker must not be bigram");
        assert_eq!(cfg.replay_port_base, Some(5558));
    }

    #[tokio::test]
    async fn fetch_returns_both_served_model_name_and_event_config() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "served_model_name": "Qwen3-0.6B",
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "10.1.2.3",
                "endpoint_port_base": 6000,
                "topic": "kv",
                "block_size": 64,
                "dp_size": 2,
            }
        }))
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert_eq!(got.served_model_name.as_deref(), Some("Qwen3-0.6B"));
        let cfg = got.event_config.expect("kv_events present");
        assert_eq!(cfg.host, "10.1.2.3");
        assert_eq!(cfg.port_base, 6000);
        assert_eq!(cfg.topic, "kv");
        assert_eq!(cfg.block_size, 64);
        assert_eq!(cfg.dp_size, 2);
    }

    #[tokio::test]
    async fn fetch_substitutes_wildcard_host() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "served_model_name": "m",
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "*",
                "endpoint_port_base": 5557,
                "topic": "kv",
                "block_size": 64,
                "dp_size": 1,
            }
        }))
        .await;
        let got = fast_introspector().fetch(&url).await;
        let cfg = got.event_config.expect("kv_events present");
        assert_eq!(cfg.host, "127.0.0.1");
        assert!(cfg.dp_rank_hosts.is_empty());
        assert_eq!(cfg.host_for_rank(0), "127.0.0.1");
    }

    #[tokio::test]
    async fn fetch_resolves_per_dp_rank_hosts_and_fallbacks() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "served_model_name": "m",
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "*",
                "endpoint_port_base": 34720,
                "load_endpoint_port_base": 34728,
                "load_topic": "load",
                "replay_endpoint_port_base": 34721,
                "dp_rank_hosts": ["192.0.2.9", "fd00::2", "[fd00::3]", "*", ""],
                "topic": "",
                "block_size": 64,
                "dp_size": 6,
            }
        }))
        .await;
        let cfg = fast_introspector()
            .fetch(&url)
            .await
            .event_config
            .expect("kv_events present");
        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.host_for_rank(0), "192.0.2.9");
        assert_eq!(cfg.host_for_rank(1), "fd00::2");
        assert_eq!(cfg.host_for_rank(2), "[fd00::3]");
        assert_eq!(cfg.host_for_rank(3), "127.0.0.1");
        assert_eq!(cfg.host_for_rank(4), "127.0.0.1");
        assert_eq!(cfg.host_for_rank(5), "127.0.0.1");
        assert_eq!(cfg.kv_endpoint(0).as_deref(), Some("tcp://192.0.2.9:34720"));
        assert_eq!(cfg.kv_endpoint(1).as_deref(), Some("tcp://[fd00::2]:34721"));
        assert_eq!(cfg.kv_endpoint(2).as_deref(), Some("tcp://[fd00::3]:34722"));
        assert_eq!(
            cfg.load_endpoint(1).as_deref(),
            Some("tcp://[fd00::2]:34729")
        );
        assert_eq!(
            cfg.replay_endpoint(2).as_deref(),
            Some("tcp://[fd00::3]:34723")
        );
        assert_eq!(cfg.kv_endpoint(5).as_deref(), Some("tcp://127.0.0.1:34725"));

        let (url_explicit, _s2) = spawn_fake_worker(json!({
            "served_model_name": "m",
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "198.51.100.3",
                "endpoint_port_base": 6000,
                "dp_rank_hosts": ["192.0.2.9", "192.0.2.23"],
                "topic": "",
                "block_size": 64,
                "dp_size": 2,
            }
        }))
        .await;
        let cfg_explicit = fast_introspector()
            .fetch(&url_explicit)
            .await
            .event_config
            .expect("kv_events present");
        assert_eq!(cfg_explicit.host, "198.51.100.3");
        assert!(cfg_explicit.dp_rank_hosts.is_empty());
        assert_eq!(cfg_explicit.host_for_rank(1), "198.51.100.3");

        let (url_null, _s3) = spawn_fake_worker(json!({
            "served_model_name": "m",
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "*",
                "endpoint_port_base": 5557,
                "dp_rank_hosts": null,
                "topic": "",
                "block_size": 64,
                "dp_size": 2,
            }
        }))
        .await;
        let cfg_null = fast_introspector()
            .fetch(&url_null)
            .await
            .event_config
            .expect("kv_events present");
        assert!(cfg_null.dp_rank_hosts.is_empty());
        assert_eq!(cfg_null.host_for_rank(1), "127.0.0.1");
    }

    /// `dp_rank_hosts` entries cross the same trust boundary as
    /// `rank_endpoints`: loopback on a remote worker and malformed hosts
    /// fall back to the default host instead of being dialed.
    #[test]
    fn dp_rank_hosts_reject_loopback_and_malformed_hosts_on_remote_workers() {
        let block: KvEventsBlock = serde_json::from_value(json!({
            "publisher": "zmq",
            "endpoint_host": "*",
            "endpoint_port_base": 5557,
            "dp_rank_hosts": ["127.0.0.1", "localhost", "bad host", "a/b", "192.0.2.9", "fd00::9"],
            "topic": "",
            "block_size": 64,
            "dp_size": 6,
        }))
        .unwrap();
        let cfg = resolve_event_config(block, "http://10.0.0.5:30000", false);
        assert_eq!(cfg.host, "10.0.0.5");
        for rank in 0..4 {
            assert_eq!(cfg.host_for_rank(rank), "10.0.0.5", "rank {rank}");
        }
        assert_eq!(cfg.host_for_rank(4), "192.0.2.9");
        assert_eq!(cfg.host_for_rank(5), "fd00::9");

        let loopback_block: KvEventsBlock = serde_json::from_value(json!({
            "publisher": "zmq",
            "endpoint_host": "*",
            "endpoint_port_base": 5557,
            "dp_rank_hosts": ["127.0.0.2", "::1"],
            "topic": "",
            "block_size": 64,
            "dp_size": 2,
        }))
        .unwrap();
        let cfg = resolve_event_config(loopback_block, "http://127.0.0.1:30000", false);
        assert_eq!(cfg.host_for_rank(0), "127.0.0.2");
        assert_eq!(cfg.host_for_rank(1), "::1");
    }

    #[tokio::test]
    async fn fetch_returns_empty_on_connection_refused() {
        // Port 1 is reserved; bind a temp listener to reserve a free
        // port then drop it so the connect fails fast.
        let temp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = temp.local_addr().unwrap().port();
        drop(temp);
        let url = format!("http://127.0.0.1:{port}");
        let got = fast_introspector().fetch(&url).await;
        assert!(
            got.served_model_name.is_none(),
            "served_model_name must be None on connection refused"
        );
        assert!(
            got.event_config.is_none(),
            "event_config must be None on connection refused"
        );
    }

    #[tokio::test]
    async fn fetch_prefers_model_info_over_server_info_for_the_name() {
        let (url, _shutdown) = spawn_fake_worker_with_model_info(
            json!({"served_model_name": "at-launch"}),
            Some(json!({"served_model_name": "after-weight-update"})),
        )
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert_eq!(
            got.served_model_name.as_deref(),
            Some("after-weight-update")
        );
    }

    #[tokio::test]
    async fn fetch_reads_modality_support_and_keeps_absent_fields_as_no_claim() {
        let (url, _shutdown) = spawn_fake_worker_with_model_info(
            json!({}),
            Some(json!({
                "served_model_name": "vlm",
                "has_image_understanding": true,
                "has_video_understanding": false,
            })),
        )
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert_eq!(got.modality_support.image, Some(true));
        assert_eq!(got.modality_support.video, Some(false));
        assert_eq!(got.modality_support.audio, None);
    }

    #[tokio::test]
    async fn fetch_falls_back_to_server_info_when_model_info_lacks_the_name() {
        let (url, _shutdown) = spawn_fake_worker_with_model_info(
            json!({"served_model_name": "at-launch"}),
            Some(json!({"model_path": "/models/m"})),
        )
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert_eq!(got.served_model_name.as_deref(), Some("at-launch"));
    }

    /// An empty name on either surface is the same as absent.
    #[tokio::test]
    async fn fetch_treats_an_empty_name_as_absent_on_both() {
        let (url, _shutdown) = spawn_fake_worker_with_model_info(
            json!({"served_model_name": "at-launch"}),
            Some(json!({"served_model_name": ""})),
        )
        .await;
        assert_eq!(
            fast_introspector()
                .fetch(&url)
                .await
                .served_model_name
                .as_deref(),
            Some("at-launch"),
        );

        let (url, _shutdown) =
            spawn_fake_worker_with_model_info(json!({"served_model_name": ""}), None).await;
        assert!(fast_introspector()
            .fetch(&url)
            .await
            .served_model_name
            .is_none());
    }

    #[tokio::test]
    async fn fetch_keeps_the_name_when_server_info_is_absent() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new().route(
            "/model_info",
            get(|| async { Json(json!({"served_model_name": "m"})) }),
        );
        let (tx, rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = rx.await;
                })
                .await;
        });
        let _shutdown = tx;
        let got = fast_introspector()
            .fetch(&format!("http://127.0.0.1:{port}"))
            .await;
        assert_eq!(got.served_model_name.as_deref(), Some("m"));
        assert!(got.event_config.is_none());
        assert!(got.disaggregation_role.is_none());
    }

    #[tokio::test]
    async fn fetch_only_served_model_name_when_kv_events_absent() {
        let (url, _shutdown) = spawn_fake_worker(json!({"served_model_name": "m"})).await;
        let got = fast_introspector().fetch(&url).await;
        assert_eq!(got.served_model_name.as_deref(), Some("m"));
        assert!(got.event_config.is_none());
    }

    #[tokio::test]
    async fn fetch_only_event_config_when_served_model_name_absent() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "127.0.0.1",
                "endpoint_port_base": 5557,
                "topic": "",
                "block_size": 64,
                "dp_size": 1,
            }
        }))
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert!(got.served_model_name.is_none());
        let cfg = got.event_config.expect("kv_events present");
        assert_eq!(cfg.port_base, 5557);
    }

    /// `disaggregation_mode=prefill` + a bootstrap port → manager should
    /// see the worker as a prefill peer with the supplied port. This is
    /// the happy path that lets PD-on-K8s skip pod annotations entirely.
    #[tokio::test]
    async fn fetch_resolves_prefill_role_with_bootstrap_port() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
            "disaggregation_bootstrap_port": 8998,
        }))
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert_eq!(
            got.disaggregation_role,
            Some(DisaggregationRole::Prefill {
                bootstrap_port: 8998
            }),
        );
    }

    /// `disaggregation_mode=decode` → role is Decode regardless of any
    /// bootstrap-port field value (decode workers don't bind one).
    #[tokio::test]
    async fn fetch_resolves_decode_role() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "decode",
        }))
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert_eq!(got.disaggregation_role, Some(DisaggregationRole::Decode));
    }

    /// `disaggregation_mode="null"` is SGLang's explicit "not
    /// disaggregated" value — we trust it and force the worker to Plain
    /// even if the discovery backend mistakenly classified it as
    /// prefill/decode.
    #[tokio::test]
    async fn fetch_resolves_plain_role_when_mode_is_null() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "null",
        }))
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert_eq!(got.disaggregation_role, Some(DisaggregationRole::Plain));
    }

    /// `enable_http2: true` is surfaced so the manager forwards over h2c.
    #[tokio::test]
    async fn fetch_surfaces_enable_http2_true() {
        let (url, _shutdown) = spawn_fake_worker_with_model_info(
            json!({"served_model_name": "m", "enable_http2": true}),
            Some(json!({"served_model_name": "m"})),
        )
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert_eq!(got.enable_http2, Some(true));
    }

    /// An explicit `enable_http2: false` (HTTP/1.1-only engine) is surfaced
    /// as `Some(false)`, distinct from the older-SGLang absent case.
    #[tokio::test]
    async fn fetch_surfaces_enable_http2_false() {
        let (url, _shutdown) = spawn_fake_worker_with_model_info(
            json!({"served_model_name": "m", "enable_http2": false}),
            Some(json!({"served_model_name": "m"})),
        )
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert_eq!(got.enable_http2, Some(false));
    }

    /// Older SGLang predates `enable_http2`; its absence must read as
    /// `None` (the manager then keeps the safe HTTP/1.1 default), not as a
    /// parse failure.
    #[tokio::test]
    async fn fetch_enable_http2_absent_is_none() {
        let (url, _shutdown) = spawn_fake_worker(json!({"served_model_name": "m"})).await;
        let got = fast_introspector().fetch(&url).await;
        assert_eq!(got.enable_http2, None);
    }

    /// An engine that predates the field reads as no, so `/v1/messages` lifts
    /// inline system turns rather than send one its template may reject.
    #[tokio::test]
    async fn fetch_reads_supports_inline_system() {
        for (body, want) in [
            (json!({"supports_inline_system": true}), true),
            (json!({"supports_inline_system": false}), false),
            (json!({}), false),
        ] {
            let (url, _shutdown) = spawn_fake_worker(body).await;
            let info = fast_introspector().fetch(&url).await;
            assert_eq!(info.supports_inline_system, want);
        }
    }

    #[tokio::test]
    async fn fetch_reads_the_media_url_policy() {
        use crate::workers::MediaUrlPolicy;
        let policy = |domains: &[&str], allow_private| {
            Some(MediaUrlPolicy {
                allowed_domains: domains.iter().map(|d| d.to_string()).collect(),
                allow_private,
                max_file_bytes: None,
            })
        };
        let capped = |mb: u64| {
            Some(MediaUrlPolicy {
                max_file_bytes: Some(mb << 20),
                ..policy(&[], false).unwrap()
            })
        };
        for (body, want) in [
            (
                json!({"allowed_media_domains": [], "allow_private_media_hosts": false, "media_url_max_file_size_mb": 5}),
                capped(5),
            ),
            (
                json!({"allowed_media_domains": [], "allow_private_media_hosts": false, "media_url_max_file_size_mb": 0}),
                policy(&[], false),
            ),
            (
                json!({"allowed_media_domains": ["a.example"], "allow_private_media_hosts": false}),
                policy(&["a.example"], false),
            ),
            (
                json!({"allowed_media_domains": [], "allow_private_media_hosts": true}),
                policy(&[], true),
            ),
            (
                json!({"allowed_media_domains": null, "allow_private_media_hosts": false}),
                policy(&[], false),
            ),
            (json!({"allowed_media_domains": ["a.example"]}), None),
            (json!({}), None),
        ] {
            let (url, _shutdown) = spawn_fake_worker(body.clone()).await;
            let info = fast_introspector().fetch(&url).await;
            assert_eq!(info.media_url_policy, want, "{body}");
            assert!(!info.server_info_missing);
        }
    }

    #[tokio::test]
    async fn an_unanswered_server_info_is_marked_missing() {
        let closed = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", closed.local_addr().unwrap());
        drop(closed);
        let info = fast_introspector().fetch(&url).await;
        assert!(info.server_info_missing);
        assert_eq!(info.media_url_policy, None);
    }

    /// An engine that predates the field keeps every request on prefill and decode.
    #[tokio::test]
    async fn fetch_reads_prefill_answers_alone() {
        for (body, want) in [
            (json!({"prefill_answers_alone": true}), true),
            (json!({"prefill_answers_alone": false}), false),
            (json!({}), false),
        ] {
            let (url, _shutdown) = spawn_fake_worker(body).await;
            let info = fast_introspector().fetch(&url).await;
            assert_eq!(info.prefill_answers_alone, want);
        }
    }

    #[tokio::test]
    async fn fetch_counts_dp_ranks() {
        for (body, want) in [
            (json!({"dp_size": 1, "attn_dp_size": 8}), 8),
            (json!({"dp_size": 4}), 4),
        ] {
            let (url, _shutdown) = spawn_fake_worker(body).await;
            assert_eq!(fast_introspector().fetch(&url).await.dp_ranks, want);
        }
    }

    #[tokio::test]
    async fn fetch_reports_whether_prefill_runs_before_bootstrap() {
        for (body, want) in [
            (json!({"optimistic_prefill_attempts": 2}), Some(true)),
            (
                json!({
                    "optimistic_prefill_attempts": 0,
                    "disaggregation_decode_allocation_policy": "prefill_complete",
                }),
                Some(true),
            ),
            (
                json!({
                    "optimistic_prefill_attempts": 0,
                    "disaggregation_decode_allocation_policy": "prefill_start",
                }),
                Some(true),
            ),
            (
                json!({
                    "optimistic_prefill_attempts": 0,
                    "disaggregation_decode_allocation_policy": "just_in_time",
                }),
                Some(true),
            ),
            (
                json!({
                    "optimistic_prefill_attempts": 0,
                    "disaggregation_decode_allocation_policy": "early",
                }),
                Some(false),
            ),
            (json!({"optimistic_prefill_attempts": -1}), Some(false)),
            (json!({}), None),
        ] {
            let (url, _shutdown) = spawn_fake_worker(body).await;
            let info = fast_introspector().fetch(&url).await;
            assert_eq!(info.prefill_before_bootstrap, want);
        }
    }

    /// Partial data (`prefill` mode with no bootstrap port) returns
    /// `None` so the manager keeps the discovery backend's
    /// classification. The alternative — forcing Plain — would silently
    /// demote a misconfigured prefill worker to plain dispatch.
    #[tokio::test]
    async fn fetch_defers_to_backend_when_prefill_mode_lacks_bootstrap_port() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "prefill",
        }))
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert!(
            got.disaggregation_role.is_none(),
            "prefill with no bootstrap port must defer to backend, got {:?}",
            got.disaggregation_role,
        );
    }

    /// Older SGLang doesn't expose `disaggregation_mode`. The
    /// introspector must not invent a classification — the discovery
    /// backend's seed (K8s labels, static-urls Plain default) still
    /// drives mode for these workers.
    #[tokio::test]
    async fn fetch_defers_to_backend_when_mode_field_is_absent() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "served_model_name": "m",
        }))
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert!(got.disaggregation_role.is_none());
    }

    /// Unknown `disaggregation_mode` value (future SGLang adds a new
    /// disaggregation flavor, network garbled the field, etc.) → defer
    /// to backend rather than guessing.
    #[tokio::test]
    async fn fetch_defers_to_backend_when_mode_is_unrecognized() {
        let (url, _shutdown) = spawn_fake_worker(json!({
            "served_model_name": "m",
            "disaggregation_mode": "encode_only",
            "disaggregation_bootstrap_port": 8998,
        }))
        .await;
        let got = fast_introspector().fetch(&url).await;
        assert!(got.disaggregation_role.is_none());
    }

    /// `rank_endpoints` is validated field-by-field and, when present, is
    /// authoritative: a rejected or omitted rank never falls back to the
    /// scalar `host` + `port_base + dp_rank` derivation, because that
    /// derivation is exactly the multi-node blind spot the table exists to
    /// fix.
    #[test]
    fn rank_endpoints_are_validated_and_authoritative() {
        let block: KvEventsBlock = serde_json::from_value(json!({
            "publisher": "zmq", "endpoint_host": "*", "endpoint_port_base": 5557,
            "topic": "kv", "load_endpoint_port_base": 5559, "load_topic": "load",
            "replay_endpoint_port_base": 5558, "block_size": 64, "dp_size": 3,
            "rank_endpoints": [
                {"dp_rank": 0, "endpoint": "tcp://10.0.1.10:5557", "replay_endpoint": "tcp://10.0.1.10:5558", "load_endpoint": "tcp://10.0.1.10:5559"},
                {"dp_rank": 1, "endpoint": "tcp://[fd00::2]:80", "replay_endpoint": "tcp://0.0.0.0:5558", "load_endpoint": "tcp://10.0.2.20:5560"},
                {"dp_rank": 2, "endpoint": "tcp://127.0.0.1:5559", "replay_endpoint": "tcp://127.1:5560", "load_endpoint": "tcp://[::ffff:0.0.0.0]:5561"}
            ]
        }))
        .unwrap();
        let cfg = resolve_event_config(block, "http://10.0.1.10:30000", false);
        assert_eq!(cfg.kv_endpoint(0).as_deref(), Some("tcp://10.0.1.10:5557"));
        assert_eq!(cfg.kv_endpoint(1).as_deref(), Some("tcp://[fd00::2]:80"));
        assert_eq!(cfg.replay_endpoint(1), None); // invalid sibling dropped independently
        assert_eq!(
            cfg.load_endpoint(1).as_deref(),
            Some("tcp://10.0.2.20:5560")
        );
        assert_eq!(cfg.kv_endpoint(2), None); // remote loopback + shorthands rejected, no scalar fallback
        assert_eq!(cfg.load_endpoint(2), None);

        // Authoritative empty rank_endpoints never reconstructs from scalars.
        let empty: KvEventsBlock = serde_json::from_value(json!({
            "endpoint_host": "*", "endpoint_port_base": 5557, "topic": "kv",
            "load_endpoint_port_base": 5559, "load_topic": "load",
            "block_size": 64, "dp_size": 2, "rank_endpoints": []
        }))
        .unwrap();
        let empty_cfg = resolve_event_config(empty, "http://10.0.1.10:30000", false);
        assert_eq!(empty_cfg.rank_endpoints, Some(BTreeMap::new()));
        assert_eq!(empty_cfg.kv_endpoint(0), None);
        assert!(!empty_cfg.has_load_stream());

        // Loopback is allowed when the worker HTTP URL itself is loopback.
        assert!(validate_concrete_tcp_endpoint("tcp://127.0.0.1:5557", true).is_some());
        for bad in [
            "tcp://*:5557",
            "tcp://10.0.0.1:0",
            "tcp://0x7f000001:5557",
            "tcp:// 10.0.0.1:5557",
        ] {
            assert!(validate_concrete_tcp_endpoint(bad, true).is_none(), "{bad}");
        }
    }

    /// `disaggregation_transfer_backend` is trimmed of whitespace; absent,
    /// `null`, empty, or whitespace-only values read as `None` (unknown) so
    /// older workers stay compatible.
    #[tokio::test]
    async fn fetch_reads_disaggregation_transfer_backend() {
        for (body, want) in [
            (
                json!({"disaggregation_transfer_backend": "nixl"}),
                Some("nixl"),
            ),
            (
                json!({"disaggregation_transfer_backend": "mooncake"}),
                Some("mooncake"),
            ),
            (
                json!({"disaggregation_transfer_backend": "  nixl \t\n"}),
                Some("nixl"),
            ),
            (
                json!({"disaggregation_transfer_backend": "ascend"}),
                Some("ascend"),
            ),
            (
                json!({"disaggregation_transfer_backend": "mori"}),
                Some("mori"),
            ),
            (
                json!({"disaggregation_transfer_backend": "fake"}),
                Some("fake"),
            ),
            (json!({}), None),
            (json!({"disaggregation_transfer_backend": null}), None),
            (json!({"disaggregation_transfer_backend": ""}), None),
            (json!({"disaggregation_transfer_backend": "   \t "}), None),
        ] {
            let (url, _shutdown) = spawn_fake_worker(body.clone()).await;
            let info = fast_introspector().fetch(&url).await;
            assert_eq!(
                info.disaggregation_transfer_backend.as_deref(),
                want,
                "body={body}",
            );
        }
    }
}
