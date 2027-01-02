//! Per-worker KV-event publisher discovery.
//!
//! Calls the worker's `/server_info` endpoint (extended on the SGLang
//! Python side) to learn where to connect its ZMQ KV-event publisher.
//! Returns an [`EventConfig`] on success or `Ok(None)` when the worker
//! is reachable but explicitly does not run an event publisher (older
//! SGLang, `kv-events-config` unset, `null` publisher, etc.).
//!
//! # Failure semantics
//!
//! - Network errors and 5xx responses are **transient** and retried
//!   inside [`fetch_event_config`] up to [`FETCH_MAX_ATTEMPTS`] with
//!   exponential backoff. If every attempt fails, the call returns
//!   `Err(_)` so the caller can distinguish "definitely not publishing"
//!   (`Ok(None)`) from "we couldn't tell" (`Err`).
//! - 4xx responses are non-retriable (the worker answered
//!   authoritatively) and surface as `Err`.
//! - Caller behaviour: [`super::index::KvEventIndex::add_worker`] logs
//!   the error and skips subscription, but the worker remains in the
//!   broader router registry. Future re-discovery may retry.

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::{anyhow, Result};
use serde::Deserialize;
use tracing::{debug, warn};
use url::Url;

use crate::workers::introspect::{resolve_event_config, KvEventsBlock};

/// Concrete, dialable ZMQ endpoints advertised for a single DP rank.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RankEndpoints {
    pub endpoint: Option<String>,
    pub replay_endpoint: Option<String>,
    pub load_endpoint: Option<String>,
}

/// Format `tcp://{host}:{port}`, bracketing bare IPv6 literals.
pub(crate) fn format_tcp_endpoint(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("tcp://[{host}]:{port}")
    } else {
        format!("tcp://{host}:{port}")
    }
}

/// Per-worker KV-event publisher configuration, resolved to something the
/// router can directly use to open ZMQ SUB sockets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventConfig {
    /// The host the router should connect to. If the worker reports a
    /// wildcard bind host (`*`, `0.0.0.0`, `::`) this is replaced by the
    /// host parsed out of the worker URL; otherwise the explicit
    /// `endpoint_host` is kept verbatim.
    pub host: String,
    /// Base port for rank 0. Per-rank port = `port_base + dp_rank`.
    pub port_base: u16,
    /// ZMQ topic prefix the router should SUBSCRIBE to.
    pub topic: String,
    /// Base port of the worker's dedicated load-snapshot socket range
    /// (per-rank load port = `load_port_base + dp_rank`). `None` when the
    /// worker predates load publishing — the load subscriber is then skipped
    /// and selection falls back to the router-side in-flight counter.
    pub load_port_base: Option<u16>,
    /// Topic prefix for the dedicated load socket. The publisher advertises
    /// it with `load_port_base`; both fields are required before subscribing.
    pub load_topic: Option<String>,
    /// Base port of the publisher's replay ROUTER (rank r = base + r), used to
    /// re-fetch batches lost in a sequence gap. `None` when not advertised.
    pub replay_port_base: Option<u16>,
    /// Base port of the publisher's snapshot ROUTER (rank r = base + r).
    /// `None` when not advertised.
    pub snapshot_port_base: Option<u16>,
    /// Worker-reported `page_size`. Callers MUST compare against their
    /// own configured `block_size`; a mismatch produces silent
    /// miscompute since [`super::hash::compute_block_hashes`] is keyed
    /// on the caller's value, not on this one.
    pub block_size: u32,
    /// Number of attention-DP ranks publishing. The router opens this
    /// many SUB connections (one per rank), skipping any rank whose
    /// `port_base + dp_rank` overflows `u16`.
    pub dp_size: u32,
    /// Whether the worker uses EAGLE-family speculative decoding (EAGLE /
    /// EAGLE3 / FROZEN_KV_MTP), reported via `/server_info`'s top-level
    /// `speculative_algorithm`. When true the worker hashes KV blocks over
    /// overlapping token *bigrams* (`is_bigram = is_eagle`), so the router must
    /// use [`super::hash::compute_block_hashes_bigram`] for its query hashes to
    /// match the worker's stored hashes — otherwise cache-aware routing
    /// silently never matches and degrades to min-load.
    pub is_bigram: bool,
    /// Authoritative per-rank concrete endpoints for multi-node engines
    /// (`kv_events.rank_endpoints`). `None` falls back to the scalar
    /// `host` + `*_port_base + dp_rank` derivation; `Some` (including an
    /// empty table) is authoritative and never reconstructed from scalars.
    pub rank_endpoints: Option<BTreeMap<u32, RankEndpoints>>,
    /// Per-DP-rank hosts for multi-node workers on the scalar fallback path;
    /// empty falls back to [`Self::host`]. `rank_endpoints` stays authoritative.
    pub dp_rank_hosts: Vec<String>,
}

impl EventConfig {
    /// Host the router should dial for `dp_rank`: uses `dp_rank_hosts[dp_rank]`
    /// when present and non-empty, otherwise falls back to [`Self::host`].
    pub fn host_for_rank(&self, dp_rank: u32) -> &str {
        self.dp_rank_hosts
            .get(dp_rank as usize)
            .filter(|h| !h.is_empty())
            .map(String::as_str)
            .unwrap_or(self.host.as_str())
    }

    /// Whether this worker advertises a complete, dialable load stream.
    /// Gates both the load subscriber and the load-rank bookkeeping, so a
    /// worker can never be expected to report load on a stream nothing
    /// opened.
    pub fn has_load_stream(&self) -> bool {
        self.load_topic.is_some()
            && match &self.rank_endpoints {
                Some(ranks) => ranks
                    .iter()
                    .any(|(&r, ep)| r < self.dp_size && ep.load_endpoint.is_some()),
                None => self.load_port_base.is_some(),
            }
    }

    fn resolve_endpoint(
        &self,
        dp_rank: u32,
        port_base: Option<u16>,
        pick: impl FnOnce(&RankEndpoints) -> &Option<String>,
    ) -> Option<String> {
        if dp_rank >= self.dp_size {
            return None;
        }
        match &self.rank_endpoints {
            Some(ranks) => ranks.get(&dp_rank).and_then(|r| pick(r).clone()),
            None => {
                let port = u16::try_from(u32::from(port_base?).saturating_add(dp_rank)).ok()?;
                Some(format_tcp_endpoint(self.host_for_rank(dp_rank), port))
            }
        }
    }

    /// Concrete ZMQ KV-event SUB endpoint for `dp_rank`, if dialable.
    pub fn kv_endpoint(&self, dp_rank: u32) -> Option<String> {
        self.resolve_endpoint(dp_rank, Some(self.port_base), |r| &r.endpoint)
    }

    /// Concrete ZMQ load-snapshot SUB endpoint for `dp_rank`, if dialable.
    pub fn load_endpoint(&self, dp_rank: u32) -> Option<String> {
        self.load_topic.as_ref()?;
        self.resolve_endpoint(dp_rank, self.load_port_base, |r| &r.load_endpoint)
    }

    /// Concrete ZMQ replay ROUTER endpoint for `dp_rank`, if advertised.
    pub fn replay_endpoint(&self, dp_rank: u32) -> Option<String> {
        self.resolve_endpoint(dp_rank, self.replay_port_base, |r| &r.replay_endpoint)
    }

    /// Concrete ZMQ snapshot ROUTER endpoint for `dp_rank`, if advertised.
    /// `rank_endpoints` rows carry none.
    pub fn snapshot_endpoint(&self, dp_rank: u32) -> Option<String> {
        self.resolve_endpoint(dp_rank, self.snapshot_port_base, |_| &None)
    }

    /// Dialable KV ranks in ascending order.
    pub(crate) fn kv_ranks(&self) -> Vec<u32> {
        (0..self.dp_size)
            .filter(|&r| self.kv_endpoint(r).is_some())
            .collect()
    }

    /// Dialable load ranks in ascending order.
    pub(crate) fn load_ranks(&self) -> Vec<u32> {
        (0..self.dp_size)
            .filter(|&r| self.load_endpoint(r).is_some())
            .collect()
    }
}

/// Default timeout for the `/server_info` introspection request. The
/// worker is on the same network as the router in production; 2 seconds
/// is generous and still bounds router-startup latency.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(2);

/// Bounded retry for transient `/server_info` failures. A worker that just
/// booted may need a few hundred ms before its HTTP server accepts
/// requests; retry absorbs the race without permanently disabling
/// cache-aware routing for that worker.
const FETCH_MAX_ATTEMPTS: u32 = 3;
const FETCH_BACKOFF_BASE: Duration = Duration::from_millis(100);

/// Fetch the worker's KV-event publisher config via `/server_info`.
///
/// Returns:
/// - `Ok(Some(cfg))` when the worker exposed a usable `kv_events` block.
/// - `Ok(None)` when the worker is **reachable** but explicitly does not
///   expose one (older SGLang, `kv-events-config` unset, `null`
///   publisher, etc.). Cache-aware routing is disabled for that worker.
/// - `Err(_)` when `worker_url` cannot be parsed, OR when every transient
///   attempt failed (network error or 5xx). Caller decides whether to
///   retry; the worker is still added to the registry but cache-aware
///   routing is disabled until a future re-discovery.
pub async fn fetch_event_config(
    worker_url: &str,
    client: &reqwest::Client,
) -> Result<Option<EventConfig>> {
    Ok(fetch_event_config_with_mode(worker_url, client)
        .await?
        .map(|(cfg, _)| cfg))
}

/// Like [`fetch_event_config`], also reporting whether `/server_info` declared
/// `disaggregation_mode = "decode"`.
pub(super) async fn fetch_event_config_with_mode(
    worker_url: &str,
    client: &reqwest::Client,
) -> Result<Option<(EventConfig, bool)>> {
    let parsed =
        Url::parse(worker_url).map_err(|e| anyhow!("invalid worker_url {worker_url}: {e}"))?;
    if parsed.host_str().is_none() {
        return Err(anyhow!("worker_url {worker_url} has no host"));
    }

    let server_info_url = format!("{}/server_info", worker_url.trim_end_matches('/'));

    let body = fetch_with_retry(&server_info_url, worker_url, client).await?;

    // EAGLE-family speculative decoding ⇒ the worker hashes KV blocks over
    // token bigrams, except on hybrid (Mamba/linear-attention) models.
    let is_bigram = classify_bigram(body.speculative_algorithm.as_deref(), worker_url)
        && !body.uses_mamba_radix_cache;
    let is_decode = body
        .disaggregation_mode
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case("decode"));

    let block = match body.kv_events {
        Some(b) => b,
        None => {
            debug!(
                worker_url = worker_url,
                "kv-events discovery: /server_info has no kv_events block; worker is not publishing"
            );
            return Ok(None);
        }
    };

    Ok(Some((
        resolve_event_config(block, worker_url, is_bigram),
        is_decode,
    )))
}

/// Issue the `/server_info` request with bounded retry on transient errors
/// (network failures, 5xx). 4xx responses and JSON-parse errors are
/// non-retriable: the worker answered, just not with what we expect.
async fn fetch_with_retry(
    server_info_url: &str,
    worker_url: &str,
    client: &reqwest::Client,
) -> Result<ServerInfoResponse> {
    let mut last_err: Option<String> = None;
    let mut delay = FETCH_BACKOFF_BASE;
    for attempt in 1..=FETCH_MAX_ATTEMPTS {
        match client
            .get(server_info_url)
            .timeout(DEFAULT_TIMEOUT)
            .send()
            .await
        {
            Err(e) => {
                last_err = Some(format!("network error: {e}"));
                warn!(
                    worker_url = worker_url,
                    attempt,
                    error = %e,
                    "kv-events discovery: /server_info request failed; will retry"
                );
            }
            Ok(resp) if resp.status().is_server_error() => {
                last_err = Some(format!("server error: {}", resp.status()));
                warn!(
                    worker_url = worker_url,
                    attempt,
                    status = resp.status().as_u16(),
                    "kv-events discovery: /server_info returned 5xx; will retry"
                );
            }
            Ok(resp) if !resp.status().is_success() => {
                // 4xx — worker answered authoritatively, retrying won't help.
                return Err(anyhow!(
                    "/server_info returned {} (non-retriable)",
                    resp.status()
                ));
            }
            Ok(resp) => {
                return resp
                    .json::<ServerInfoResponse>()
                    .await
                    .map_err(|e| anyhow!("/server_info JSON parse failed: {e}"));
            }
        }
        if attempt < FETCH_MAX_ATTEMPTS {
            tokio::time::sleep(delay).await;
            delay *= 2;
        }
    }
    Err(anyhow!(
        "/server_info failed after {} attempts: {}",
        FETCH_MAX_ATTEMPTS,
        last_err.unwrap_or_else(|| "unknown".into()),
    ))
}

#[derive(Deserialize)]
struct ServerInfoResponse {
    #[serde(default)]
    kv_events: Option<KvEventsBlock>,
    /// Top-level `/server_info` field. EAGLE-family values
    /// (EAGLE / EAGLE3 / FROZEN_KV_MTP) mean the worker hashes KV blocks over
    /// token bigrams — see [`EventConfig::is_bigram`].
    #[serde(default)]
    speculative_algorithm: Option<String>,
    /// Hybrid (Mamba/linear-attention) models keep unigram KV keys even
    /// under EAGLE.
    #[serde(default)]
    uses_mamba_radix_cache: bool,
    /// PD role reported by SGLang (`"prefill"`, `"decode"`, `"null"`).
    #[serde(default)]
    disaggregation_mode: Option<String>,
}

/// Whether a worker's `/server_info` `speculative_algorithm` means it hashes KV
/// blocks over token bigrams. Recognizes the engine's `is_eagle()` set
/// (`EAGLE`, `EAGLE3`, `FROZEN_KV_MTP`, case-insensitive).
///
/// This is only the initial guess. Hybrid-SSM models (Mamba/KDA layers) keep
/// unigram keys even under EAGLE/MTP, so the index overrides it with the mode
/// observed in the worker's `BlockStored` events
/// ([`super::BlockSizeOracle::observe_bigram`]).
///
/// An *unrecognized* value that looks EAGLE-family (contains `EAGLE` or `MTP`)
/// is logged loudly and treated as non-bigram — it most likely means a new
/// EAGLE variant the router doesn't know yet, which would otherwise silently
/// zero out cache-aware routing (the exact failure this whole path fixes).
/// Recognized non-EAGLE algorithms (and the absent field) map to `false`
/// silently.
pub(crate) fn classify_bigram(speculative_algorithm: Option<&str>, worker_url: &str) -> bool {
    let Some(algo) = speculative_algorithm else {
        return false;
    };
    let upper = algo.to_ascii_uppercase();
    match upper.as_str() {
        "EAGLE" | "EAGLE3" | "FROZEN_KV_MTP" => true,
        _ => {
            if upper.contains("EAGLE") || upper.contains("MTP") {
                tracing::warn!(
                    worker_url = %worker_url,
                    speculative_algorithm = %algo,
                    "kv-events: unrecognized EAGLE-like speculative_algorithm; treating as \
                     non-bigram (unigram) hashing. If this is an EAGLE-family algorithm, \
                     cache-aware routing will silently never match — add it to classify_bigram",
                );
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::get, Json, Router};
    use serde_json::{json, Value};
    use std::sync::Arc;
    use tokio::net::TcpListener;
    use tokio::sync::oneshot;

    /// Spin up a tiny axum server that returns `body` on GET /server_info.
    /// Returns the base URL (`http://127.0.0.1:<port>`) and a shutdown handle.
    async fn spawn_fake_worker(body: Arc<Value>) -> (String, oneshot::Sender<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let body_clone = body.clone();
        let app = Router::new().route(
            "/server_info",
            get(move || {
                let body = body_clone.clone();
                async move { Json((*body).clone()) }
            }),
        );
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

    fn client() -> reqwest::Client {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(1))
            .build()
            .unwrap()
    }

    /// Happy path: worker advertises a ZMQ publisher; router substitutes
    /// `*` with the worker host.
    #[tokio::test]
    async fn fetch_returns_event_config_when_block_present() {
        let body = Arc::new(json!({
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "*",
                "endpoint_port_base": 5557,
                "topic": "kv",
                "load_endpoint_port_base": 5559,
                "load_topic": "load",
                "block_size": 64,
                "dp_size": 2,
            }
        }));
        let (url, _shutdown) = spawn_fake_worker(body).await;
        let got = fetch_event_config(&url, &client()).await.unwrap();
        assert_eq!(
            got,
            Some(EventConfig {
                host: "127.0.0.1".to_string(),
                port_base: 5557,
                topic: "kv".to_string(),
                load_port_base: Some(5559),
                load_topic: Some("load".to_string()),
                replay_port_base: None,
                snapshot_port_base: None,
                block_size: 64,
                dp_size: 2,
                is_bigram: false,
                rank_endpoints: None,
                dp_rank_hosts: Vec::new(),
            })
        );
    }

    /// EAGLE-family `speculative_algorithm` (and only those) must set
    /// `is_bigram`, so the router selects the bigram hasher and its query
    /// hashes match the worker's bigram-stored block hashes.
    #[tokio::test]
    async fn fetch_sets_is_bigram_for_eagle_family_only() {
        for (algo, expected) in [
            (Some("EAGLE"), true),
            (Some("EAGLE3"), true),
            (Some("FROZEN_KV_MTP"), true),
            (Some("eagle"), true), // case-insensitive
            (Some("NONE"), false),
            (Some("NEXTN"), false), // non-eagle speculative algorithm
            (None, false),          // no speculative decoding
        ] {
            let mut obj = json!({
                "kv_events": {
                    "publisher": "zmq",
                    "endpoint_host": "*",
                    "endpoint_port_base": 5557,
                    "topic": "",
                    "block_size": 64,
                    "dp_size": 1,
                }
            });
            if let Some(a) = algo {
                obj["speculative_algorithm"] = json!(a);
            }
            let (url, _shutdown) = spawn_fake_worker(Arc::new(obj)).await;
            let got = fetch_event_config(&url, &client()).await.unwrap().unwrap();
            assert_eq!(
                got.is_bigram, expected,
                "speculative_algorithm={algo:?} should map to is_bigram={expected}"
            );
        }
    }

    /// Worker reports a specific bind host (not wildcard): router must
    /// honour it instead of overwriting from the URL.
    #[tokio::test]
    async fn fetch_keeps_explicit_bind_host() {
        let body = Arc::new(json!({
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "10.1.2.3",
                "endpoint_port_base": 6000,
                "topic": "",
                "block_size": 128,
                "dp_size": 1,
            }
        }));
        let (url, _shutdown) = spawn_fake_worker(body).await;
        let got = fetch_event_config(&url, &client()).await.unwrap();
        assert_eq!(got.unwrap().host, "10.1.2.3");
    }

    /// Worker reachable but the `kv_events` field is null / missing:
    /// caller should fall back to its static config.
    #[tokio::test]
    async fn fetch_returns_none_when_block_null() {
        let body = Arc::new(json!({ "kv_events": null }));
        let (url, _shutdown) = spawn_fake_worker(body).await;
        let got = fetch_event_config(&url, &client()).await.unwrap();
        assert!(got.is_none());
    }

    /// Worker is reachable but its `/server_info` response doesn't even
    /// have a `kv_events` field (older SGLang).
    #[tokio::test]
    async fn fetch_returns_none_when_field_absent() {
        let body = Arc::new(json!({ "other_stuff": 1 }));
        let (url, _shutdown) = spawn_fake_worker(body).await;
        let got = fetch_event_config(&url, &client()).await.unwrap();
        assert!(got.is_none());
    }

    /// Connection-refused: no server at the URL. The retry loop exhausts
    /// every attempt and propagates `Err`. The caller (KvEventIndex) logs
    /// + skips the subscriber so a single flaky worker doesn't poison
    /// startup, but the failure remains distinguishable from "worker
    /// reachable but not publishing" (`Ok(None)`) so future re-discovery
    /// can retry.
    #[tokio::test]
    async fn fetch_returns_err_on_connection_failure() {
        let url = "http://127.0.0.1:1"; // port 1 is reserved / refused
        let got = fetch_event_config(url, &client_fast_retry()).await;
        assert!(got.is_err(), "expected Err on permanent connect refused");
    }

    /// HTTP client with a short timeout so the connection-failure tests don't
    /// pay the full 2s × FETCH_MAX_ATTEMPTS budget.
    fn client_fast_retry() -> reqwest::Client {
        reqwest::Client::builder()
            .timeout(Duration::from_millis(100))
            .build()
            .unwrap()
    }

    /// Invalid worker URL is the one case we propagate as Err — there's
    /// nothing to fall back to and the operator config is broken.
    #[tokio::test]
    async fn fetch_returns_err_on_invalid_url() {
        let got = fetch_event_config("not a url", &client()).await;
        assert!(got.is_err());
    }

    /// Multi-DP publisher contract: a worker reporting `dp_size = 8`
    /// produces an `EventConfig` with `dp_size = 8` and the base port
    /// preserved.  The subscriber is responsible for opening 8 SUB
    /// sockets at `port_base + 0..8`; discovery just carries the values.
    #[tokio::test]
    async fn fetch_handles_multi_dp_publisher_dp_size_eight() {
        let body = Arc::new(json!({
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "*",
                "endpoint_port_base": 5557,
                "topic": "kv",
                "block_size": 64,
                "dp_size": 8,
            }
        }));
        let (url, _shutdown) = spawn_fake_worker(body).await;
        let got = fetch_event_config(&url, &client()).await.unwrap().unwrap();
        assert_eq!(got.dp_size, 8);
        assert_eq!(got.port_base, 5557);
        // Verify the implicit port range fits in u16.
        let max_port = u32::from(got.port_base) + got.dp_size - 1;
        assert!(
            max_port <= u32::from(u16::MAX),
            "max per-rank port {max_port} must fit in u16",
        );
    }

    /// Documents the discovery-layer contract for ports near the u16 ceiling:
    /// discovery does NOT validate `port_base + dp_size` overflow. The
    /// subscriber MUST defend against `port_base + dp_rank > u16::MAX`
    /// when opening sockets.  Pinning this so that a future addition of
    /// validation at the discovery layer is a deliberate design change,
    /// not an accident.
    #[tokio::test]
    async fn fetch_accepts_high_port_base_near_u16_max() {
        let body = Arc::new(json!({
            "kv_events": {
                "publisher": "zmq",
                "endpoint_host": "*",
                // u16::MAX = 65535. With dp_size = 4, ranks 2 and 3 would
                // overflow.  Discovery still returns the EventConfig as-is.
                "endpoint_port_base": 65533,
                "topic": "kv",
                "block_size": 64,
                "dp_size": 4,
            }
        }));
        let (url, _shutdown) = spawn_fake_worker(body).await;
        let got = fetch_event_config(&url, &client()).await.unwrap().unwrap();
        assert_eq!(got.port_base, 65533);
        assert_eq!(got.dp_size, 4);
        let last_rank = u32::from(got.port_base) + got.dp_size - 1;
        assert!(
            last_rank > u32::from(u16::MAX),
            "test fixture must put the last rank's port past u16::MAX so subscriber-level overflow handling is exercised by its own tests",
        );
    }
}
