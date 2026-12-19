// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

pub mod image_meta;

use self::image_meta::ImageMetadata;
use crate::config::MmPrefetchConfig;
use crate::server::error::ApiError;
use crate::server::metrics::{
    MetricsRegistry, MmPrefetchAttempt, MmPrefetchAttemptResult, MmPrefetchCacheStats,
    MmPrefetchOutcome,
};
use crate::workers::{MediaUrlPolicy, Worker};
use base64::Engine as _;
use futures::StreamExt;
use parking_lot::Mutex;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const RETRY_BACKOFF_BASE: Duration = Duration::from_millis(100);
const RETRY_BACKOFF_CAP: Duration = Duration::from_secs(1);
const TCP_KEEPALIVE: Duration = Duration::from_secs(15);
const H2_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);
const H2_KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(10);
const POOL_IDLE_PER_HOST: usize = 64;
const POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(50);
const MAX_REDIRECTS: usize = 5;
const HOST_SHARE_OF_GLOBAL_SLOTS: usize = 4;
const POOLED: &str = "pooled";
const FRESH: &str = "fresh";

fn retry_backoff(n: u32) -> Duration {
    RETRY_BACKOFF_BASE
        .saturating_mul(1 << n.min(16))
        .min(RETRY_BACKOFF_CAP)
}

fn retry_backoff_total(retries: u32) -> Duration {
    (0..retries).map(retry_backoff).sum()
}

pub struct MmPrefetcher {
    cfg: MmPrefetchConfig,
    clients: Mutex<HashMap<MediaUrlPolicy, Arc<PolicyClients>>>,
    download_slots: Arc<Semaphore>,
    host_slots: HostSlots,
    cache: Mutex<MediaCache>,
    metrics: Arc<MetricsRegistry>,
}

impl std::fmt::Debug for MmPrefetcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmPrefetcher")
            .field("cfg", &self.cfg)
            .finish_non_exhaustive()
    }
}

struct PolicyClients {
    policy: Arc<MediaPolicy>,
    max_image_bytes: u64,
    cache_scope: String,
    pooled: reqwest::Client,
    fresh: reqwest::Client,
}

pub fn shared_media_url_policy(workers: &[Arc<Worker>]) -> Option<MediaUrlPolicy> {
    let (first, rest) = workers.split_first()?;
    let policy = first.media_url_policy()?;
    rest.iter()
        .all(|worker| worker.media_url_policy() == Some(policy))
        .then(|| policy.clone())
}

/// Shared effective `--mm-process-config` across all workers serving a model.
/// Returns `Some(cfg)` only when every worker reported the exact same config;
/// returns `None` when any worker has not reported it or workers disagree.
pub fn shared_mm_process_config(workers: &[Arc<Worker>]) -> Option<&Value> {
    let (first, rest) = workers.split_first()?;
    let cfg = first.mm_process_config()?;
    rest.iter()
        .all(|worker| worker.mm_process_config() == Some(cfg))
        .then_some(cfg)
}

#[derive(Debug)]
struct PrefetchedImage {
    data_url: Arc<str>,
    metadata: Option<ImageMetadata>,
}

#[derive(Debug, Default)]
pub struct PrefetchedMedia {
    by_url: HashMap<String, PrefetchedImage>,
}

impl PrefetchedMedia {
    pub fn apply(&self, value: &mut Value) -> usize {
        let mut rewritten = 0;
        for_each_image_url_mut(value, |url| {
            if let Some(image) = self.by_url.get(url.as_str()) {
                *url = image.data_url.to_string();
                rewritten += 1;
            }
        });
        rewritten
    }

    /// Look up cached `(width, height, sha256)` by the original HTTP URL.
    pub fn metadata_for(&self, url: &str) -> Option<ImageMetadata> {
        self.by_url.get(url).and_then(|image| image.metadata)
    }

    pub fn is_empty(&self) -> bool {
        self.by_url.is_empty()
    }
}

#[derive(Debug)]
struct Cause {
    client: String,
    detail: String,
}

impl Cause {
    fn new(client: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            client: client.into(),
            detail: detail.into(),
        }
    }

    fn shown(message: impl Into<String>) -> Self {
        let message = message.into();
        Self::new(message.clone(), message)
    }
}

#[derive(Debug)]
enum Failure {
    Retryable(Cause),
    Fatal(Cause),
    Blocked,
}

struct Wanted<'r> {
    key: String,
    url: reqwest::Url,
    shown: &'r str,
    references: u64,
}

struct Downloaded {
    bytes: Vec<u8>,
    content_type: Option<String>,
    cache_until: Option<Instant>,
}

/// Upper bound on raw http(s) `image_url` references scanned per request before
/// URL parsing or cache lookup, keeping `--mm-prefetch-max-images` focused on
/// distinct uncached downloads while preventing huge bodies from stalling
/// planning or the shared cache lock.
const MAX_IMAGE_REFERENCES_PER_REQUEST: usize = 4096;

impl MmPrefetcher {
    pub fn new(cfg: MmPrefetchConfig, metrics: Arc<MetricsRegistry>) -> anyhow::Result<Self> {
        let ladder = Duration::from_secs(cfg.timeout_secs)
            .saturating_mul(cfg.retries.saturating_add(1))
            .saturating_add(retry_backoff_total(cfg.retries));
        if Duration::from_secs(cfg.total_timeout_secs) < ladder {
            tracing::warn!(
                total_timeout_secs = cfg.total_timeout_secs,
                ladder_secs = ladder.as_secs_f64(),
                "--mm-prefetch-total-timeout-secs is shorter than timeout x (retries + 1); \
                 an image whose attempts all time out never reaches its last retries",
            );
        }
        let global = cfg.global_concurrency.max(1);
        build_client(&cfg, false, &Arc::new(MediaPolicy::default()), &metrics)?;
        Ok(Self {
            clients: Mutex::default(),
            cache: Mutex::new(MediaCache::new(
                cfg.cache_bytes,
                Duration::from_secs(cfg.cache_ttl_secs),
            )),
            download_slots: Arc::new(Semaphore::new(global)),
            host_slots: HostSlots::new((global / HOST_SHARE_OF_GLOBAL_SLOTS).max(1)),
            cfg,
            metrics,
        })
    }

    fn clients_for(&self, policy: &MediaUrlPolicy) -> Option<Arc<PolicyClients>> {
        if let Some(clients) = self.clients.lock().get(policy) {
            return Some(Arc::clone(clients));
        }
        let max_image_bytes = policy
            .max_file_bytes
            .map_or(self.cfg.max_image_bytes, |engine| {
                engine.min(self.cfg.max_image_bytes)
            });
        let built = MediaPolicy::new(&policy.allowed_domains, policy.allow_private).and_then(
            |media_policy| {
                let media_policy = Arc::new(media_policy);
                Ok(PolicyClients {
                    pooled: build_client(&self.cfg, true, &media_policy, &self.metrics)?,
                    fresh: build_client(&self.cfg, false, &media_policy, &self.metrics)?,
                    cache_scope: format!("{}|{max_image_bytes}", media_policy.fingerprint()),
                    max_image_bytes,
                    policy: media_policy,
                })
            },
        );
        match built {
            Ok(clients) => Some(Arc::clone(
                self.clients
                    .lock()
                    .entry(policy.clone())
                    .or_insert_with(|| Arc::new(clients)),
            )),
            Err(error) => {
                tracing::warn!(?policy, %error, "engine media URL policy unusable; not prefetching");
                None
            }
        }
    }

    fn publish_cache(&self, cache: &MediaCache) {
        self.metrics.set_mm_prefetch_cache(cache.stats());
    }

    pub async fn prefetch(
        &self,
        request: &Value,
        model: &str,
        policy: &MediaUrlPolicy,
    ) -> Result<Option<PrefetchedMedia>, ApiError> {
        let max_refs = self.cfg.max_images.max(MAX_IMAGE_REFERENCES_PER_REQUEST);
        let urls = collect_http_image_urls(request, max_refs);
        if urls.is_empty() {
            return Ok(None);
        }
        if urls.len() > max_refs {
            return Err(self.fail_request(format!(
                "the request references more than {max_refs} http(s) images"
            )));
        }
        let Some(clients) = self.clients_for(policy) else {
            return Ok(None);
        };
        let started = Instant::now();
        let budget = Duration::from_secs(self.cfg.total_timeout_secs);
        let result = match tokio::time::timeout(budget, self.prefetch_urls(&clients, &urls)).await {
            Ok(result) => result,
            Err(_) => Err(self.fail_request(format!(
                "the request's images did not load within {} s",
                self.cfg.total_timeout_secs
            ))),
        };
        self.metrics
            .observe_mm_prefetch_duration(model, started.elapsed().as_secs_f64());
        result
    }

    async fn prefetch_urls(
        &self,
        clients: &PolicyClients,
        urls: &[&str],
    ) -> Result<Option<PrefetchedMedia>, ApiError> {
        let (wanted, by_raw) = crate::off_worker::run(|| self.plan(clients, urls))?;
        let mut resolved: Vec<Option<(Arc<str>, Option<ImageMetadata>)>> = vec![None; wanted.len()];
        let mut total_bytes: u64 = 0;
        let mut to_fetch: Vec<usize> = Vec::new();
        {
            let now = Instant::now();
            let mut cache = self.cache.lock();
            for (i, image) in wanted.iter().enumerate() {
                match cache.get(&image.key, now) {
                    Some((data_url, raw_len, metadata)) => {
                        self.metrics.record_mm_prefetch(MmPrefetchOutcome::CacheHit);
                        total_bytes += raw_len * image.references;
                        resolved[i] = Some((data_url, metadata));
                    }
                    None => to_fetch.push(i),
                }
            }
            self.publish_cache(&cache);
        }
        if to_fetch.len() > self.cfg.max_images {
            return Err(self.fail_request(format!(
                "the request needs more than {} image downloads",
                self.cfg.max_images
            )));
        }
        self.check_request_bytes(total_bytes)?;

        let jobs: Vec<(usize, reqwest::Url)> = to_fetch
            .iter()
            .map(|&i| (i, wanted[i].url.clone()))
            .collect();
        let mut downloads = futures::stream::iter(jobs)
            .map(|(i, url)| async move { (i, self.fetch_with_retries(clients, &url).await) })
            .buffer_unordered(self.cfg.concurrency.max(1));
        while let Some((i, outcome)) = downloads.next().await {
            let image = &wanted[i];
            let fetched = match outcome {
                Ok(fetched) => fetched,
                Err(Failure::Blocked) => return Err(self.blocked(image.shown)),
                Err(Failure::Fatal(cause) | Failure::Retryable(cause)) => {
                    return Err(self.fail(image.shown, &cause))
                }
            };
            let raw_len = fetched.bytes.len() as u64;
            self.metrics.add_mm_prefetch_bytes(raw_len);
            total_bytes += raw_len * image.references;
            self.check_request_bytes(total_bytes)?;
            let (data_url, metadata): (Arc<str>, Option<ImageMetadata>) =
                crate::off_worker::run(|| {
                    let meta = image_meta::parse_image_metadata(&fetched.bytes);
                    let data_url: Arc<str> = media_data_url(image.shown, &fetched).into();
                    (data_url, meta)
                });
            {
                let mut cache = self.cache.lock();
                if let Some(cache_until) = fetched.cache_until {
                    let now = Instant::now();
                    let entry = (Arc::clone(&data_url), raw_len, metadata);
                    cache.insert(
                        &image.key,
                        entry,
                        now,
                        cache_until.saturating_duration_since(now),
                    );
                }
                self.publish_cache(&cache);
            }
            self.metrics.record_mm_prefetch(MmPrefetchOutcome::Ok);
            resolved[i] = Some((data_url, metadata));
        }
        drop(downloads);

        let mut media = PrefetchedMedia::default();
        for (raw, i) in by_raw {
            if let Some((data_url, metadata)) = &resolved[i] {
                media.by_url.insert(
                    raw.to_owned(),
                    PrefetchedImage {
                        data_url: Arc::clone(data_url),
                        metadata: *metadata,
                    },
                );
            }
        }
        Ok((!media.is_empty()).then_some(media))
    }

    #[allow(clippy::type_complexity)]
    fn plan<'r>(
        &self,
        clients: &PolicyClients,
        urls: &[&'r str],
    ) -> Result<(Vec<Wanted<'r>>, HashMap<&'r str, usize>), ApiError> {
        let mut wanted: Vec<Wanted<'r>> = Vec::new();
        let mut by_raw: HashMap<&'r str, usize> = HashMap::new();
        let mut by_key: HashMap<String, usize> = HashMap::new();
        for &raw in urls {
            let i = match by_raw.get(raw) {
                Some(&i) => i,
                None => {
                    let Some(url) = reqwest::Url::parse(raw)
                        .ok()
                        .filter(|url| clients.policy.permitted_host(url).is_some())
                    else {
                        return Err(self.blocked(raw));
                    };
                    let key = format!("{}\n{}", clients.cache_scope, cache_key(&url));
                    let i = *by_key.entry(key.clone()).or_insert_with(|| {
                        wanted.push(Wanted {
                            key,
                            url,
                            shown: raw,
                            references: 0,
                        });
                        wanted.len() - 1
                    });
                    by_raw.insert(raw, i);
                    i
                }
            };
            wanted[i].references += 1;
        }
        Ok((wanted, by_raw))
    }

    fn check_request_bytes(&self, total: u64) -> Result<(), ApiError> {
        if total > self.cfg.max_request_bytes {
            return Err(self.fail_request(format!(
                "the request's images total more than the {}-byte per-request limit",
                self.cfg.max_request_bytes
            )));
        }
        Ok(())
    }

    fn fail(&self, url: &str, cause: &Cause) -> ApiError {
        let shown = strip_url_query(url);
        tracing::warn!(url = %shown, cause = %cause.detail, "mm prefetch failed; rejecting the request");
        self.metrics.record_mm_prefetch(MmPrefetchOutcome::Failed);
        ApiError::MediaLoadFailed(format!("Could not load media {shown}: {}", cause.client))
    }

    fn blocked(&self, url: &str) -> ApiError {
        let shown = strip_url_query(url);
        tracing::warn!(url = %shown, "mm prefetch: target not allowed; rejecting the request");
        self.metrics.record_mm_prefetch(MmPrefetchOutcome::Blocked);
        ApiError::MediaLoadFailed(format!("Could not load media {shown}: URL not allowed"))
    }

    fn fail_request(&self, message: String) -> ApiError {
        tracing::warn!(cause = %message, "mm prefetch failed; rejecting the request");
        self.metrics.record_mm_prefetch(MmPrefetchOutcome::Failed);
        ApiError::MediaLoadFailed(format!("Could not load media: {message}"))
    }

    async fn fetch_with_retries(
        &self,
        clients: &PolicyClients,
        url: &reqwest::Url,
    ) -> Result<Downloaded, Failure> {
        let attempts = self.cfg.retries.saturating_add(1);
        let mut last = Cause::new("", "");
        for attempt in 0..attempts {
            let (client, label) = if attempt == 0 {
                (&clients.pooled, MmPrefetchAttempt::First)
            } else {
                (&clients.fresh, MmPrefetchAttempt::Retry)
            };
            let outcome = {
                let started = Instant::now();
                let outcome = self.fetch_once(clients, client, url).await;
                let result = match &outcome {
                    Ok(_) => MmPrefetchAttemptResult::Ok,
                    Err(Failure::Retryable(_)) => MmPrefetchAttemptResult::Retryable,
                    Err(Failure::Fatal(_) | Failure::Blocked) => MmPrefetchAttemptResult::Fatal,
                };
                self.metrics.observe_mm_prefetch_attempt(
                    label,
                    result,
                    started.elapsed().as_secs_f64(),
                );
                outcome
            };
            match outcome {
                Ok(downloaded) => return Ok(downloaded),
                Err(failure @ (Failure::Blocked | Failure::Fatal(_))) => return Err(failure),
                Err(Failure::Retryable(cause)) => {
                    tracing::debug!(
                        url = %strip_url_query(url.as_str()),
                        attempt = attempt + 1,
                        attempts,
                        cause = %cause.detail,
                        "mm prefetch attempt failed",
                    );
                    last = cause;
                    if attempt + 1 < attempts {
                        tokio::time::sleep(retry_backoff(attempt)).await;
                    }
                }
            }
        }
        Err(Failure::Fatal(Cause::new(
            format!("{} (after {attempts} attempts)", last.client),
            format!("{} (after {attempts} attempts)", last.detail),
        )))
    }

    async fn fetch_once(
        &self,
        clients: &PolicyClients,
        client: &reqwest::Client,
        url: &reqwest::Url,
    ) -> Result<Downloaded, Failure> {
        let ttl = Duration::from_secs(self.cfg.cache_ttl_secs);
        let mut url = url.clone();
        let mut deadline: Option<Instant> = None;
        let mut chain_cache_until = Some(Instant::now() + ttl);
        for _ in 0..=MAX_REDIRECTS {
            let host = clients
                .policy
                .permitted_host(&url)
                .ok_or(Failure::Blocked)?;
            let slots = async {
                let host_slot = self.host_slots.acquire(&host).await;
                let slot = Arc::clone(&self.download_slots)
                    .acquire_owned()
                    .await
                    .expect("the download semaphore is never closed");
                (host_slot, slot)
            };
            let _slots = match deadline {
                Some(deadline) => tokio::time::timeout_at(deadline.into(), slots)
                    .await
                    .map_err(|_| Failure::Retryable(Cause::shown("timed out")))?,
                None => slots.await,
            };
            let deadline = *deadline
                .get_or_insert_with(|| Instant::now() + Duration::from_secs(self.cfg.timeout_secs));
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Failure::Retryable(Cause::shown("timed out")));
            }
            let resp = client
                .get(url.clone())
                .header(reqwest::header::ACCEPT_ENCODING, "identity")
                .timeout(remaining)
                .send()
                .await
                .map_err(classify)?;
            match redirect_target(&resp, &url) {
                Some(Ok(next)) => {
                    let hop = cache_lifetime(resp.headers(), ttl)
                        .map(|lifetime| Instant::now() + lifetime);
                    chain_cache_until = earlier(chain_cache_until, hop);
                    url = next;
                }
                Some(Err(cause)) => return Err(Failure::Fatal(cause)),
                None => {
                    let mut downloaded = self.read_body(resp, clients.max_image_bytes).await?;
                    downloaded.cache_until = earlier(downloaded.cache_until, chain_cache_until);
                    return Ok(downloaded);
                }
            }
        }
        Err(Failure::Fatal(Cause::shown("too many redirects")))
    }

    async fn read_body(&self, resp: reqwest::Response, max: u64) -> Result<Downloaded, Failure> {
        let status = resp.status();
        if !status.is_success() {
            let cause = Cause::shown(format!("HTTP {status}"));
            let transient = status.is_server_error()
                || status == reqwest::StatusCode::REQUEST_TIMEOUT
                || status == reqwest::StatusCode::TOO_MANY_REQUESTS;
            return Err(if transient {
                Failure::Retryable(cause)
            } else {
                Failure::Fatal(cause)
            });
        }
        if let Some(len) = resp.content_length().filter(|&len| len > max) {
            return Err(Failure::Fatal(Cause::shown(too_large(len, max))));
        }
        let headers = resp.headers();
        let header = |name| {
            headers
                .get(name)
                .and_then(|v: &reqwest::header::HeaderValue| v.to_str().ok())
                .map(str::to_owned)
        };
        let content_type = header(reqwest::header::CONTENT_TYPE);
        let content_encoding = header(reqwest::header::CONTENT_ENCODING);
        let cache_until = cache_lifetime(headers, Duration::from_secs(self.cfg.cache_ttl_secs))
            .map(|lifetime| Instant::now() + lifetime);
        let capacity = resp.content_length().unwrap_or(0).min(max) as usize;
        let mut bytes = Vec::with_capacity(capacity);
        let mut body = resp.bytes_stream();
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(classify)?;
            let len = (bytes.len() + chunk.len()) as u64;
            if len > max {
                return Err(Failure::Fatal(Cause::shown(too_large(len, max))));
            }
            bytes.extend_from_slice(&chunk);
        }
        let bytes = match content_encoding {
            Some(encoding) => crate::off_worker::run(|| decode_content(&encoding, bytes, max))?,
            None => bytes,
        };
        Ok(Downloaded {
            bytes,
            content_type,
            cache_until,
        })
    }
}

fn earlier(a: Option<Instant>, b: Option<Instant>) -> Option<Instant> {
    Some(a?.min(b?))
}

fn redirect_target(
    resp: &reqwest::Response,
    url: &reqwest::Url,
) -> Option<Result<reqwest::Url, Cause>> {
    if !matches!(resp.status().as_u16(), 301 | 302 | 303 | 307 | 308) {
        return None;
    }
    let location = resp.headers().get(reqwest::header::LOCATION)?;
    Some(
        location
            .to_str()
            .ok()
            .and_then(|location| url.join(location).ok())
            .ok_or_else(|| Cause::shown("invalid redirect")),
    )
}

fn decode_content(encoding: &str, bytes: Vec<u8>, max: u64) -> Result<Vec<u8>, Failure> {
    let mut bytes = bytes;
    for coding in encoding.rsplit(',').map(|c| c.trim().to_ascii_lowercase()) {
        bytes = match coding.as_str() {
            "" | "identity" => bytes,
            "gzip" | "x-gzip" => inflate(flate2::read::MultiGzDecoder::new(&bytes[..]), max)?,
            "deflate" => inflate(flate2::read::ZlibDecoder::new(&bytes[..]), max)
                .or_else(|_| inflate(flate2::read::DeflateDecoder::new(&bytes[..]), max))?,
            other => {
                return Err(Failure::Fatal(Cause::shown(format!(
                    "unsupported content encoding {other}"
                ))))
            }
        };
    }
    Ok(bytes)
}

fn inflate(reader: impl Read, max: u64) -> Result<Vec<u8>, Failure> {
    let mut out = Vec::new();
    reader
        .take(max.saturating_add(1))
        .read_to_end(&mut out)
        .map_err(|e| Failure::Fatal(Cause::new("invalid compressed response", e.to_string())))?;
    let len = out.len() as u64;
    if len > max {
        return Err(Failure::Fatal(Cause::shown(too_large(len, max))));
    }
    Ok(out)
}

fn cache_lifetime(headers: &reqwest::header::HeaderMap, ttl: Duration) -> Option<Duration> {
    let directives: Vec<String> = headers
        .get_all(reqwest::header::CACHE_CONTROL)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .map(|d| d.trim().to_ascii_lowercase())
        .filter(|d| !d.is_empty())
        .collect();
    if directives.is_empty() {
        let pragma_no_cache = headers
            .get_all(reqwest::header::PRAGMA)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .any(|v| v.to_ascii_lowercase().contains("no-cache"));
        return (!pragma_no_cache).then_some(ttl);
    }
    let seconds = |name: &str| {
        directives.iter().find_map(|d| {
            let (key, value) = d.split_once('=')?;
            (key.trim() == name).then(|| value.trim().trim_matches('"').parse::<u64>().ok())?
        })
    };
    let refused = directives.iter().any(|d| {
        let name = d.split('=').next().unwrap_or("").trim();
        matches!(name, "no-store" | "no-cache" | "private")
    });
    if refused {
        return None;
    }
    let Some(max_age) = seconds("s-maxage").or_else(|| seconds("max-age")) else {
        return Some(ttl);
    };
    let age = headers
        .get(reqwest::header::AGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let fresh = Duration::from_secs(max_age.saturating_sub(age)).min(ttl);
    (!fresh.is_zero()).then_some(fresh)
}

fn cache_key(url: &reqwest::Url) -> String {
    let mut key = url.clone();
    key.set_fragment(None);
    key.into()
}

struct HostSlots {
    per_host: usize,
    hosts: Mutex<HostSemaphores>,
}

struct HostSemaphores {
    by_host: HashMap<String, Arc<Semaphore>>,
    sweep_at: usize,
}

const HOST_SWEEP_FLOOR: usize = 64;

impl HostSlots {
    fn new(per_host: usize) -> Self {
        Self {
            per_host,
            hosts: Mutex::new(HostSemaphores {
                by_host: HashMap::new(),
                sweep_at: HOST_SWEEP_FLOOR,
            }),
        }
    }

    async fn acquire(&self, host: &str) -> OwnedSemaphorePermit {
        let semaphore = {
            let mut hosts = self.hosts.lock();
            if hosts.by_host.len() >= hosts.sweep_at {
                hosts
                    .by_host
                    .retain(|_, semaphore| Arc::strong_count(semaphore) > 1);
                hosts.sweep_at = (hosts.by_host.len() * 2).max(HOST_SWEEP_FLOOR);
            }
            Arc::clone(
                hosts
                    .by_host
                    .entry(host.to_owned())
                    .or_insert_with(|| Arc::new(Semaphore::new(self.per_host))),
            )
        };
        semaphore
            .acquire_owned()
            .await
            .expect("a host semaphore is never closed")
    }
}

#[derive(Debug, Default)]
struct MediaPolicy {
    domains: HashSet<String>,
    allow_private: bool,
}

impl MediaPolicy {
    fn new(domains: &[String], allow_private: bool) -> anyhow::Result<Self> {
        let domains = domains
            .iter()
            .map(|domain| normalize_media_domain(domain).map_err(anyhow::Error::msg))
            .collect::<anyhow::Result<_>>()?;
        Ok(Self {
            domains,
            allow_private,
        })
    }

    fn fingerprint(&self) -> String {
        let mut domains: Vec<&str> = self.domains.iter().map(String::as_str).collect();
        domains.sort_unstable();
        format!("{}|{}", self.allow_private, domains.join(","))
    }

    fn exempt(&self, host: &str) -> bool {
        self.allow_private || self.domains.contains(host)
    }

    fn permitted_host(&self, url: &reqwest::Url) -> Option<String> {
        if !matches!(url.scheme(), "http" | "https") {
            return None;
        }
        let host = url_host(url)?;
        if !self.domains.is_empty() && !self.domains.contains(&host) {
            return None;
        }
        let literal = match url.host()? {
            url::Host::Domain(_) => None,
            url::Host::Ipv4(ip) => Some(IpAddr::V4(ip)),
            url::Host::Ipv6(ip) => Some(IpAddr::V6(ip)),
        };
        if let Some(ip) = literal {
            if !self.exempt(&host) && !is_public(ip) {
                return None;
            }
        }
        Some(host)
    }

    fn approved(
        &self,
        host: &str,
        addrs: Vec<SocketAddr>,
    ) -> Result<Vec<SocketAddr>, BlockedTarget> {
        if addrs.is_empty() {
            return Err(BlockedTarget);
        }
        if !self.exempt(host) && addrs.iter().any(|addr| !is_public(addr.ip())) {
            return Err(BlockedTarget);
        }
        Ok(addrs)
    }
}

fn url_host(url: &reqwest::Url) -> Option<String> {
    Some(match url.host()? {
        url::Host::Domain(domain) => domain.trim_end_matches('.').to_ascii_lowercase(),
        url::Host::Ipv4(ip) => ip.to_string(),
        url::Host::Ipv6(ip) => ip.to_string(),
    })
}

fn normalize_media_domain(domain: &str) -> Result<String, String> {
    let domain = domain.trim().trim_end_matches('.');
    if domain.is_empty() {
        return Err("allowed media domains cannot be empty".into());
    }
    if domain.contains("://") || domain.contains(['/', '?', '#', '@']) {
        return Err(format!(
            "invalid allowed media domain {domain:?}: provide a host name only"
        ));
    }
    let bare = domain
        .strip_prefix('[')
        .and_then(|d| d.strip_suffix(']'))
        .unwrap_or(domain);
    if let Ok(ip) = bare.parse::<IpAddr>() {
        return Ok(ip.to_string());
    }
    if bare.contains(':') {
        return Err(format!(
            "invalid allowed media domain {domain:?}: ports are not supported"
        ));
    }
    match url::Host::parse(bare) {
        Ok(url::Host::Domain(name)) => Ok(name.to_ascii_lowercase()),
        Ok(url::Host::Ipv4(ip)) => Ok(ip.to_string()),
        Ok(url::Host::Ipv6(ip)) => Ok(ip.to_string()),
        Err(_) => Err(format!("invalid allowed media domain {domain:?}")),
    }
}

#[derive(Debug)]
struct BlockedTarget;

impl std::fmt::Display for BlockedTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("target not allowed for multimodal prefetch")
    }
}

impl std::error::Error for BlockedTarget {}

struct PolicyResolver {
    policy: Arc<MediaPolicy>,
}

impl reqwest::dns::Resolve for PolicyResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().trim_end_matches('.').to_ascii_lowercase();
        let policy = Arc::clone(&self.policy);
        Box::pin(async move {
            let addrs: Vec<SocketAddr> =
                tokio::net::lookup_host((host.as_str(), 0)).await?.collect();
            let approved = policy.approved(&host, addrs)?;
            Ok(Box::new(approved.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

struct MediaNetworks {
    exceptions: Vec<ipnet::IpNet>,
    excluded: Vec<ipnet::IpNet>,
    unicast: Vec<ipnet::IpNet>,
}

const MEDIA_NETWORK_EXCEPTIONS: &[&str] = &[
    "192.0.0.9/32",
    "192.0.0.10/32",
    "2001:1::1/128",
    "2001:1::2/128",
    "2001:3::/32",
    "2001:4:112::/48",
    "2001:20::/28",
    "2001:30::/28",
];

const MEDIA_NETWORK_EXCLUDED: &[&str] = &[
    "0.0.0.0/8",
    "10.0.0.0/8",
    "100.64.0.0/10",
    "127.0.0.0/8",
    "169.254.0.0/16",
    "172.16.0.0/12",
    "192.0.0.0/24",
    "192.0.2.0/24",
    "192.88.99.0/24",
    "192.168.0.0/16",
    "198.18.0.0/15",
    "198.51.100.0/24",
    "203.0.113.0/24",
    "224.0.0.0/4",
    "240.0.0.0/4",
    "2001::/23",
    "2001:db8::/32",
    "2002::/16",
    "3fff::/20",
];

const MEDIA_NETWORK_UNICAST: &[&str] = &["0.0.0.0/0", "2000::/3"];

fn is_public(ip: IpAddr) -> bool {
    static NETWORKS: std::sync::LazyLock<MediaNetworks> = std::sync::LazyLock::new(|| {
        let parse = |nets: &[&str]| {
            nets.iter()
                .map(|net| net.parse().expect("valid media network"))
                .collect()
        };
        MediaNetworks {
            exceptions: parse(MEDIA_NETWORK_EXCEPTIONS),
            excluded: parse(MEDIA_NETWORK_EXCLUDED),
            unicast: parse(MEDIA_NETWORK_UNICAST),
        }
    });
    let ip = ip.to_canonical();
    let matches = |nets: &[ipnet::IpNet]| nets.iter().any(|net| net.contains(&ip));
    matches(&NETWORKS.exceptions) || (matches(&NETWORKS.unicast) && !matches(&NETWORKS.excluded))
}

fn build_client(
    cfg: &MmPrefetchConfig,
    pooled: bool,
    policy: &Arc<MediaPolicy>,
    metrics: &Arc<MetricsRegistry>,
) -> reqwest::Result<reqwest::Client> {
    let builder = reqwest::Client::builder()
        .timeout(Duration::from_secs(cfg.timeout_secs))
        .tcp_nodelay(true)
        .tcp_keepalive(TCP_KEEPALIVE)
        .no_proxy()
        .dns_resolver(Arc::new(PolicyResolver {
            policy: Arc::clone(policy),
        }))
        .redirect(reqwest::redirect::Policy::none())
        .connector_layer(DialCounterLayer {
            metrics: Arc::clone(metrics),
            client: if pooled { POOLED } else { FRESH },
        });
    let builder = if pooled {
        builder
            .pool_max_idle_per_host(POOL_IDLE_PER_HOST)
            .pool_idle_timeout(POOL_IDLE_TIMEOUT)
            .http2_adaptive_window(true)
            .http2_keep_alive_interval(H2_KEEPALIVE_INTERVAL)
            .http2_keep_alive_timeout(H2_KEEPALIVE_TIMEOUT)
            .http2_keep_alive_while_idle(true)
    } else {
        builder.pool_max_idle_per_host(0)
    };
    builder.build()
}

#[derive(Clone)]
struct DialCounterLayer {
    metrics: Arc<MetricsRegistry>,
    client: &'static str,
}

impl<S> tower::Layer<S> for DialCounterLayer {
    type Service = DialCounter<S>;

    fn layer(&self, inner: S) -> Self::Service {
        DialCounter {
            inner,
            metrics: Arc::clone(&self.metrics),
            client: self.client,
        }
    }
}

#[derive(Clone)]
struct DialCounter<S> {
    inner: S,
    metrics: Arc<MetricsRegistry>,
    client: &'static str,
}

impl<S, R> tower::Service<R> for DialCounter<S>
where
    S: tower::Service<R>,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = S::Future;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, req: R) -> Self::Future {
        self.metrics.record_mm_prefetch_dial(self.client);
        self.inner.call(req)
    }
}

fn too_large(len: u64, max: u64) -> String {
    format!("image is at least {len} bytes, over the {max}-byte limit")
}

fn classify(e: reqwest::Error) -> Failure {
    let e = e.without_url();
    let mut detail = String::new();
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(&e);
    let mut blocked = false;
    while let Some(err) = source {
        blocked |= err.downcast_ref::<BlockedTarget>().is_some();
        if !detail.is_empty() {
            detail.push_str(": ");
        }
        detail.push_str(&err.to_string());
        source = err.source();
    }
    if blocked {
        return Failure::Blocked;
    }
    let class = if e.is_timeout() {
        "timed out"
    } else if e.is_connect() {
        "connection failed"
    } else if e.is_body() || e.is_decode() {
        "incomplete response body"
    } else {
        "request failed"
    };
    Failure::Retryable(Cause::new(class, detail))
}

fn media_data_url(shown: &str, fetched: &Downloaded) -> String {
    let mime = image_mime(fetched.content_type.as_deref(), &fetched.bytes).unwrap_or_else(|| {
        tracing::debug!(
            url = %strip_url_query(shown),
            content_type = ?fetched.content_type,
            "mm prefetch: response is not a recognisable image; inlining it as octet-stream",
        );
        "application/octet-stream".to_owned()
    });
    data_url(&mime, &fetched.bytes)
}

fn data_url(mime: &str, bytes: &[u8]) -> String {
    let prefix = format!("data:{mime};base64,");
    let mut out = String::with_capacity(prefix.len() + bytes.len().div_ceil(3) * 4);
    out.push_str(&prefix);
    base64::engine::general_purpose::STANDARD.encode_string(bytes, &mut out);
    out
}

fn image_mime(content_type: Option<&str>, bytes: &[u8]) -> Option<String> {
    if let Some(ct) = content_type {
        let essence = ct
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if let Some(subtype) = essence.strip_prefix("image/") {
            let token = |c: char| c.is_ascii_alphanumeric() || "+-.".contains(c);
            if !subtype.is_empty() && subtype.chars().all(token) {
                return Some(essence);
            }
        }
    }
    sniff_image(bytes).map(str::to_owned)
}

fn sniff_image(b: &[u8]) -> Option<&'static str> {
    if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if b.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn is_http(url: &str) -> bool {
    ["http://", "https://"].iter().any(|scheme| {
        url.get(..scheme.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(scheme))
    })
}

pub(crate) fn strip_url_query(reference: &str) -> &str {
    if !is_http(reference) {
        return reference;
    }
    match reference.find(['?', '#']) {
        Some(end) => &reference[..end],
        None => reference,
    }
}

fn image_url_parts(request: &Value) -> impl Iterator<Item = &Value> {
    request
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|message| message.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|part| part.get("type").and_then(Value::as_str) == Some("image_url"))
}

#[cfg(test)]
pub(crate) fn http_image_urls(request: &Value) -> Vec<&str> {
    collect_http_image_urls(request, usize::MAX)
}

fn collect_http_image_urls(request: &Value, max_refs: usize) -> Vec<&str> {
    image_url_parts(request)
        .filter_map(|part| match part.get("image_url") {
            Some(Value::String(s)) => Some(s.as_str()),
            Some(Value::Object(o)) => o.get("url").and_then(Value::as_str),
            _ => None,
        })
        .filter(|url| is_http(url))
        .take(max_refs.saturating_add(1))
        .collect()
}

fn for_each_image_url_mut(request: &mut Value, mut f: impl FnMut(&mut String)) {
    let Some(messages) = request.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for message in messages {
        let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for part in parts {
            if part.get("type").and_then(Value::as_str) != Some("image_url") {
                continue;
            }
            match part.get_mut("image_url") {
                Some(Value::String(s)) => f(s),
                Some(Value::Object(o)) => {
                    if let Some(Value::String(s)) = o.get_mut("url") {
                        f(s)
                    }
                }
                _ => {}
            }
        }
    }
}

pub(crate) fn may_carry_http_image(body: &[u8]) -> bool {
    let mut scheme_separator = false;
    for at in memchr::memchr2_iter(b':', b'\\', body) {
        let rest = &body[at + 1..];
        if body[at] == b':' {
            if !scheme_separator && (rest.starts_with(b"/") || rest.starts_with(br"\/")) {
                scheme_separator = true;
                if memchr::memmem::find(body, b"image_url").is_some() {
                    return true;
                }
            }
        } else if escapes_a_marker_char(rest) {
            return true;
        }
    }
    false
}

fn escapes_a_marker_char(after_backslash: &[u8]) -> bool {
    let Some(hex) = after_backslash.strip_prefix(b"u00") else {
        return false;
    };
    hex.get(..2)
        .and_then(|h| std::str::from_utf8(h).ok())
        .and_then(|h| u8::from_str_radix(h, 16).ok())
        .is_some_and(|c| b"image_url:/".contains(&c))
}

#[derive(Debug)]
struct MediaCache {
    capacity: u64,
    ttl: Duration,
    used: u64,
    tick: u64,
    entries: HashMap<String, CacheEntry>,
    lru: BTreeMap<u64, String>,
    evicted_capacity: u64,
    evicted_expired: u64,
}

#[derive(Debug)]
struct CacheEntry {
    data_url: Arc<str>,
    raw_len: u64,
    metadata: Option<ImageMetadata>,
    expires: Instant,
    tick: u64,
}

impl CacheEntry {
    fn cost(&self, key: &str) -> u64 {
        (self.data_url.len() + key.len()) as u64
    }
}

impl MediaCache {
    fn new(capacity: u64, ttl: Duration) -> Self {
        Self {
            capacity,
            ttl,
            used: 0,
            tick: 0,
            entries: HashMap::new(),
            lru: BTreeMap::new(),
            evicted_capacity: 0,
            evicted_expired: 0,
        }
    }

    fn stats(&self) -> MmPrefetchCacheStats {
        MmPrefetchCacheStats {
            bytes: self.used,
            entries: self.entries.len() as u64,
            evicted_capacity: self.evicted_capacity,
            evicted_expired: self.evicted_expired,
        }
    }

    fn expired(&self, entry: &CacheEntry, now: Instant) -> bool {
        now >= entry.expires
    }

    fn enabled(&self) -> bool {
        self.capacity > 0 && !self.ttl.is_zero()
    }

    fn get(&mut self, key: &str, now: Instant) -> Option<(Arc<str>, u64, Option<ImageMetadata>)> {
        let entry = self.entries.get(key)?;
        if self.expired(entry, now) {
            self.remove(key);
            self.evicted_expired += 1;
            return None;
        }
        self.tick += 1;
        let tick = self.tick;
        let entry = self.entries.get_mut(key).expect("checked above");
        self.lru.remove(&entry.tick);
        entry.tick = tick;
        self.lru.insert(tick, key.to_owned());
        Some((Arc::clone(&entry.data_url), entry.raw_len, entry.metadata))
    }

    fn insert(
        &mut self,
        key: &str,
        (data_url, raw_len, metadata): (Arc<str>, u64, Option<ImageMetadata>),
        now: Instant,
        lifetime: Duration,
    ) {
        let lifetime = lifetime.min(self.ttl);
        if !self.enabled() || lifetime.is_zero() {
            return;
        }
        self.remove(key);
        self.tick += 1;
        let entry = CacheEntry {
            data_url,
            raw_len,
            metadata,
            expires: now + lifetime,
            tick: self.tick,
        };
        let cost = entry.cost(key);
        if cost > self.capacity {
            return;
        }
        while let Some((_, oldest)) = self.lru.first_key_value() {
            if !self
                .entries
                .get(oldest)
                .is_some_and(|e| self.expired(e, now))
            {
                break;
            }
            let oldest = oldest.clone();
            self.remove(&oldest);
            self.evicted_expired += 1;
        }
        while self.used + cost > self.capacity {
            let Some((_, oldest)) = self.lru.pop_first() else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest) {
                self.used -= evicted.cost(&oldest);
                self.evicted_capacity += 1;
            }
        }
        self.used += cost;
        self.lru.insert(entry.tick, key.to_owned());
        self.entries.insert(key.to_owned(), entry);
    }

    fn remove(&mut self, key: &str) {
        if let Some(entry) = self.entries.remove(key) {
            self.lru.remove(&entry.tick);
            self.used -= entry.cost(key);
        }
    }
}

#[cfg(test)]
mod tests;
