// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use axum::http::StatusCode;
use serde_json::json;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Clone)]
enum Reply {
    Drop,
    Status(u16),
    Truncated,
    Ok(&'static str, Vec<u8>),
    Redirect(String),
    WithHeaders(&'static str, Vec<u8>),
}

struct ImageHost {
    base: String,
    hits: Arc<AtomicUsize>,
}

async fn image_host(script: impl Fn(usize) -> Reply + Send + Sync + 'static) -> ImageHost {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&hits);
    let script = Arc::new(script);
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let hits = Arc::clone(&hits_srv);
            let script = Arc::clone(&script);
            tokio::spawn(async move {
                let mut head = Vec::new();
                let mut buf = [0u8; 1024];
                while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                    match sock.read(&mut buf).await {
                        Ok(0) | Err(_) => return,
                        Ok(n) => head.extend_from_slice(&buf[..n]),
                    }
                }
                let n = hits.fetch_add(1, Ordering::SeqCst);
                let reply = match script(n) {
                    Reply::Drop => return,
                    Reply::Status(code) => format!(
                        "HTTP/1.1 {code} X\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                    )
                    .into_bytes(),
                    Reply::Truncated => b"HTTP/1.1 200 OK\r\ncontent-type: image/png\r\n\
content-length: 1000\r\nconnection: close\r\n\r\n\x89PNG"
                        .to_vec(),
                    Reply::Redirect(location) => format!(
                        "HTTP/1.1 302 Found\r\nlocation: {location}\r\ncontent-length: 0\r\n\
connection: close\r\n\r\n"
                    )
                    .into_bytes(),
                    Reply::WithHeaders(extra, body) => {
                        let mut out = format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: image/png\r\n{extra}content-length: {}\r\n\
connection: close\r\n\r\n",
                            body.len()
                        )
                        .into_bytes();
                        out.extend_from_slice(&body);
                        out
                    }
                    Reply::Ok(ct, body) => {
                        let mut out = format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: {ct}\r\ncontent-length: {}\r\n\
connection: close\r\n\r\n",
                            body.len()
                        )
                        .into_bytes();
                        out.extend_from_slice(&body);
                        out
                    }
                };
                let _ = sock.write_all(&reply).await;
                let _ = sock.shutdown().await;
            });
        }
    });
    ImageHost { base, hits }
}

fn png(tag: u8) -> Vec<u8> {
    let mut b = b"\x89PNG\r\n\x1a\n".to_vec();
    b.extend_from_slice(&[tag; 8]);
    b
}

fn png_data_url(bytes: &[u8]) -> String {
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn cfg() -> MmPrefetchConfig {
    MmPrefetchConfig {
        timeout_secs: 5,
        ..MmPrefetchConfig::default()
    }
}

fn url_policy(domains: &[&str], allow_private: bool) -> MediaUrlPolicy {
    MediaUrlPolicy {
        allowed_domains: domains.iter().map(|d| d.to_string()).collect(),
        allow_private,
        max_file_bytes: None,
    }
}

struct TestPrefetcher {
    inner: MmPrefetcher,
    policy: MediaUrlPolicy,
}

impl std::ops::Deref for TestPrefetcher {
    type Target = MmPrefetcher;

    fn deref(&self) -> &MmPrefetcher {
        &self.inner
    }
}

impl TestPrefetcher {
    async fn prefetch(
        &self,
        request: &Value,
        model: &str,
    ) -> Result<Option<PrefetchedMedia>, ApiError> {
        self.inner.prefetch(request, model, &self.policy).await
    }
}

fn prefetcher_with(
    cfg: MmPrefetchConfig,
    policy: MediaUrlPolicy,
) -> (TestPrefetcher, Arc<MetricsRegistry>) {
    let metrics = MetricsRegistry::new();
    let inner = MmPrefetcher::new(cfg, Arc::clone(&metrics)).unwrap();
    (TestPrefetcher { inner, policy }, metrics)
}

fn prefetcher(cfg: MmPrefetchConfig) -> (TestPrefetcher, Arc<MetricsRegistry>) {
    prefetcher_with(cfg, url_policy(&[], true))
}

fn cached(key: &str, policy: &MediaUrlPolicy) -> String {
    let max = MmPrefetchConfig::default().max_image_bytes;
    let max = policy.max_file_bytes.map_or(max, |engine| engine.min(max));
    let media_policy = MediaPolicy::new(&policy.allowed_domains, policy.allow_private).unwrap();
    format!("{}|{max}\n{key}", media_policy.fingerprint())
}

fn image_request(urls: &[&str]) -> Value {
    let parts: Vec<Value> = urls
        .iter()
        .map(|u| json!({"type": "image_url", "image_url": {"url": u}}))
        .collect();
    json!({"model": "tiny", "messages": [{"role": "user", "content": parts}]})
}

fn metric(metrics: &MetricsRegistry, outcome: &str) -> u64 {
    labeled(
        metrics,
        &format!("sgl_router_mm_prefetch_total{{outcome=\"{outcome}\"}}"),
    )
}

fn labeled(metrics: &MetricsRegistry, series: &str) -> u64 {
    let needle = format!("{series} ");
    metrics
        .render()
        .lines()
        .find_map(|l| l.strip_prefix(needle.as_str()).map(str::to_owned))
        .map_or(0, |v| v.parse().unwrap())
}

fn policy(domains: &[&str], allow_private: bool) -> MediaPolicy {
    let domains: Vec<String> = domains.iter().map(|d| d.to_string()).collect();
    MediaPolicy::new(&domains, allow_private).unwrap()
}

fn permits(policy: &MediaPolicy, url: &str) -> bool {
    reqwest::Url::parse(url).is_ok_and(|url| policy.permitted_host(&url).is_some())
}

fn assert_blocked(result: Result<Option<PrefetchedMedia>, ApiError>, url: &str) {
    match result {
        Err(ApiError::MediaLoadFailed(message)) => assert_eq!(
            message,
            format!(
                "Could not load media {}: URL not allowed",
                strip_url_query(url)
            ),
        ),
        other => panic!("{url} must fail the request as not allowed, got {other:?}"),
    }
}

#[test]
fn only_global_unicast_addresses_are_public() {
    for ip in [
        "127.0.0.1",
        "10.42.0.7",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "255.255.255.255",
        "224.0.0.1",
        "::1",
        "::",
        "fd00::1",
        "fe80::1",
        "::ffff:10.0.0.1",
        "::ffff:169.254.169.254",
        "::127.0.0.1",
        "64:ff9b::a00:1",
        "2001:db8::1",
    ] {
        assert!(!is_public(ip.parse().unwrap()), "{ip} must not be public");
    }
    for ip in [
        "8.8.8.8",
        "104.18.31.209",
        "2606:4700::6810:1fd1",
        "::ffff:8.8.8.8",
        "192.0.0.9",
    ] {
        assert!(is_public(ip.parse().unwrap()), "{ip} must be public");
    }
}

#[test]
fn media_domains_normalize_like_the_engine() {
    for (raw, want) in [
        ("Images.Example.COM.", "images.example.com"),
        (" images.example.com ", "images.example.com"),
        ("[2001:db8::1]", "2001:db8::1"),
        ("2001:0db8:0:0:0:0:0:1", "2001:db8::1"),
        ("203.0.113.7", "203.0.113.7"),
        ("bücher.de", "xn--bcher-kva.de"),
    ] {
        assert_eq!(normalize_media_domain(raw).as_deref(), Ok(want), "{raw}");
    }
    for raw in [
        "",
        ".",
        "https://images.example.com",
        "images.example.com/a",
        "user@images.example.com",
        "images.example.com:443",
        "images.example.com?x",
    ] {
        assert!(normalize_media_domain(raw).is_err(), "{raw:?}");
    }
}

#[test]
fn literal_ips_and_listed_domains_follow_the_engine_policy() {
    let open = policy(&[], false);
    assert!(permits(&open, "https://blob.example.com/a.png"));
    assert!(permits(&open, "http://8.8.8.8/a.png"));
    for url in [
        "http://127.0.0.1:8080/a.png",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/a.png",
        "http://[::ffff:10.0.0.1]/a.png",
        "http://2130706433/a.png",
        "ftp://blob.example.com/a.png",
    ] {
        assert!(!permits(&open, url), "{url} must be refused");
    }
    assert!(permits(&policy(&[], true), "http://127.0.0.1:8080/a.png"));

    let listed = policy(&["blob.example.com", "10.0.0.5", "[2001:db8::7]"], false);
    assert!(permits(&listed, "https://blob.example.com/a"));
    assert!(permits(&listed, "https://BLOB.example.com./a"));
    assert!(permits(&listed, "http://10.0.0.5:9000/a"));
    assert!(permits(&listed, "http://[2001:db8:0::7]/a"));
    for url in [
        "https://eu.blob.example.com/a",
        "https://blob.example.com.evil.test/a",
        "https://other.example.com/a",
        "http://10.0.0.6/a",
        "http://8.8.8.8/a",
    ] {
        assert!(!permits(&listed, url), "{url} must be refused");
    }
}

#[test]
fn dns_answers_must_all_be_public_unless_the_host_is_exempt() {
    let addr = |s: &str| -> SocketAddr { s.parse().unwrap() };
    let open = policy(&[], false);
    let public = vec![addr("8.8.8.8:0"), addr("[2606:4700::1111]:0")];
    assert_eq!(open.approved("h", public.clone()).unwrap(), public);
    let mixed = vec![addr("8.8.8.8:0"), addr("127.0.0.1:0")];
    assert!(open.approved("h", mixed.clone()).is_err());
    assert!(open.approved("h", Vec::new()).is_err());
    let listed = policy(&["h"], false);
    assert_eq!(listed.approved("h", mixed.clone()).unwrap(), mixed);
    assert!(listed.approved("other", mixed.clone()).is_err());
    assert_eq!(
        policy(&[], true).approved("h", mixed.clone()).unwrap(),
        mixed
    );
}

#[test]
fn the_default_budget_covers_the_retry_ladder() {
    let c = MmPrefetchConfig::default();
    let ladder =
        Duration::from_secs(c.timeout_secs) * (c.retries + 1) + retry_backoff_total(c.retries);
    assert!(
        Duration::from_secs(c.total_timeout_secs) > ladder,
        "{ladder:?}"
    );
}

#[test]
fn enabled_by_default() {
    assert!(MmPrefetchConfig::default().enabled);
    assert!(crate::config::ProxyConfig::default().mm_prefetch.enabled);
}

#[tokio::test]
async fn non_public_targets_fail_the_request_and_are_never_dialed() {
    let host = image_host(|_| Reply::Ok("image/png", png(1))).await;
    let (p, metrics) = prefetcher_with(cfg(), url_policy(&[], false));
    let (listed, listed_metrics) = prefetcher_with(cfg(), url_policy(&["blob.example.com"], true));
    let by_name = host.base.replace("127.0.0.1", "localhost");
    for (p, url) in [
        (&p, format!("{}/a.png?sig=s", host.base)),
        (&p, format!("{by_name}/b.png")),
        (&listed, format!("{}/c.png", host.base)),
    ] {
        assert_blocked(p.prefetch(&image_request(&[&url]), "tiny").await, &url);
    }
    assert_eq!(host.hits.load(Ordering::SeqCst), 0);
    assert_eq!(metric(&metrics, "blocked"), 2);
    assert_eq!(metric(&listed_metrics, "blocked"), 1);
    assert_eq!(metric(&metrics, "failed"), 0);
}

#[tokio::test]
async fn a_listed_private_host_is_downloaded() {
    let host = image_host(|_| Reply::Ok("image/png", png(6))).await;
    let (p, _) = prefetcher_with(cfg(), url_policy(&["localhost"], false));
    let url = format!("{}/a.png", host.base.replace("127.0.0.1", "localhost"));
    let mut req = image_request(&[&url]);
    p.prefetch(&req, "tiny")
        .await
        .unwrap()
        .unwrap()
        .apply(&mut req);
    assert_eq!(req, image_request(&[&png_data_url(&png(6))]));
}

#[tokio::test]
async fn one_blocked_image_fails_the_request() {
    let host = image_host(|_| Reply::Ok("image/png", png(1))).await;
    let (p, _) = prefetcher_with(cfg(), url_policy(&["127.0.0.1"], true));
    let allowed = format!("{}/a.png", host.base);
    let refused = "http://blob.example.com/b.png";
    assert_blocked(
        p.prefetch(&image_request(&[&allowed, refused]), "tiny")
            .await,
        refused,
    );
    assert_eq!(host.hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn redirects_off_the_allowlist_are_not_followed() {
    let target = image_host(|_| Reply::Ok("image/png", png(2))).await;
    let location = target.base.replace("127.0.0.1", "localhost");
    let redirector = image_host(move |_| Reply::Redirect(format!("{location}/a.png"))).await;
    let (p, metrics) = prefetcher_with(cfg(), url_policy(&["127.0.0.1"], true));
    let url = format!("{}/r", redirector.base);
    assert_blocked(p.prefetch(&image_request(&[&url]), "tiny").await, &url);
    assert_eq!(redirector.hits.load(Ordering::SeqCst), 1);
    assert_eq!(target.hits.load(Ordering::SeqCst), 0);
    assert_eq!(metric(&metrics, "blocked"), 1);

    let same_host = target.base.clone();
    let redirector = image_host(move |_| Reply::Redirect(format!("{same_host}/a.png"))).await;
    let mut req = image_request(&[&format!("{}/r", redirector.base)]);
    p.prefetch(&req, "tiny")
        .await
        .unwrap()
        .unwrap()
        .apply(&mut req);
    assert_eq!(req, image_request(&[&png_data_url(&png(2))]));
}

#[tokio::test]
async fn too_many_images_is_rejected_before_downloading() {
    let host = image_host(|_| Reply::Ok("image/png", png(1))).await;
    let (p, metrics) = prefetcher(MmPrefetchConfig {
        max_images: 2,
        ..cfg()
    });
    let a = format!("{}/a", host.base);
    let b = format!("{}/b", host.base);
    let c = format!("{}/c", host.base);
    let err = p
        .prefetch(&image_request(&[&a, &b, &c]), "tiny")
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("more than 2 image downloads"),
        "{err}"
    );
    assert_eq!(host.hits.load(Ordering::SeqCst), 0);
    assert_eq!(metric(&metrics, "failed"), 1);
    assert!(p
        .prefetch(&image_request(&[&a, &b, &a]), "tiny")
        .await
        .unwrap()
        .is_some());
    assert!(p
        .prefetch(&image_request(&[&a, &b, &c]), "tiny")
        .await
        .unwrap()
        .is_some());
    assert_eq!(host.hits.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn too_many_image_references_is_rejected_before_planning() {
    let (p, metrics) = prefetcher(MmPrefetchConfig {
        max_images: 2,
        ..cfg()
    });
    let urls = vec!["http://127.0.0.1/a"; MAX_IMAGE_REFERENCES_PER_REQUEST + 1];
    let err = p.prefetch(&image_request(&urls), "tiny").await.unwrap_err();
    assert!(err.to_string().contains("references more than"), "{err}");
    assert_eq!(metric(&metrics, "failed"), 1);
}

#[tokio::test]
async fn repeated_references_count_against_the_request_cap() {
    let host = image_host(|_| Reply::Ok("image/png", png(1))).await;
    let (p, _) = prefetcher(MmPrefetchConfig {
        max_request_bytes: 40,
        ..cfg()
    });
    let a = format!("{}/a", host.base);
    assert!(p
        .prefetch(&image_request(&[&a, &a]), "tiny")
        .await
        .unwrap()
        .is_some());
    let err = p
        .prefetch(&image_request(&[&a, &a, &a]), "tiny")
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("40-byte per-request limit"),
        "{err}"
    );
    let b = format!("{}/b", host.base);
    let err = p
        .prefetch(&image_request(&[&b, &b, &b]), "tiny")
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("40-byte per-request limit"),
        "{err}"
    );
}

#[tokio::test]
async fn the_total_budget_bounds_the_prefetch_phase() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((sock, _)) = listener.accept().await {
            held.push(sock);
        }
    });
    let (p, _) = prefetcher(MmPrefetchConfig {
        timeout_secs: 30,
        total_timeout_secs: 1,
        ..cfg()
    });
    let started = Instant::now();
    let err = p
        .prefetch(&image_request(&[&format!("{base}/a")]), "tiny")
        .await
        .unwrap_err();
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
    assert!(err.to_string().contains("did not load within 1 s"), "{err}");
}

#[tokio::test]
async fn transport_failures_show_only_their_class() {
    let closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", closed.local_addr().unwrap());
    drop(closed);
    let (p, _) = prefetcher(MmPrefetchConfig {
        retries: 0,
        ..cfg()
    });
    let msg = p
        .prefetch(&image_request(&[&format!("{base}/a?sig=S")]), "tiny")
        .await
        .unwrap_err()
        .to_string();
    assert_eq!(
        msg,
        format!("Could not load media {base}/a: connection failed (after 1 attempts)")
    );
}

#[test]
fn shown_urls_drop_the_query_and_keep_other_references() {
    assert_eq!(
        strip_url_query("https://blobs.example/b/k3.A?sig=s1&exp=100"),
        "https://blobs.example/b/k3.A"
    );
    assert_eq!(strip_url_query("https://h/p?q=1#f"), "https://h/p");
    assert_eq!(strip_url_query("http://h/p#f"), "http://h/p");
    assert_eq!(strip_url_query("http://h/p"), "http://h/p");
    assert_eq!(strip_url_query("HTTPS://h/p?q=1"), "HTTPS://h/p");
    assert_eq!(
        strip_url_query("data:image/png;base64,AA?B"),
        "data:image/png;base64,AA?B"
    );
    assert_eq!(strip_url_query("file-abc?x"), "file-abc?x");
    assert_eq!(strip_url_query("ht"), "ht");
}

#[test]
fn the_cache_key_is_the_whole_url_without_its_fragment() {
    for (url, key) in [
        (
            "https://Blobs.Example.COM:443/b/a?sig=2#frag",
            "https://blobs.example.com/b/a?sig=2",
        ),
        ("https://h/img?id=1", "https://h/img?id=1"),
        ("HTTP://h/a.png#x", "http://h/a.png"),
    ] {
        assert_eq!(cache_key(&reqwest::Url::parse(url).unwrap()), key, "{url}");
    }
}

#[test]
fn collects_only_http_image_urls() {
    let req = json!({"messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "https://h/a.png?sig=1"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "image_url", "image_url": "HTTP://h/b.png"},
            {"type": "image_url", "image_url": {"url": "file:///etc/passwd"}},
            {"type": "video_url", "video_url": {"url": "https://h/v.mp4"}},
        ]},
    ]});
    assert_eq!(
        http_image_urls(&req),
        vec!["https://h/a.png?sig=1", "HTTP://h/b.png"]
    );
}

#[test]
fn apply_rewrites_mixed_messages() {
    let mut req = json!({"model": "m", "messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "compare"},
            {"type": "image_url", "image_url": {"url": "https://h/a?sig=1", "detail": "high"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "image_url", "image_url": "https://h/b"},
            {"type": "image_url", "image_url": {"url": "https://h/unknown"}},
        ]},
        {"role": "assistant", "content": "ok"},
    ]});
    let mut media = PrefetchedMedia::default();
    media.by_url.insert(
        "https://h/a?sig=1".into(),
        "data:image/png;base64,QQ==".into(),
    );
    media
        .by_url
        .insert("https://h/b".into(), "data:image/jpeg;base64,Qg==".into());
    assert_eq!(media.apply(&mut req), 2);
    assert_eq!(
        req,
        json!({"model": "m", "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "compare"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ==", "detail": "high"}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "image_url", "image_url": "data:image/jpeg;base64,Qg=="},
                {"type": "image_url", "image_url": {"url": "https://h/unknown"}},
            ]},
            {"role": "assistant", "content": "ok"},
        ]})
    );
}

#[test]
fn mime_from_content_type_then_magic_bytes() {
    assert_eq!(
        image_mime(Some("image/JPEG; charset=binary"), b"x").as_deref(),
        Some("image/jpeg")
    );
    assert_eq!(
        image_mime(Some("application/octet-stream"), &png(1)).as_deref(),
        Some("image/png")
    );
    assert_eq!(
        image_mime(None, &[0xFF, 0xD8, 0xFF, 0xE0]).as_deref(),
        Some("image/jpeg")
    );
    assert_eq!(
        image_mime(None, b"GIF89a....").as_deref(),
        Some("image/gif")
    );
    assert_eq!(
        image_mime(None, b"RIFF\0\0\0\0WEBPVP8 ").as_deref(),
        Some("image/webp")
    );
    assert_eq!(image_mime(Some("text/html"), b"<html>"), None);
    assert_eq!(image_mime(Some("image/"), b"??"), None);
}

#[test]
fn data_url_round_trips_the_bytes() {
    for len in 0..8u8 {
        let bytes: Vec<u8> = (0..len).map(|i| i.wrapping_mul(37)).collect();
        let url = data_url("image/png", &bytes);
        let payload = url.strip_prefix("data:image/png;base64,").unwrap();
        assert_eq!(
            base64::engine::general_purpose::STANDARD
                .decode(payload)
                .unwrap(),
            bytes
        );
    }
}

#[test]
fn cache_expires_before_evicting_live_lru() {
    let start = Instant::now();
    let ttl = Duration::from_secs(10);
    let short = Duration::from_secs(1);
    for refresh in [false, true] {
        let mut cache = MediaCache::new(4, ttl);
        let data = || ("x".into(), 1);
        if refresh {
            cache.insert("a", data(), start, short);
            cache.insert("b", data(), start, ttl);
            assert!(cache.get("a", start).is_some());
        } else {
            cache.insert("b", data(), start, ttl);
            cache.insert("a", data(), start, short);
        }
        cache.insert("c", data(), start + short, ttl);
        assert!(cache.entries.contains_key("b"));
        assert_eq!(cache.stats().evicted_expired, 1);
        assert_eq!(cache.stats().evicted_capacity, 0);
        cache.insert("d", data(), start + short, ttl);
        assert_eq!(cache.stats().evicted_capacity, 1);
        cache.insert("c", data(), start + short, short);
        assert!(cache.get("c", start + short * 2).is_none());
        assert_eq!(cache.stats().bytes, 2);
        assert_eq!(cache.stats().evicted_expired, 2);
        cache.insert("e", data(), start + short + ttl, ttl);
        assert_eq!(cache.stats().evicted_expired, 3);
        assert_eq!(cache.stats().entries, 1);
    }
}

#[test]
fn cache_honours_ttl_and_lru() {
    let t0 = Instant::now();
    let ttl = Duration::from_secs(10);
    let mut c = MediaCache::new(1 << 20, ttl);
    c.insert("k", ("data:x".into(), 3), t0, ttl);
    assert!(c.get("k", t0 + Duration::from_secs(9)).is_some());
    assert!(c.get("k", t0 + ttl).is_none());
    assert!(c.get("k", t0).is_none());
    assert_eq!(c.used, 0);

    let mut c = MediaCache::new(22, ttl);
    c.insert("a", ("0123456789".into(), 1), t0, ttl);
    c.insert("b", ("0123456789".into(), 1), t0, ttl);
    assert!(c.get("a", t0).is_some());
    c.insert("c", ("0123456789".into(), 1), t0, ttl);
    assert!(c.get("b", t0).is_none());
    assert!(c.get("a", t0).is_some() && c.get("c", t0).is_some());
    assert_eq!(c.used, 22);

    let mut c = MediaCache::new(22, ttl);
    c.insert("a", ("0123456789".into(), 1), t0, ttl);
    c.insert(
        "b",
        ("0123456789".into(), 1),
        t0 + Duration::from_secs(5),
        ttl,
    );
    c.insert("c", ("0123456789".into(), 1), t0 + ttl, ttl);
    assert!(!c.entries.contains_key("a"));
    assert_eq!(c.stats().evicted_expired, 1);
    assert_eq!(c.stats().evicted_capacity, 0);
    assert_eq!(c.stats().entries, 2);
    c.insert("d", ("0123456789".into(), 1), t0 + ttl, ttl);
    assert_eq!(c.stats().evicted_capacity, 1);
    assert_eq!(c.stats().bytes, 22);

    let mut off = MediaCache::new(0, ttl);
    off.insert("a", ("x".into(), 1), t0, ttl);
    assert!(off.get("a", t0).is_none());
}

#[tokio::test]
async fn one_host_holds_at_most_its_share_of_slots() {
    let slots = HostSlots::new(2);
    let first = slots.acquire("slow").await;
    let _second = slots.acquire("slow").await;
    let short = Duration::from_millis(50);
    assert!(tokio::time::timeout(short, slots.acquire("slow"))
        .await
        .is_err());
    assert!(tokio::time::timeout(short, slots.acquire("fast"))
        .await
        .is_ok());
    drop(first);
    assert!(tokio::time::timeout(short, slots.acquire("slow"))
        .await
        .is_ok());
}

#[tokio::test]
async fn idle_hosts_are_swept() {
    let slots = HostSlots::new(1);
    for i in 0..1000 {
        drop(slots.acquire(&format!("h{i}")).await);
    }
    let held = slots.acquire("held").await;
    for i in 0..200 {
        drop(slots.acquire(&format!("g{i}")).await);
    }
    let hosts = slots.hosts.lock();
    assert!(
        hosts.by_host.len() <= 2 * HOST_SWEEP_FLOOR,
        "{}",
        hosts.by_host.len()
    );
    assert!(hosts.by_host.contains_key("held"));
    drop(hosts);
    drop(held);
}

#[test]
fn only_bodies_that_may_hold_an_http_image_are_parsed() {
    let inline = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", "A/+9".repeat(4096))}},
    ]}]});
    assert!(!may_carry_http_image(inline.to_string().as_bytes()));
    let http = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://h/a.png"}},
    ]}]});
    assert!(may_carry_http_image(http.to_string().as_bytes()));
    for raw in [
        r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https:\/\/h\/a.png"}}]}]}"#,
        r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"http:/\/169.254.169.254/x"}}]}]}"#,
        r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"http:\//169.254.169.254/x"}}]}]}"#,
        r#"{"messages":[{"role":"user","content":[{"type":"image\u005furl","image\u005furl":{"url":"http://127.0.0.1:30000/start_profile"}}]}]}"#,
        r#"{"messages":[{"role":"user","content":[{"type":"\u0069mage_url","\u0069mage_url":{"url":"http://h/a.png"}}]}]}"#,
        r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"http\u003A//h/a.png"}}]}]}"#,
        r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"http:\u002f\u002fh/a.png"}}]}]}"#,
    ] {
        let parsed: Value = serde_json::from_str(raw).unwrap();
        assert_eq!(http_image_urls(&parsed).len(), 1, "{raw}");
        assert!(may_carry_http_image(raw.as_bytes()), "{raw}");
    }
    let text_only = json!({"messages": [{"role": "user", "content": "see https://h/a"}]});
    assert!(!may_carry_http_image(text_only.to_string().as_bytes()));
    let escaped_text = br#"{"messages":[{"role":"user","content":"\u4f60\u597d \u003cb\u003e \u0026 \u001b[0m \u00e9"}]}"#;
    assert!(!may_carry_http_image(escaped_text));
}

#[tokio::test]
async fn retries_transient_failures_then_succeeds() {
    let host = image_host(|n| match n {
        0 => Reply::Drop,
        1 => Reply::Status(503),
        2 => Reply::Truncated,
        _ => Reply::Ok("application/octet-stream", png(7)),
    })
    .await;
    let (p, metrics) = prefetcher(cfg());
    let url = format!("{}/blobs/a?sig=1", host.base);
    let mut req = image_request(&[&url]);
    let media = p.prefetch(&req, "tiny").await.unwrap().unwrap();
    assert_eq!(host.hits.load(Ordering::SeqCst), 4);
    assert_eq!(media.apply(&mut req), 1);
    assert_eq!(req, image_request(&[&png_data_url(&png(7))]));
    assert_eq!(metric(&metrics, "ok"), 1);
    assert_eq!(
        labeled(&metrics, "sgl_router_mm_prefetch_bytes_total"),
        png(7).len() as u64
    );
}

#[tokio::test]
async fn failure_after_retries_is_a_400_without_the_signature() {
    let host = image_host(|_| Reply::Drop).await;
    let (p, metrics) = prefetcher(MmPrefetchConfig {
        retries: 2,
        ..cfg()
    });
    let url = format!("{}/blobs/a?sig=SECRET&exp=1", host.base);
    let err = p
        .prefetch(&image_request(&[&url]), "tiny")
        .await
        .unwrap_err();
    assert_eq!(host.hits.load(Ordering::SeqCst), 3);
    let msg = match &err {
        ApiError::MediaLoadFailed(m) => m.clone(),
        other => panic!("unexpected error {other:?}"),
    };
    let prefix = format!("Could not load media {}/blobs/a: ", host.base);
    assert!(msg.starts_with(&prefix), "{msg}");
    assert!(msg.ends_with("(after 3 attempts)"), "{msg}");
    assert!(!msg.contains("SECRET"), "{msg}");
    assert_eq!(err.status_code(), StatusCode::BAD_REQUEST);
    assert_eq!(metric(&metrics, "failed"), 1);
}

#[tokio::test]
async fn client_errors_are_not_retried() {
    let host = image_host(|_| Reply::Status(403)).await;
    let (p, _) = prefetcher(cfg());
    let url = format!("{}/blobs/a?sig=1", host.base);
    let err = p
        .prefetch(&image_request(&[&url]), "tiny")
        .await
        .unwrap_err();
    assert_eq!(host.hits.load(Ordering::SeqCst), 1);
    assert!(err.to_string().contains("HTTP 403"), "{err}");
}

#[tokio::test]
async fn size_limits_are_400s() {
    let host = image_host(|_| Reply::Ok("image/png", png(1))).await;
    let (p, _) = prefetcher(MmPrefetchConfig {
        max_image_bytes: 10,
        ..cfg()
    });
    let url = format!("{}/blobs/a", host.base);
    let err = p
        .prefetch(&image_request(&[&url]), "tiny")
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .starts_with(&format!("Could not load media {url}: ")),
        "{err}"
    );
    assert!(err.to_string().contains("over the 10-byte limit"), "{err}");
    assert_eq!(host.hits.load(Ordering::SeqCst), 1);

    let (p, _) = prefetcher(MmPrefetchConfig {
        max_image_bytes: 16,
        max_request_bytes: 20,
        ..cfg()
    });
    let a = format!("{}/blobs/a", host.base);
    let b = format!("{}/blobs/b", host.base);
    let err = p
        .prefetch(&image_request(&[&a, &b]), "tiny")
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("20-byte per-request limit"),
        "{err}"
    );
}

#[tokio::test]
async fn a_new_signature_downloads_again() {
    let host = image_host(|_| Reply::Ok("image/png", png(3))).await;
    let (p, metrics) = prefetcher(cfg());
    let turn1 = format!("{}/blobs/a?sig=1&exp=1", host.base);
    let turn2 = format!("{}/blobs/a?sig=2&exp=2", host.base);
    for url in [&turn1, &turn1, &turn2] {
        let mut req = image_request(&[url]);
        p.prefetch(&req, "tiny")
            .await
            .unwrap()
            .unwrap()
            .apply(&mut req);
        assert_eq!(req, image_request(&[&png_data_url(&png(3))]));
    }
    assert_eq!(host.hits.load(Ordering::SeqCst), 2);
    assert_eq!(metric(&metrics, "ok"), 2);
    assert_eq!(metric(&metrics, "cache_hit"), 1);
}

#[tokio::test]
async fn query_distinct_images_stay_apart() {
    let host = image_host(|n| Reply::Ok("image/png", png(n as u8))).await;
    let (p, metrics) = prefetcher(MmPrefetchConfig {
        concurrency: 1,
        ..cfg()
    });
    let id1 = format!("{}/img?id=1", host.base);
    let id2 = format!("{}/img?id=2", host.base);
    let mut req = image_request(&[&id1, &id2]);
    p.prefetch(&req, "tiny")
        .await
        .unwrap()
        .unwrap()
        .apply(&mut req);
    assert_eq!(
        req,
        image_request(&[&png_data_url(&png(0)), &png_data_url(&png(1))])
    );
    let mut again = image_request(&[&id1]);
    p.prefetch(&again, "tiny")
        .await
        .unwrap()
        .unwrap()
        .apply(&mut again);
    assert_eq!(again, image_request(&[&png_data_url(&png(0))]));
    assert_eq!(host.hits.load(Ordering::SeqCst), 2);
    assert_eq!(metric(&metrics, "ok"), 2);
    assert_eq!(metric(&metrics, "cache_hit"), 1);
}

#[tokio::test]
async fn unknown_content_is_inlined_as_octet_stream() {
    let host = image_host(|_| Reply::Ok("text/plain", b"hello".to_vec())).await;
    let (p, metrics) = prefetcher(cfg());
    let url = format!("{}/blobs/a?sig=1", host.base);
    let mut req = image_request(&[&url]);
    p.prefetch(&req, "tiny")
        .await
        .unwrap()
        .unwrap()
        .apply(&mut req);
    let want = format!(
        "data:application/octet-stream;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(b"hello")
    );
    assert_eq!(req, image_request(&[&want]));
    assert_eq!(metric(&metrics, "ok"), 1);
}

#[tokio::test]
async fn case_and_fragment_variants_are_one_image() {
    let host = image_host(|_| Reply::Ok("image/png", png(4))).await;
    let (p, _) = prefetcher(cfg());
    let a = format!("{}/a.png", host.base);
    let b = format!("{}/a.png#x", host.base.replace("http://", "HTTP://"));
    let mut req = image_request(&[&a, &b]);
    p.prefetch(&req, "tiny")
        .await
        .unwrap()
        .unwrap()
        .apply(&mut req);
    assert_eq!(host.hits.load(Ordering::SeqCst), 1);
    let want = png_data_url(&png(4));
    assert_eq!(req, image_request(&[&want, &want]));
}

#[derive(Clone)]
enum KaReply {
    Ok(Vec<u8>),
    Status(u16),
    Drop,
}

struct KeepAliveHost {
    base: String,
    conn_of_request: Arc<Mutex<Vec<usize>>>,
    connections: Arc<AtomicUsize>,
}

impl KeepAliveHost {
    fn conns(&self) -> usize {
        self.connections.load(Ordering::SeqCst)
    }
    fn requests(&self) -> Vec<usize> {
        self.conn_of_request.lock().clone()
    }
}

async fn keepalive_host(
    script: impl Fn(usize) -> KaReply + Send + Sync + 'static,
) -> KeepAliveHost {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let conn_of_request = Arc::new(Mutex::new(Vec::new()));
    let connections = Arc::new(AtomicUsize::new(0));
    let script = Arc::new(script);
    let (log, conns) = (Arc::clone(&conn_of_request), Arc::clone(&connections));
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let conn = conns.fetch_add(1, Ordering::SeqCst);
            let (log, script) = (Arc::clone(&log), Arc::clone(&script));
            tokio::spawn(async move {
                let mut pending = Vec::new();
                let mut buf = [0u8; 1024];
                loop {
                    let end = loop {
                        if let Some(i) = pending.windows(4).position(|w| w == b"\r\n\r\n") {
                            break i + 4;
                        }
                        match sock.read(&mut buf).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => pending.extend_from_slice(&buf[..n]),
                        }
                    };
                    pending.drain(..end);
                    let n = {
                        let mut log = log.lock();
                        log.push(conn);
                        log.len() - 1
                    };
                    let reply = match script(n) {
                        KaReply::Drop => return,
                        KaReply::Status(code) => {
                            format!("HTTP/1.1 {code} X\r\ncontent-length: 0\r\n\r\n").into_bytes()
                        }
                        KaReply::Ok(body) => {
                            let mut out = format!(
                                "HTTP/1.1 200 OK\r\ncontent-type: image/png\r\ncontent-length: {}\r\n\r\n",
                                body.len()
                            )
                            .into_bytes();
                            out.extend_from_slice(&body);
                            out
                        }
                    };
                    if sock.write_all(&reply).await.is_err() {
                        return;
                    }
                }
            });
        }
    });
    KeepAliveHost {
        base,
        conn_of_request,
        connections,
    }
}

fn attempts(metrics: &MetricsRegistry, attempt: &str, result: &str) -> u64 {
    labeled(
        metrics,
        &format!(
            "sgl_router_mm_prefetch_attempt_duration_seconds_count{{attempt=\"{attempt}\",result=\"{result}\"}}"
        ),
    )
}

fn dials(metrics: &MetricsRegistry, client: &str) -> u64 {
    labeled(
        metrics,
        &format!("sgl_router_mm_prefetch_dials_total{{client=\"{client}\"}}"),
    )
}

#[tokio::test]
async fn first_attempts_reuse_a_pooled_connection() {
    let host = keepalive_host(|n| KaReply::Ok(png(n as u8))).await;
    let (p, metrics) = prefetcher(cfg());
    for name in ["a", "b", "c"] {
        let url = format!("{}/blobs/{name}?sig=1", host.base);
        p.prefetch(&image_request(&[&url]), "tiny")
            .await
            .unwrap()
            .unwrap();
    }
    assert_eq!(host.requests(), vec![0, 0, 0]);
    assert_eq!(host.conns(), 1);
    assert_eq!(dials(&metrics, "pooled"), 1);
    assert_eq!(dials(&metrics, "fresh"), 0);
    assert_eq!(attempts(&metrics, "first", "ok"), 3);
}

#[tokio::test]
async fn retry_dials_a_fresh_connection_even_when_one_is_idle() {
    let host = keepalive_host(|n| match n {
        1 => KaReply::Status(503),
        _ => KaReply::Ok(png(9)),
    })
    .await;
    let (p, metrics) = prefetcher(cfg());
    let a = format!("{}/blobs/a?sig=1", host.base);
    let b = format!("{}/blobs/b?sig=1", host.base);
    p.prefetch(&image_request(&[&a]), "tiny").await.unwrap();
    let mut req = image_request(&[&b]);
    p.prefetch(&req, "tiny")
        .await
        .unwrap()
        .unwrap()
        .apply(&mut req);
    assert_eq!(req, image_request(&[&png_data_url(&png(9))]));
    assert_eq!(host.requests(), vec![0, 0, 1]);
    assert_eq!(dials(&metrics, "pooled"), 1);
    assert_eq!(dials(&metrics, "fresh"), 1);
    assert_eq!(attempts(&metrics, "first", "retryable"), 1);
    assert_eq!(attempts(&metrics, "retry", "ok"), 1);
}

#[tokio::test]
async fn dropped_pooled_connection_is_recovered_by_a_fresh_retry() {
    let host = keepalive_host(|n| match n {
        1 => KaReply::Drop,
        _ => KaReply::Ok(png(4)),
    })
    .await;
    let (p, metrics) = prefetcher(cfg());
    let a = format!("{}/blobs/a?sig=1", host.base);
    let b = format!("{}/blobs/b?sig=1", host.base);
    p.prefetch(&image_request(&[&a]), "tiny").await.unwrap();
    let mut req = image_request(&[&b]);
    p.prefetch(&req, "tiny")
        .await
        .unwrap()
        .unwrap()
        .apply(&mut req);
    assert_eq!(req, image_request(&[&png_data_url(&png(4))]));
    assert_eq!(host.requests(), vec![0, 0, 1]);
    assert_eq!(dials(&metrics, "fresh"), 1);
    assert_eq!(metric(&metrics, "failed"), 0);
}

#[tokio::test]
async fn cache_gauges_track_size_and_hits_share_one_allocation() {
    let host = keepalive_host(|_| KaReply::Ok(png(5))).await;
    let (p, metrics) = prefetcher(cfg());
    let a = format!("{}/blobs/a?sig=1", host.base);
    p.prefetch(&image_request(&[&a]), "tiny").await.unwrap();
    let want = png_data_url(&png(5));
    let key = cached(&a, &p.policy);
    assert_eq!(
        labeled(&metrics, "sgl_router_mm_prefetch_cache_bytes"),
        (want.len() + key.len()) as u64
    );
    assert_eq!(labeled(&metrics, "sgl_router_mm_prefetch_cache_entries"), 1);
    let (first, _) = p.cache.lock().get(&key, Instant::now()).unwrap();
    let media = p
        .prefetch(&image_request(&[&a]), "tiny")
        .await
        .unwrap()
        .unwrap();
    assert!(Arc::ptr_eq(&first, &media.by_url[&a]));
    assert_eq!(host.requests().len(), 1);
}

#[test]
fn the_address_table_matches_the_engine() {
    let engine: Value = serde_json::from_str(include_str!(
        "../../../../python/sglang/srt/multimodal/media_networks.json"
    ))
    .unwrap();
    for (key, table) in [
        ("exceptions", MEDIA_NETWORK_EXCEPTIONS),
        ("excluded", MEDIA_NETWORK_EXCLUDED),
        ("unicast", MEDIA_NETWORK_UNICAST),
    ] {
        assert_eq!(engine[key], json!(table), "{key}");
    }
    assert_eq!(engine.as_object().unwrap().len(), 3);
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

fn zlib(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

#[tokio::test]
async fn compressed_responses_are_decoded_before_inlining() {
    for (header, body) in [
        ("content-encoding: gzip\r\n", gzip(&png(8))),
        ("content-encoding: deflate\r\n", zlib(&png(8))),
    ] {
        let host = image_host(move |_| Reply::WithHeaders(header, body.clone())).await;
        let (p, _) = prefetcher(cfg());
        let mut req = image_request(&[&format!("{}/a.png", host.base)]);
        p.prefetch(&req, "tiny")
            .await
            .unwrap()
            .unwrap()
            .apply(&mut req);
        assert_eq!(req, image_request(&[&png_data_url(&png(8))]), "{header}");
    }
}

#[tokio::test]
async fn compressed_size_is_checked_after_decoding() {
    let big = gzip(&[0u8; 4096]);
    let host =
        image_host(move |_| Reply::WithHeaders("content-encoding: gzip\r\n", big.clone())).await;
    let (p, _) = prefetcher(MmPrefetchConfig {
        max_image_bytes: 1024,
        ..cfg()
    });
    let err = p
        .prefetch(&image_request(&[&format!("{}/a.png", host.base)]), "tiny")
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("over the 1024-byte limit"),
        "{err}"
    );
}

#[tokio::test]
async fn unknown_content_encodings_are_refused() {
    let host = image_host(|_| Reply::WithHeaders("content-encoding: br\r\n", png(1))).await;
    let (p, _) = prefetcher(cfg());
    let err = p
        .prefetch(&image_request(&[&format!("{}/a.png", host.base)]), "tiny")
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("unsupported content encoding br"),
        "{err}"
    );
    assert_eq!(host.hits.load(Ordering::SeqCst), 1);
}

#[test]
fn cache_lifetime_follows_cache_control() {
    let ttl = Duration::from_secs(3600);
    let lifetime = |pairs: &[(&str, &str)]| {
        let mut headers = reqwest::header::HeaderMap::new();
        for (name, value) in pairs {
            headers.append(
                reqwest::header::HeaderName::from_bytes(name.as_bytes()).unwrap(),
                value.parse().unwrap(),
            );
        }
        cache_lifetime(&headers, ttl)
    };
    assert_eq!(lifetime(&[]), Some(ttl));
    for refused in [
        "no-store",
        "no-cache",
        "private",
        "Private, max-age=60",
        "max-age=0",
        "public, no-cache=\"set-cookie\"",
    ] {
        assert_eq!(lifetime(&[("cache-control", refused)]), None, "{refused}");
    }
    assert_eq!(lifetime(&[("pragma", "no-cache")]), None);
    assert_eq!(
        lifetime(&[("cache-control", "public, max-age=60")]),
        Some(Duration::from_secs(60))
    );
    assert_eq!(
        lifetime(&[("cache-control", "max-age=60, s-maxage=30")]),
        Some(Duration::from_secs(30))
    );
    assert_eq!(
        lifetime(&[("cache-control", "max-age=60"), ("age", "50")]),
        Some(Duration::from_secs(10))
    );
    assert_eq!(
        lifetime(&[("cache-control", "max-age=60"), ("age", "90")]),
        None
    );
    assert_eq!(lifetime(&[("cache-control", "max-age=86400")]), Some(ttl));
    assert_eq!(lifetime(&[("cache-control", "public")]), Some(ttl));
}

#[tokio::test]
async fn no_store_images_are_downloaded_every_time() {
    let host =
        image_host(|n| Reply::WithHeaders("cache-control: no-store\r\n", png(n as u8))).await;
    let (p, metrics) = prefetcher(cfg());
    let url = format!("{}/latest.png", host.base);
    for turn in 0..2u8 {
        let mut req = image_request(&[&url]);
        p.prefetch(&req, "tiny")
            .await
            .unwrap()
            .unwrap()
            .apply(&mut req);
        assert_eq!(req, image_request(&[&png_data_url(&png(turn))]));
    }
    assert_eq!(host.hits.load(Ordering::SeqCst), 2);
    assert_eq!(metric(&metrics, "cache_hit"), 0);
}

#[tokio::test]
async fn a_redirect_target_takes_its_own_host_slot() {
    let release = Arc::new(tokio::sync::Notify::new());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let target = format!("http://{}", listener.local_addr().unwrap());
    let gate = Arc::clone(&release);
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 1024];
        let _ = sock.read(&mut buf).await;
        gate.notified().await;
        let body = png(2);
        let mut out = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: image/png\r\ncontent-length: {}\r\n\
connection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        out.extend_from_slice(&body);
        let _ = sock.write_all(&out).await;
    });
    let location = format!("{target}/a.png");
    let redirector = image_host(move |_| Reply::Redirect(location.clone())).await;
    let (p, _) = prefetcher(MmPrefetchConfig {
        global_concurrency: 4,
        ..cfg()
    });
    let p = Arc::new(p);
    let url = format!("{}/r", redirector.base.replace("127.0.0.1", "localhost"));
    let task = tokio::spawn({
        let p = Arc::clone(&p);
        let url = url.clone();
        async move { p.prefetch(&image_request(&[&url]), "tiny").await }
    });
    let started = Instant::now();
    let slot_free = |host: &str| {
        p.host_slots
            .hosts
            .lock()
            .by_host
            .get(host)
            .map(|s| s.available_permits() > 0)
    };
    while slot_free("127.0.0.1") != Some(false) {
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "the redirect target took no host slot"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_ne!(slot_free("localhost"), Some(false));
    release.notify_one();
    let mut req = image_request(&[&url]);
    task.await.unwrap().unwrap().unwrap().apply(&mut req);
    assert_eq!(req, image_request(&[&png_data_url(&png(2))]));
}

#[tokio::test]
async fn images_are_cached_apart_by_policy() {
    let host = image_host(|_| Reply::Ok("image/png", png(1))).await;
    let metrics = MetricsRegistry::new();
    let p = MmPrefetcher::new(cfg(), Arc::clone(&metrics)).unwrap();
    let url = format!("{}/a.png", host.base);
    let open = url_policy(&[], true);
    let listed = url_policy(&["127.0.0.1"], true);
    for policy in [&open, &listed, &open] {
        p.prefetch(&image_request(&[&url]), "tiny", policy)
            .await
            .unwrap()
            .unwrap();
    }
    assert_eq!(host.hits.load(Ordering::SeqCst), 2);
    assert_eq!(metric(&metrics, "cache_hit"), 1);
}

#[test]
fn only_a_policy_every_worker_reports_is_used() {
    let worker = |policy: Option<MediaUrlPolicy>| {
        let profile = crate::workers::EngineProfile {
            media_url_policy: policy,
            ..crate::workers::WireProtocol::default().into()
        };
        Arc::new(Worker::with_cb_config(
            crate::discovery::WorkerSpec::default(),
            None,
            profile,
        ))
    };
    let open = url_policy(&[], false);
    let listed = url_policy(&["images.example.com"], false);
    assert_eq!(shared_media_url_policy(&[]), None);
    assert_eq!(shared_media_url_policy(&[worker(None)]), None);
    assert_eq!(
        shared_media_url_policy(&[worker(Some(open.clone())), worker(None)]),
        None
    );
    assert_eq!(
        shared_media_url_policy(&[worker(Some(open.clone())), worker(Some(listed.clone()))]),
        None
    );
    assert_eq!(
        shared_media_url_policy(&[worker(Some(listed.clone())), worker(Some(listed.clone()))]),
        Some(listed)
    );
}

#[tokio::test]
async fn a_redirect_waiting_for_a_host_permit_respects_the_attempt_deadline() {
    let (p, _) = prefetcher(MmPrefetchConfig {
        timeout_secs: 1,
        total_timeout_secs: 3,
        retries: 0,
        global_concurrency: 4,
        ..cfg()
    });
    let target = image_host(|_| Reply::Ok("image/png", png(1))).await;
    let location = format!("{}/v1", target.base);
    let redirector = image_host(move |_| Reply::Redirect(location.clone())).await;
    let url = redirector.base.replace("127.0.0.1", "localhost");
    let _busy = p.host_slots.acquire("127.0.0.1").await;
    let started = Instant::now();
    let err = p
        .prefetch(&image_request(&[&url]), "tiny")
        .await
        .unwrap_err();
    assert_eq!(redirector.hits.load(Ordering::SeqCst), 1);
    assert_eq!(target.hits.load(Ordering::SeqCst), 0);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "single attempt took {:?}: {err}",
        started.elapsed()
    );
}
