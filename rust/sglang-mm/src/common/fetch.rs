//! Stage 1 of the server MM pipeline: resolve one media source to raw bytes.
//!
//! Mirrors the Python `get_image_bytes` source handling (and its precedence):
//! raw bytes, `http(s)://` (bounded direct download), local files, `data:` URL, else bare
//! base64.

use base64::Engine;
use std::io::Read;
use std::net::{IpAddr, ToSocketAddrs};
use std::time::{Duration, Instant};
use url::Url;

#[derive(Clone, Debug)]
pub struct MediaPolicy {
    pub domains: Vec<String>,
    pub allow_private: bool,
    pub allow_local: bool,
    pub max_file_bytes: u64,
    pub timeout: Option<Duration>,
}

impl Default for MediaPolicy {
    fn default() -> Self {
        Self {
            domains: Vec::new(),
            allow_private: false,
            allow_local: true,
            max_file_bytes: MAX_FETCH_BYTES,
            timeout: None,
        }
    }
}

#[cfg(feature = "python")]
pub(crate) fn python_media_policy(py: pyo3::Python<'_>) -> pyo3::PyResult<MediaPolicy> {
    use pyo3::prelude::*;
    let config = py
        .import("sglang.srt.multimodal.media_io")?
        .call_method0("media_url_security_config")?;
    let (domains, megabytes, seconds, allow_local, allow_private): (
        Vec<String>,
        u64,
        Option<f64>,
        bool,
        bool,
    ) = config.extract()?;
    let timeout = seconds
        .map(Duration::try_from_secs_f64)
        .transpose()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("Invalid media timeout"))?;
    Ok(MediaPolicy {
        domains,
        allow_private,
        allow_local,
        max_file_bytes: megabytes.saturating_mul(1 << 20),
        timeout,
    })
}

#[derive(serde::Deserialize)]
struct AddressPolicy {
    exceptions: Vec<ipnet::IpNet>,
    excluded: Vec<ipnet::IpNet>,
    unicast: Vec<ipnet::IpNet>,
}

fn public_address(ip: IpAddr) -> bool {
    static NETWORKS: std::sync::LazyLock<AddressPolicy> = std::sync::LazyLock::new(|| {
        serde_json::from_str(include_str!(
            "../../../../python/sglang/srt/multimodal/media_networks.json"
        ))
        .expect("valid bundled media address policy")
    });
    let ip = ip.to_canonical();
    let matches = |nets: &[ipnet::IpNet]| nets.iter().any(|net| net.contains(&ip));
    matches(&NETWORKS.exceptions) || (matches(&NETWORKS.unicast) && !matches(&NETWORKS.excluded))
}

/// Default byte limit for one remote or local media file.
pub const MAX_FETCH_BYTES: u64 = 64 << 20;

/// A byte allowance shared by every source of one request, charged *as they
/// stream*, so concurrent fetches stop at their combined size rather than each
/// stopping at [`MAX_FETCH_BYTES`].
#[derive(Debug)]
pub struct ByteBudget(std::sync::atomic::AtomicU64);

impl ByteBudget {
    pub fn new(total: u64) -> Self {
        Self(std::sync::atomic::AtomicU64::new(total))
    }

    /// Claim `n` bytes, or `Err` once the allowance is spent.
    fn claim(&self, n: u64) -> Result<(), ()> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        self.0
            .fetch_update(AcqRel, Acquire, |left| left.checked_sub(n))
            .map(|_| ())
            .map_err(|_| ())
    }

    fn remaining(&self) -> u64 {
        self.0.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Charge bytes which were already materialized by an earlier pipeline
    /// stage. This lets the consumer apply one whole-request bound across
    /// prefetched I/O and inline payloads without reading the source twice.
    pub fn charge_existing(&self, n: usize, what: &str) -> Result<(), String> {
        self.claim(n as u64).map_err(|()| over_budget(what))
    }

    /// Give back bytes claimed for a chunk but not filled by the read.
    fn release(&self, n: u64) {
        self.0.fetch_add(n, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Resolve one string-typed image source into raw encoded-image bytes.
/// An `Err` rejects the request, matching the Python per-request
/// exception → 400.
pub fn fetch_bytes(src: &str) -> Result<Vec<u8>, String> {
    fetch_bytes_budgeted(src, &ByteBudget::new(MAX_FETCH_BYTES))
}

fn fetch_local_with_policy(
    src: &str,
    budget: &ByteBudget,
    policy: &MediaPolicy,
) -> Result<Vec<u8>, String> {
    if !policy.allow_local {
        return Err("Local media files are not allowed".into());
    }
    let path = if src.starts_with("file://") {
        Url::parse(src)
            .ok()
            .and_then(|url| url.to_file_path().ok())
            .ok_or("Invalid local media URL")?
    } else {
        std::path::PathBuf::from(src)
    };
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = options
        .open(path)
        .map_err(|e| format!("media fetch: open local file: {}", e.kind()))?;
    let metadata = file
        .metadata()
        .map_err(|e| format!("media fetch: stat local file: {e}"))?;
    if !metadata.is_file() {
        return Err("media fetch: not a regular file".into());
    }
    let expected = metadata.len();
    if policy.max_file_bytes != 0 && expected > policy.max_file_bytes {
        return Err("Local media exceeds the file size limit".into());
    }
    budget
        .claim(expected)
        .map_err(|()| over_budget("local file"))?;
    let mut buf = Vec::with_capacity(usize::try_from(expected).unwrap_or(usize::MAX));
    let read = file
        .take(expected.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("media fetch: read local file: {e}"))? as u64;
    if read > expected {
        return Err("media fetch: local file changed size while reading".into());
    }
    budget.release(expected - read);
    Ok(buf)
}

/// [`fetch_bytes`] against a caller-owned allowance, for resolving several
/// sources under one whole-request bound. [`MAX_FETCH_BYTES`] still caps I/O
/// streams; already-resident base64 is bounded by `budget`.
pub fn fetch_bytes_budgeted(src: &str, budget: &ByteBudget) -> Result<Vec<u8>, String> {
    fetch_with_policy(src, budget, &MediaPolicy::default())
}

pub fn fetch_with_policy(
    src: &str,
    budget: &ByteBudget,
    policy: &MediaPolicy,
) -> Result<Vec<u8>, String> {
    if src.starts_with("http://") || src.starts_with("https://") {
        return http_get(src, budget, policy);
    }
    if src.starts_with("file://")
        || src.starts_with('/') && policy.allow_local && std::path::Path::new(src).exists()
    {
        return fetch_local_with_policy(src, budget, policy);
    }
    if let Some(rest) = src.strip_prefix("data:") {
        let encoded = rest
            .split_once(',')
            .ok_or_else(|| "media fetch: malformed data: URL".to_string())?
            .1;
        return decode_base64_budgeted(encoded, budget);
    }
    // Python treats any other string as bare base64.
    decode_base64_budgeted(src, budget)
}

/// Reserve the maximum decoded size before allocating. The reservation is
/// reconciled with the exact size afterwards because trailing padding, inner
/// whitespace and missing padding only make the result smaller.
fn decode_base64_budgeted(encoded: &str, budget: &ByteBudget) -> Result<Vec<u8>, String> {
    let encoded = encoded.trim();
    let padding = encoded
        .as_bytes()
        .iter()
        .rev()
        .take_while(|&&byte| byte == b'=')
        .take(2)
        .count() as u64;
    let estimate = (encoded.len() as u64)
        .checked_add(3)
        .and_then(|n| n.checked_div(4))
        .and_then(|n| n.checked_mul(3))
        .and_then(|n| n.checked_sub(padding))
        .ok_or_else(|| over_budget("base64 payload"))?;
    let remaining = budget.remaining();
    let reserved = if budget.claim(estimate).is_ok() {
        estimate
    } else {
        // The estimate counts inner whitespace and missing padding as data, so a
        // payload that only fits without them is reserved at its decoded size.
        let data_len = count_non_whitespace(encoded.as_bytes()) as u64;
        let padding = (encoded.bytes().rev())
            .filter(|byte| !byte.is_ascii_whitespace())
            .take_while(|&byte| byte == b'=')
            .take(2)
            .count() as u64;
        let exact = (data_len * 3 / 4).saturating_sub(padding);
        budget.claim(exact).map_err(|()| {
            format!(
                "{} (decoded size {exact} bytes, {remaining} bytes remaining)",
                over_budget("base64 payload")
            )
        })?;
        exact
    };
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(encoded.as_bytes())
        .or_else(|error| decode_forgiving_base64(encoded, error));
    match decoded {
        Ok(decoded) => {
            budget.release(reserved.saturating_sub(decoded.len() as u64));
            Ok(decoded)
        }
        Err(error) => {
            budget.release(reserved);
            Err(format!("media fetch: base64 decode: {error}"))
        }
    }
}

/// `STANDARD` with optional padding: none, partial ("QQ=") or canonical.
const STANDARD_OPTIONAL_PAD: base64::engine::GeneralPurpose = base64::engine::GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    base64::engine::general_purpose::PAD
        .with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent),
);

/// Chunked so the inner loop vectorizes; a plain `any` tests one byte at a time.
fn has_ascii_whitespace(bytes: &[u8]) -> bool {
    bytes.chunks(64).any(|chunk| {
        chunk
            .iter()
            .fold(false, |found, byte| found | byte.is_ascii_whitespace())
    })
}

/// Chunked with a byte-wide count so the inner loop vectorizes.
fn count_non_whitespace(bytes: &[u8]) -> usize {
    let whitespace: usize = (bytes.chunks(64))
        .map(|chunk| {
            let count =
                (chunk.iter()).fold(0u8, |n, byte| n + u8::from(byte.is_ascii_whitespace()));
            usize::from(count)
        })
        .sum();
    bytes.len() - whitespace
}

/// Retry a failed strict decode as Python's `_decode_forgiving_base64` does:
/// ASCII whitespace is ignored and any padding, even partial ("QQ="), decodes.
fn decode_forgiving_base64(
    encoded: &str,
    strict_error: base64::DecodeError,
) -> Result<Vec<u8>, String> {
    let bytes = encoded.as_bytes();
    if !has_ascii_whitespace(bytes) {
        // Only padding is left to forgive, which no length of 0 or 1 mod 4 needs.
        if bytes.len() % 4 < 2 {
            return Err(strict_error.to_string());
        }
        return (STANDARD_OPTIONAL_PAD.decode(bytes)).map_err(|_| strict_error.to_string());
    }
    // The strict error points at the first whitespace, so report the retry's own.
    decode_skipping_whitespace(bytes)
        .map_err(|error| format!("{error} (after removing whitespace)"))
}

/// Input bytes copied per step, so the buffer stays this small however large the
/// payload is.
const DECODE_STEP: usize = 16 << 10;

/// Decode `bytes` with ASCII whitespace skipped, a step at a time through a small
/// buffer instead of a whitespace-free copy of the whole input. Errors give
/// offsets and lengths in the input without its whitespace.
fn decode_skipping_whitespace(bytes: &[u8]) -> Result<Vec<u8>, base64::DecodeError> {
    use base64::DecodeError;
    let data_len = count_non_whitespace(bytes);
    if data_len % 4 == 1 {
        // No padding makes this valid, so skip the decode.
        return Err(DecodeError::InvalidLength(data_len));
    }
    let mut decoded = Vec::with_capacity(data_len.div_ceil(4) * 3);
    let mut step = Vec::with_capacity(DECODE_STEP + 3);
    // Symbols decoded so far; `step` carries the 0 to 3 that did not fill a group.
    let mut done = 0;
    for window in bytes.chunks(DECODE_STEP) {
        step.extend_from_slice(window);
        step.retain(|byte| !byte.is_ascii_whitespace());
        let last = done + step.len() == data_len;
        // Padding may only end the payload, so earlier steps take whole groups
        // and must have none.
        let (engine, take) = if last {
            (&STANDARD_OPTIONAL_PAD, step.len())
        } else {
            (
                &base64::engine::general_purpose::STANDARD_NO_PAD,
                step.len() / 4 * 4,
            )
        };
        engine
            .decode_vec(&step[..take], &mut decoded)
            .map_err(|error| match error {
                DecodeError::InvalidByte(at, byte) => DecodeError::InvalidByte(done + at, byte),
                DecodeError::InvalidLastSymbol(at, byte) => {
                    DecodeError::InvalidLastSymbol(done + at, byte)
                }
                DecodeError::InvalidLength(n) => DecodeError::InvalidLength(done + n),
                // Padding that ends an earlier step: name its first "=", as a
                // decode of the whole input does.
                DecodeError::InvalidPadding if !last => {
                    let at = step[..take].iter().position(|&byte| byte == b'=');
                    DecodeError::InvalidByte(done + at.unwrap_or(0), b'=')
                }
                DecodeError::InvalidPadding => DecodeError::InvalidPadding,
            })?;
        step.drain(..take);
        done += take;
    }
    Ok(decoded)
}

fn over_budget(what: &str) -> String {
    format!("media fetch: {what}: exceeds the request media byte budget")
}

fn read_capped(mut reader: impl Read, budget: &ByteBudget, limit: u64) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 64 << 10];
    loop {
        let n = reader
            .read(&mut chunk)
            .map_err(|e| format!("media fetch: response read: {e}"))?;
        if n == 0 {
            return Ok(buf);
        }
        if limit != 0 && (buf.len() + n) as u64 > limit {
            return Err(format!("media fetch: response exceeds {limit} bytes"));
        }
        budget.charge_existing(n, "response")?;
        buf.extend_from_slice(&chunk[..n]);
    }
}

fn bypasses_proxy(host: &str, port: Option<u16>) -> bool {
    ["no_proxy", "NO_PROXY"]
        .iter()
        .find_map(|key| std::env::var(key).ok())
        .is_some_and(|list| no_proxy_matches(&list, host, port))
}

/// `NO_PROXY` semantics as `requests` implements them: comma-separated
/// entries; `*` matches everything; an IPv4 CIDR entry matches an IPv4 host in
/// that network (requests supports IPv4 networks only); a `host:port` entry
/// matches only that explicit port; otherwise an entry matches a host that
/// equals it or is a subdomain of it (leading dots ignored). Kept pure so it
/// is testable without mutating process-global env.
fn no_proxy_matches(no_proxy: &str, host: &str, port: Option<u16>) -> bool {
    no_proxy.split(',').any(|entry| {
        let entry = entry.trim().trim_start_matches('.').to_ascii_lowercase();
        if entry.is_empty() {
            return false;
        }
        if entry == "*" {
            return true;
        }
        if let Some((net, bits)) = parse_ipv4_cidr(&entry) {
            return host
                .parse::<std::net::Ipv4Addr>()
                .is_ok_and(|ip| in_ipv4_network(ip, net, bits));
        }
        let (entry_host, entry_port) = match entry.rsplit_once(':') {
            Some((h, p)) if p.bytes().all(|b| b.is_ascii_digit()) => (h, p.parse::<u16>().ok()),
            _ => (entry.as_str(), None),
        };
        if entry_port.is_some() && entry_port != port {
            return false;
        }
        host == entry_host || host.ends_with(&format!(".{entry_host}"))
    })
}

fn parse_ipv4_cidr(entry: &str) -> Option<(std::net::Ipv4Addr, u32)> {
    let (net, bits) = entry.split_once('/')?;
    Some((net.parse().ok()?, bits.parse().ok().filter(|b| *b <= 32)?))
}

fn in_ipv4_network(ip: std::net::Ipv4Addr, net: std::net::Ipv4Addr, bits: u32) -> bool {
    let mask = u32::MAX.checked_shl(32 - bits).unwrap_or(0);
    u32::from(ip) & mask == u32::from(net) & mask
}

fn http_get(source: &str, budget: &ByteBudget, policy: &MediaPolicy) -> Result<Vec<u8>, String> {
    let mut url = Url::parse(source).map_err(|_| "Invalid media URL")?;
    let timeout = policy.timeout.unwrap_or_else(|| {
        Duration::from_secs(
            std::env::var("REQUEST_TIMEOUT")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(3),
        )
    });
    let deadline = Instant::now()
        .checked_add(timeout)
        .ok_or("Invalid media timeout")?;
    for _ in 0..=5 {
        if !matches!(url.scheme(), "http" | "https") {
            return Err("Expected an HTTP(S) media URL".into());
        }
        let host = url
            .host_str()
            .ok_or("Missing media host")?
            .trim_matches(['[', ']'])
            .trim_end_matches('.');
        let listed = policy.domains.iter().any(|d| d == host);
        if !policy.domains.is_empty() && !listed {
            return Err("Media URL domain is not allowed".into());
        }
        let proxy_key = format!("{}_proxy", url.scheme());
        if !bypasses_proxy(host, url.port())
            && [
                &proxy_key[..],
                &proxy_key.to_ascii_uppercase(),
                "all_proxy",
                "ALL_PROXY",
            ]
            .iter()
            .any(|key| std::env::var(key).is_ok_and(|v| !v.is_empty()))
        {
            return Err("Pinned media connections require a direct route; configure NO_PROXY for the media origin".into());
        }
        let port = url.port_or_known_default().ok_or("Missing media port")?;
        let addresses: Vec<_> = (host, port)
            .to_socket_addrs()
            .map_err(|_| "Could not resolve media host")?
            .collect();
        if addresses.is_empty()
            || (!listed
                && !policy.allow_private
                && addresses.iter().any(|addr| !public_address(addr.ip())))
        {
            return Err("Media address is not permitted".into());
        }
        // This agent serves exactly one hop. TLS and Host use the original
        // URL while the connector receives only the approved socket addresses.
        let agent = ureq::AgentBuilder::new()
            .try_proxy_from_env(false)
            .redirects(0)
            .resolver(move |_: &str| Ok(addresses.clone()))
            .build();
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .ok_or("Media fetch timed out")?;
        let response = agent
            .get(url.as_str())
            .timeout(remaining)
            .call()
            .map_err(|e| match e {
                ureq::Error::Status(code, _) => format!("media fetch: HTTP {code}"),
                ureq::Error::Transport(t) => format!("media fetch: {}", t.kind()),
            })?;
        if matches!(response.status(), 301 | 302 | 303 | 307 | 308)
            && let Some(location) = response.header("Location")
        {
            url = url.join(location).map_err(|_| "Invalid media redirect")?;
            continue;
        }
        return read_capped(response.into_reader(), budget, policy.max_file_bytes);
    }
    Err("Too many media redirects".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_url_and_bare_base64_decode() {
        let b64 = base64::engine::general_purpose::STANDARD.encode(b"hello");
        assert_eq!(
            fetch_bytes(&format!("data:image/png;base64,{b64}")).unwrap(),
            b"hello"
        );
        assert_eq!(fetch_bytes(&b64).unwrap(), b"hello");
    }

    #[test]
    fn bad_base64_fails() {
        assert!(fetch_bytes("!!not-base64!!").is_err());
    }

    /// Line-wrapped, whitespace-padded or unpadded payloads decode, like the
    /// Python `_decode_bare_base64`, and the budget is left charged exactly.
    #[test]
    fn wrapped_or_unpadded_base64_decodes() {
        let raw: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
        let encoded = base64::engine::general_purpose::STANDARD.encode(&raw);
        assert!(encoded.ends_with('='));
        let wrap = |sep: &str| -> String {
            let lines: Vec<&str> = encoded
                .as_bytes()
                .chunks(76)
                .map(|line| std::str::from_utf8(line).unwrap())
                .collect();
            lines.join(sep) + sep
        };
        let variants = [
            ("lf", wrap("\n")),
            ("crlf", wrap("\r\n")),
            (
                "inner tab and space",
                format!("{}\t {}", &encoded[..40], &encoded[40..]),
            ),
            ("unpadded", encoded.trim_end_matches('=').to_string()),
            ("partial padding", encoded[..encoded.len() - 1].to_string()),
        ];
        for (name, variant) in &variants {
            for src in [format!("data:image/png;base64,{variant}"), variant.clone()] {
                let budget = ByteBudget::new(4096);
                let decoded = fetch_bytes_budgeted(&src, &budget)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                assert_eq!(decoded, raw, "{name}");
                assert_eq!(budget.remaining(), 4096 - raw.len() as u64, "{name}");
            }
        }
    }

    /// Only ASCII whitespace and padding are forgiven; any other character,
    /// inserted or in place of data, still fails and releases the reservation.
    #[test]
    fn other_non_base64_characters_stay_invalid() {
        let encoded = base64::engine::general_purpose::STANDARD.encode([7u8; 300]);
        let wrapped: String = (encoded.as_bytes().chunks(76))
            .map(|line| std::str::from_utf8(line).unwrap().to_owned() + "\n")
            .collect();
        // Past the first line break, so the whitespace retry reaches the character.
        let mid = 87;
        for base in [&encoded, &wrapped] {
            for junk in ["*", "-", "_", "%2B", "\u{b}", "\u{a0}"] {
                for rest in [mid, mid + junk.len()] {
                    let payload = format!("{}{junk}{}", &base[..mid], &base[rest..]);
                    let budget = ByteBudget::new(4096);
                    let err = fetch_bytes_budgeted(&payload, &budget).err().unwrap();
                    assert!(
                        err.starts_with("media fetch: base64 decode: "),
                        "{junk:?}: {err}"
                    );
                    // Not the line break that the strict decode stops at first.
                    assert!(!err.contains("Invalid symbol 10,"), "{junk:?}: {err}");
                    assert_eq!(budget.remaining(), 4096, "{junk:?}");
                }
            }
        }
        // A stripped length of 1 mod 4 is invalid whatever padding is added.
        assert!(fetch_bytes(&format!("{encoded}\nA")).is_err());
    }

    /// Two padded payloads joined by whitespace leave "=" mid-string once the
    /// whitespace is removed, and must still be rejected as invalid base64.
    #[test]
    fn whitespace_joined_payloads_stay_invalid() {
        let encoded = base64::engine::general_purpose::STANDARD.encode([7u8; 299]);
        assert!(encoded.ends_with('='));
        for payload in ["QQ== QQ==".to_string(), format!("{encoded}\n{encoded}")] {
            for src in [format!("data:image/png;base64,{payload}"), payload.clone()] {
                let budget = ByteBudget::new(4096);
                let err = fetch_bytes_budgeted(&src, &budget).err().unwrap();
                assert!(err.starts_with("media fetch: base64 decode: "), "{err}");
                assert_eq!(budget.remaining(), 4096);
            }
        }
    }

    /// A payload is charged what it decodes to, whatever its whitespace or
    /// padding, so it fits a budget of exactly that size. A wrapped payload's
    /// first estimate is reconciled, which leaves room for the next payload
    /// (Python: `test_inline_base64_is_charged_its_decoded_size`).
    #[test]
    fn inline_base64_is_charged_its_decoded_size() {
        for size in [1000, 1001, 1002] {
            let raw: Vec<u8> = (0..=255u8).cycle().take(size).collect();
            let plain = base64::engine::general_purpose::STANDARD.encode(&raw);
            let lf: String = (plain.as_bytes().chunks(76))
                .map(|line| std::str::from_utf8(line).unwrap().to_owned() + "\n")
                .collect();
            let encodings = [
                ("plain", plain.clone()),
                ("unpadded", plain.trim_end_matches('=').to_string()),
                ("lf", lf.clone()),
                ("crlf", lf.replace('\n', "\r\n")),
                (
                    "split padding",
                    format!(
                        "{}\n{}",
                        &plain[..plain.len() - 1],
                        &plain[plain.len() - 1..]
                    ),
                ),
            ];
            let size = size as u64;
            for (name, encoded) in &encodings {
                let src = format!("data:image/png;base64,{encoded}");
                let budget = ByteBudget::new(size);
                assert_eq!(fetch_bytes_budgeted(&src, &budget).unwrap(), raw, "{name}");
                assert_eq!(budget.remaining(), 0, "{name} {size}");
                let budget = ByteBudget::new(size - 1);
                let err = fetch_bytes_budgeted(&src, &budget).err().unwrap();
                assert!(err.contains("request media byte budget"), "{name}: {err}");
                assert_eq!(budget.remaining(), size - 1, "{name} {size}");
            }
            let budget = ByteBudget::new(2 * size);
            for _ in 0..2 {
                assert_eq!(fetch_bytes_budgeted(&lf, &budget).unwrap(), raw);
            }
            assert_eq!(budget.remaining(), 0, "two wrapped, {size}");
        }
    }

    /// A payload longer than one `DECODE_STEP` decodes, or fails with the error
    /// that decoding all of it at once without its whitespace gives, wherever
    /// padding or a bad character falls relative to the step boundaries.
    #[test]
    fn payloads_longer_than_a_step_match_a_whole_decode() {
        let raw: Vec<u8> = (0..3 * DECODE_STEP as u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        let encoded = base64::engine::general_purpose::STANDARD.encode(&raw);
        let wrap = |width: usize| -> String {
            (encoded.as_bytes().chunks(width))
                .map(|line| std::str::from_utf8(line).unwrap().to_owned() + "\r\n")
                .collect()
        };
        let mut payloads: Vec<String> = [76, DECODE_STEP - 1, DECODE_STEP + 1]
            .into_iter()
            .map(wrap)
            .collect();
        // A space after the first symbol leaves the first step 3 symbols past a
        // whole group, so these edits fall on both sides of where it stops.
        for at in DECODE_STEP - 8..DECODE_STEP + 4 {
            for edit in ["", "=", "==", "*", "QQ=="] {
                let edited = format!("{}{edit}{}", &encoded[..at], &encoded[at..]);
                payloads.push(format!("{} {}", &edited[..1], &edited[1..]));
            }
        }
        for payload in &payloads {
            let stripped: Vec<u8> = (payload.bytes())
                .filter(|byte| !byte.is_ascii_whitespace())
                .collect();
            let got = fetch_bytes(payload);
            // A length of 1 mod 4 skips the decode, as it did before steps.
            let whole = match stripped.len() % 4 {
                1 => Err(base64::DecodeError::InvalidLength(stripped.len())),
                _ => STANDARD_OPTIONAL_PAD.decode(&stripped),
            };
            match whole {
                Ok(whole) => assert_eq!(got.unwrap(), whole),
                Err(error) => assert_eq!(
                    got.err().unwrap(),
                    format!("media fetch: base64 decode: {error} (after removing whitespace)")
                ),
            }
        }
    }

    /// A payload cut off inside a group of 4 characters usually leaves unused
    /// bits set in its last character. The decoder rejects it, and Python's
    /// `_has_set_leftover_bits` does the same, so neither loads the part that arrived.
    #[test]
    fn cut_off_payloads_stay_invalid() {
        let mut raw: Vec<u8> = (0..=255u8).cycle().take(999).collect();
        raw.extend([0xff; 3]);
        let encoded = base64::engine::general_purpose::STANDARD.encode(&raw);
        assert!(encoded.ends_with("////"));
        let mut cuts = vec![
            encoded[..encoded.len() - 2].to_string(),
            encoded[..encoded.len() - 1].to_string(),
            "QU=".to_string(),
        ];
        let wrapped: Vec<String> = (cuts.iter())
            .map(|cut| {
                (cut.as_bytes().chunks(76))
                    .map(|line| std::str::from_utf8(line).unwrap().to_owned() + "\n")
                    .collect()
            })
            .collect();
        cuts.extend(wrapped);
        for cut in &cuts {
            for src in [format!("data:audio/wav;base64,{cut}"), cut.clone()] {
                let budget = ByteBudget::new(4096);
                let err = fetch_bytes_budgeted(&src, &budget).err().unwrap();
                assert!(err.starts_with("media fetch: base64 decode: "), "{err}");
                assert_eq!(budget.remaining(), 4096);
            }
        }
        // Complete unpadded payloads of both lengths have no bits set and decode.
        for (payload, raw) in [("QQ", &b"A"[..]), ("QUI", b"AB"), ("QQ\n", b"A")] {
            assert_eq!(fetch_bytes(payload).unwrap(), raw, "{payload:?}");
        }
    }

    #[test]
    fn missing_file_fails() {
        assert!(fetch_bytes("file:///definitely/not/here.jpg").is_err());
        assert!(fetch_bytes("/definitely/not/here.jpg").is_err());
    }

    #[test]
    fn trusted_local_reader_rejects_non_regular_files() {
        let err = fetch_with_policy("/dev/zero", &ByteBudget::new(1024), &MediaPolicy::default())
            .err()
            .unwrap();
        assert!(err.contains("not a regular file"), "{err}");
    }

    /// The convenience API keeps its 64 MiB budget, while a server request may
    /// supply a larger bounded allowance for already-resident inline media.
    #[test]
    fn inline_base64_uses_the_supplied_request_budget() {
        let encoded = "A".repeat((MAX_FETCH_BYTES / 3 * 4 + 8) as usize);
        let err = fetch_bytes(&encoded).err().unwrap();
        assert!(err.contains("exceeds"), "{err}");
        let decoded = fetch_bytes_budgeted(&encoded, &ByteBudget::new(MAX_FETCH_BYTES + 16))
            .expect("larger request budget admits inline media over the remote-fetch cap");
        assert!(decoded.len() as u64 > MAX_FETCH_BYTES);
    }

    #[test]
    fn base64_uses_the_callers_exact_budget() {
        let encoded = base64::engine::general_purpose::STANDARD.encode(b"a");
        assert_eq!(
            fetch_bytes_budgeted(&encoded, &ByteBudget::new(1)).unwrap(),
            b"a"
        );
        let err = fetch_bytes_budgeted(&encoded, &ByteBudget::new(0))
            .err()
            .unwrap();
        assert!(err.contains("request media byte budget"), "{err}");
    }

    /// One budget spans sources: each fits alone, the set does not.
    #[test]
    fn shared_budget_spans_sources() {
        let payload = base64::engine::general_purpose::STANDARD.encode([7u8; 4096]);
        let budget = ByteBudget::new(6144);
        assert_eq!(fetch_bytes_budgeted(&payload, &budget).unwrap().len(), 4096);
        let err = fetch_bytes_budgeted(&payload, &budget).err().unwrap();
        assert!(err.contains("request media byte budget"), "{err}");
    }

    /// Small local files consume exactly their size.
    #[test]
    fn exact_local_sizes_share_the_budget() {
        let path = std::env::temp_dir().join(format!("sglang-budget-{}", std::process::id()));
        std::fs::write(&path, [0u8; 1024]).unwrap();
        let src = path.display().to_string();
        let budget = ByteBudget::new(4 * 1024);
        for _ in 0..4 {
            assert_eq!(fetch_bytes_budgeted(&src, &budget).unwrap().len(), 1024);
        }
        std::fs::remove_file(&path).ok();
    }

    /// The per-source cap holds even under a larger shared budget.
    #[test]
    fn per_source_cap_survives_a_large_budget() {
        let budget = ByteBudget::new(MAX_FETCH_BYTES * 4);
        let err = read_capped(std::io::repeat(0), &budget, MAX_FETCH_BYTES)
            .err()
            .unwrap();
        assert!(err.contains(&format!("exceeds {MAX_FETCH_BYTES}")), "{err}");
    }

    /// `NO_PROXY` must bypass the proxy for exact hosts and subdomains but not
    /// for lookalike suffixes — sending an internal host to a corporate proxy
    /// is a silent failure that works fine on the Python path.
    #[test]
    fn no_proxy_matches_host_and_subdomains_only() {
        let list = " .internal ,localhost";
        assert!(no_proxy_matches(list, "images.internal", None));
        assert!(no_proxy_matches(list, "internal", None));
        assert!(no_proxy_matches(list, "localhost", None));
        assert!(!no_proxy_matches(list, "notinternal", None));
        assert!(!no_proxy_matches(list, "example.com", None));
        assert!(no_proxy_matches("*", "anything.example.com", None));
        // An empty or all-empty list must not bypass everything.
        assert!(!no_proxy_matches("", "example.com", None));
        assert!(!no_proxy_matches(" , ", "example.com", None));
    }

    /// IPv4 CIDR entries match IP-literal hosts, as `requests` does.
    #[test]
    fn no_proxy_matches_ipv4_cidr() {
        assert!(no_proxy_matches("10.0.0.0/8", "10.1.2.3", None));
        assert!(!no_proxy_matches("10.0.0.0/8", "11.1.2.3", None));
        assert!(no_proxy_matches("192.168.1.0/24", "192.168.1.77", Some(80)));
        assert!(!no_proxy_matches("192.168.1.0/24", "192.168.2.1", None));
        assert!(no_proxy_matches("0.0.0.0/0", "8.8.8.8", None));
        // CIDR entries never match hostnames.
        assert!(!no_proxy_matches("10.0.0.0/8", "example.com", None));
    }

    /// `host:port` entries match only that explicit port.
    #[test]
    fn no_proxy_matches_host_with_port() {
        assert!(no_proxy_matches("internal:8443", "internal", Some(8443)));
        assert!(!no_proxy_matches("internal:8443", "internal", Some(80)));
        assert!(!no_proxy_matches("internal:8443", "internal", None));
        assert!(no_proxy_matches(
            "internal:8443",
            "img.internal",
            Some(8443)
        ));
        // A port-free entry matches any port.
        assert!(no_proxy_matches("internal", "internal", Some(8443)));
    }

    /// End-to-end HTTP download against a local one-shot server, and the
    /// capped rejection of an oversized response.
    #[test]
    fn http_download_and_cap() {
        let serve = |body: Vec<u8>, content_length: u64| {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let handle = std::thread::spawn(move || {
                use std::io::{BufRead, Write};
                let (stream, _) = listener.accept().unwrap();
                let mut reader = std::io::BufReader::new(stream);
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap() > 2 {
                    line.clear(); // headers until the blank line
                }
                let mut stream = reader.into_inner();
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {content_length}\r\n\r\n"
                )
                .unwrap();
                stream.write_all(&body).unwrap();
            });
            (addr, handle)
        };

        let (addr, handle) = serve(b"tiny image".to_vec(), 10);
        assert_eq!(
            fetch_with_policy(
                &format!("http://{addr}/img.png"),
                &ByteBudget::new(MAX_FETCH_BYTES),
                &MediaPolicy {
                    allow_private: true,
                    ..Default::default()
                }
            )
            .unwrap(),
            b"tiny image"
        );
        handle.join().unwrap();

        // A response over the cap is rejected without buffering it all.
        let over = MAX_FETCH_BYTES + 2;
        let (addr, handle) = serve(vec![0u8; over as usize], over);
        let err = fetch_with_policy(
            &format!("http://{addr}/big.png"),
            &ByteBudget::new(MAX_FETCH_BYTES + 10),
            &MediaPolicy {
                allow_private: true,
                ..Default::default()
            },
        )
        .err()
        .unwrap();
        assert!(err.contains("exceeds"), "{err}");
        drop(handle); // server thread may die on the closed socket; don't join
    }
}
