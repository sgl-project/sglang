//! Request-body decompression: the port of Python
//! `http_request_decompression.py`. Gated on
//! `SGLANG_ENABLE_REQUEST_DECOMPRESSION`; a request whose `x-body-compressed`
//! header names the method (`x-body-compressed: zstd`) reaches every layer and
//! handler inside it with the decompressed body.

use std::io::Read;
use std::sync::Arc;

use axum::Router;
use axum::body::{Body, HttpBody as _};
use axum::extract::{OriginalUri, Request};
use axum::http::{HeaderValue, Method, StatusCode, Version, header};
use axum::middleware::Next;
use axum::response::Response;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::api_server::handlers::CoreHandle;
use crate::message::config::ServerArgs;
use crate::message::request::ReceivedBody;

const COMPRESSION_HEADER: &str = "x-body-compressed";

/// The most a zstd frame can expand: an RLE block, 4 bytes, decodes to at most
/// 128 KiB.
const MAX_ZSTD_EXPANSION: u64 = 32 * 1024;

/// Compressed bytes of known length buffered at once. Arbitrary; no evidence
/// this is the right budget.
const BUFFERED_BUDGET_KIB: u32 = 1 << 20;

/// Install the decompression middleware when `server_args` enables it;
/// identity otherwise.
pub(super) fn apply(app: Router, server_args: &ServerArgs) -> Router {
    if server_args.enable_request_decompression {
        with_decompression(
            app,
            Limits::new(python_executor_workers(), BUFFERED_BUDGET_KIB),
        )
    } else {
        app
    }
}

/// Keep each native `/generate` body the MM processor asks for as received
/// ([`ReceivedBody`]); installed outside the decompression, so the bytes and
/// their `x-body-compressed` header are the client's.
pub(super) fn keep_received_bodies(app: Router, core: CoreHandle) -> Router {
    app.layer(axum::middleware::from_fn(
        move |request: Request, next: Next| keep_received_body(core.clone(), request, next),
    ))
}

/// Only a direct `/generate`: a wrapper's rewritten one keeps its own
/// `OriginalUri`.
async fn keep_received_body(core: CoreHandle, request: Request, next: Next) -> Response {
    let generate = matches!(*request.method(), Method::POST | Method::PUT)
        && request.uri().path() == "/generate"
        && request
            .extensions()
            .get::<OriginalUri>()
            .is_some_and(|uri| uri.0.path() == "/generate");
    if !generate || !core.is_multimodal() {
        return next.run(request).await;
    }
    let processor = core.wait_mm_processor().await;
    let (mut parts, body) = request.into_parts();
    if !processor.keeps_received_body(&parts) {
        return next.run(Request::from_parts(parts, body)).await;
    }
    let bytes = match axum::body::to_bytes(body, usize::MAX).await {
        Ok(bytes) => bytes,
        Err(error) => return bad_request(format!("Failed to buffer the request body: {error}")),
    };
    let compression = parts.headers.get(COMPRESSION_HEADER).cloned();
    parts
        .extensions
        .insert(ReceivedBody::new(bytes.clone(), compression));
    next.run(Request::from_parts(parts, Body::from(bytes)))
        .await
}

/// Python decompresses on asyncio's default executor, so at most
/// `min(32, cpu_count + 4)` bodies at once; the rest wait for a thread.
fn python_executor_workers() -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .saturating_add(4)
        .min(32)
}

/// Bodies decompressing at once, and compressed bytes buffered at once, in KiB
/// because `acquire_many` takes a `u32`.
#[derive(Clone)]
struct Limits {
    decompressions: Arc<Semaphore>,
    buffered_kib: Arc<Semaphore>,
    budget_kib: u32,
}

impl Limits {
    fn new(decompressions: usize, budget_kib: u32) -> Self {
        Self {
            decompressions: Arc::new(Semaphore::new(decompressions)),
            buffered_kib: Arc::new(Semaphore::new(budget_kib as usize)),
            budget_kib,
        }
    }

    async fn decompression(&self) -> Result<OwnedSemaphorePermit, String> {
        self.decompressions
            .clone()
            .acquire_owned()
            .await
            .map_err(|error| error.to_string())
    }

    /// A body over the whole budget takes all of it rather than waiting forever.
    async fn reserve(&self, length: u64) -> Result<OwnedSemaphorePermit, String> {
        let kib = u32::try_from(length.div_ceil(1024)).unwrap_or(u32::MAX);
        self.buffered_kib
            .clone()
            .acquire_many_owned(kib.min(self.budget_kib))
            .await
            .map_err(|error| error.to_string())
    }
}

fn with_decompression(app: Router, limits: Limits) -> Router {
    app.layer(axum::middleware::from_fn(
        move |request: Request, next: Next| decompress_request_body(limits.clone(), request, next),
    ))
}

/// Like Python, only zstd is supported, the decompressed size is not capped
/// (libzstd's default decoder refuses only frames whose window exceeds
/// 128 MiB), an empty body stays empty, and the body is decompressed off the
/// async workers. Python's rejections are 400s with a plain-text body and no
/// content type.
async fn decompress_request_body(limits: Limits, request: Request, next: Next) -> Response {
    let Some(method) = request.headers().get(COMPRESSION_HEADER) else {
        return next.run(request).await;
    };
    if method != "zstd" {
        let method = String::from_utf8_lossy(method.as_bytes());
        return bad_request(format!(
            "unsupported x-body-compressed '{method}'; supported: ['zstd']"
        ));
    }

    let (mut parts, body) = request.into_parts();
    let body = match decompress_zstd(body, parts.version, &limits).await {
        Ok(body) => body,
        Err(error) => {
            tracing::warn!("request body decompress failed: {error}");
            return bad_request("decompress failed".to_owned());
        }
    };
    parts.headers.remove(COMPRESSION_HEADER);
    parts
        .headers
        .insert(header::CONTENT_LENGTH, HeaderValue::from(body.len()));
    next.run(Request::from_parts(parts, Body::from(body))).await
}

/// An HTTP/1 body of known length (hyper's, from `Content-Length`) reserves
/// its bytes before it is read. Any other body is read first: one of unknown
/// length cannot reserve, and an unread HTTP/2 stream holds the connection's
/// shared flow-control window, stalling the streams that would free the budget.
async fn decompress_zstd(body: Body, version: Version, limits: &Limits) -> Result<Vec<u8>, String> {
    let length = body.size_hint().exact();
    if length == Some(0) {
        return Ok(Vec::new());
    }
    let reserved = match length {
        Some(length) if version < Version::HTTP_2 => Some(limits.reserve(length).await?),
        _ => None,
    };
    let compressed = axum::body::to_bytes(body, usize::MAX)
        .await
        .map_err(|error| format!("reading the body: {error}"))?;
    if compressed.is_empty() {
        return Ok(Vec::new());
    }
    let permit = limits.decompression().await?;
    tokio::task::spawn_blocking(move || {
        let _held = (reserved, permit);
        decode_zstd(&compressed)
    })
    .await
    .map_err(|error| error.to_string())?
    .map_err(|error| error.to_string())
}

/// Sized to the frame's declared content size, as far as the compressed bytes
/// could expand, and trimmed after: the body holds no spare capacity.
///
/// Like Python's `stream_reader(...).read()`, a frame cut short yields what
/// decoded before the cut: a frame missing only its checksum is the whole
/// body, and a cut payload is left for the route to reject.
fn decode_zstd(compressed: &[u8]) -> std::io::Result<Vec<u8>> {
    let declared = zstd::zstd_safe::get_frame_content_size(compressed)
        .ok()
        .flatten()
        .unwrap_or(0);
    let bound = (compressed.len() as u64).saturating_mul(MAX_ZSTD_EXPANSION);
    let mut body = Vec::with_capacity(usize::try_from(declared.min(bound)).unwrap_or(0));
    // The decoder's only `UnexpectedEof` is the input ending mid-frame, and
    // `read_to_end` keeps the bytes decoded before it.
    if let Err(error) = zstd::stream::read::Decoder::with_buffer(compressed)?.read_to_end(&mut body)
        && error.kind() != std::io::ErrorKind::UnexpectedEof
    {
        return Err(error);
    }
    body.shrink_to_fit();
    Ok(body)
}

fn bad_request(message: String) -> Response {
    let mut response = Response::new(Body::from(message));
    *response.status_mut() = StatusCode::BAD_REQUEST;
    response
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::convert::Infallible;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll};
    use std::time::Duration;

    use axum::routing::post;
    use bytes::Bytes;
    use futures::StreamExt as _;
    use http_body::{Frame, SizeHint};
    use tower::ServiceExt;

    use super::*;

    const GENERATE: &[u8] =
        br#"{"input_ids":[1,2,3],"stream":false,"sampling_params":{"max_new_tokens":8}}"#;
    /// Python `zstandard` 0.25: `ZstdCompressor(write_checksum=True).compress(GENERATE)`.
    const GENERATE_WITH_CHECKSUM: &[u8] = b"\
        \x28\xb5\x2f\xfd\x24\x4b\x59\x02\x00\x7b\x22\x69\x6e\x70\x75\x74\x5f\x69\x64\x73\x22\
        \x3a\x5b\x31\x2c\x32\x2c\x33\x5d\x2c\x22\x73\x74\x72\x65\x61\x6d\x22\x3a\x66\x61\x6c\
        \x73\x65\x2c\x22\x73\x61\x6d\x70\x6c\x69\x6e\x67\x5f\x70\x61\x72\x61\x6d\x73\x22\x3a\
        \x7b\x22\x6d\x61\x78\x5f\x6e\x65\x77\x5f\x74\x6f\x6b\x65\x6e\x73\x22\x3a\x38\x7d\x7d\
        \xe2\x70\x1d\xda";
    /// `ZstdCompressor(write_checksum=False).compress(GENERATE)`.
    const GENERATE_WITHOUT_CHECKSUM: &[u8] = b"\
        \x28\xb5\x2f\xfd\x20\x4b\x59\x02\x00\x7b\x22\x69\x6e\x70\x75\x74\x5f\x69\x64\x73\x22\
        \x3a\x5b\x31\x2c\x32\x2c\x33\x5d\x2c\x22\x73\x74\x72\x65\x61\x6d\x22\x3a\x66\x61\x6c\
        \x73\x65\x2c\x22\x73\x61\x6d\x70\x6c\x69\x6e\x67\x5f\x70\x61\x72\x61\x6d\x73\x22\x3a\
        \x7b\x22\x6d\x61\x78\x5f\x6e\x65\x77\x5f\x74\x6f\x6b\x65\x6e\x73\x22\x3a\x38\x7d\x7d";
    /// `ZstdCompressor(write_checksum=True).compress(b'{"text":"' + b"x" * (3 << 17) + b'"}')`:
    /// three 128 KiB blocks, then the last block holding the 11 bytes left.
    const THREE_BLOCKS_WITH_CHECKSUM: &[u8] = b"\
        \x28\xb5\x2f\xfd\xa4\x0b\x00\x06\x00\x94\x00\x00\x50\x7b\x22\x74\x65\x78\x74\x22\x3a\
        \x22\x78\x01\x00\xf3\xff\x39\x40\x02\x02\x00\x10\x78\x02\x00\x10\x78\x59\x00\x00\x78\
        \x78\x78\x78\x78\x78\x78\x78\x78\x22\x7d\x61\x7d\xfe\x93";

    /// Each Python-produced frame decodes to what Python's middleware hands
    /// the route (`stream_reader(...).read()` on the same bytes), or fails with
    /// its `decompress failed` 400. A frame cut short keeps what decoded before
    /// the cut: without its checksum it is the whole body, and a cut payload is
    /// left for the route to reject as JSON.
    #[tokio::test]
    async fn cut_frames_decode_like_python() {
        let cut = |frame: &[u8], bytes: usize| frame[..frame.len() - bytes].to_vec();
        let three_blocks = [&br#"{"text":""#[..], &[b'x'; 3 << 17], br#""}"#].concat();
        let corrupt_checksum = [
            &GENERATE_WITH_CHECKSUM[..GENERATE_WITH_CHECKSUM.len() - 4],
            &[0; 4],
        ]
        .concat();
        // The frame, and the body Python's route sees (`None`: a 400).
        type Case<'a> = (&'a str, Vec<u8>, Option<&'a [u8]>);
        let cases: [Case; 14] = [
            ("checksum", GENERATE_WITH_CHECKSUM.to_vec(), Some(GENERATE)),
            (
                "no checksum",
                GENERATE_WITHOUT_CHECKSUM.to_vec(),
                Some(GENERATE),
            ),
            (
                "checksum cut",
                cut(GENERATE_WITH_CHECKSUM, 4),
                Some(GENERATE),
            ),
            (
                "half the checksum cut",
                cut(GENERATE_WITH_CHECKSUM, 2),
                Some(GENERATE),
            ),
            (
                "content cut",
                GENERATE_WITH_CHECKSUM[..GENERATE_WITH_CHECKSUM.len() / 2].to_vec(),
                Some(&GENERATE[..35]),
            ),
            (
                "header only",
                GENERATE_WITH_CHECKSUM[..6].to_vec(),
                Some(b""),
            ),
            (
                "second frame's checksum cut",
                [GENERATE_WITH_CHECKSUM, &cut(GENERATE_WITH_CHECKSUM, 4)].concat(),
                Some(&[GENERATE, GENERATE].concat()),
            ),
            (
                "second frame's header cut",
                [GENERATE_WITH_CHECKSUM, &GENERATE_WITH_CHECKSUM[..4]].concat(),
                Some(GENERATE),
            ),
            ("corrupt checksum", corrupt_checksum, None),
            (
                "trailing junk",
                [GENERATE_WITH_CHECKSUM, b"junk"].concat(),
                None,
            ),
            (
                "checksum cut, then junk",
                [&cut(GENERATE_WITH_CHECKSUM, 4), &b"junk"[..]].concat(),
                None,
            ),
            (
                "three blocks, checksum cut",
                cut(THREE_BLOCKS_WITH_CHECKSUM, 4),
                Some(&three_blocks),
            ),
            (
                "three blocks, last block cut",
                // The last block is stored raw: 5 of its 11 bytes arrive.
                cut(THREE_BLOCKS_WITH_CHECKSUM, 10),
                Some(&three_blocks[..(3 << 17) + 5]),
            ),
            (
                "three blocks, third block cut",
                cut(THREE_BLOCKS_WITH_CHECKSUM, 20),
                Some(&three_blocks[..2 << 17]),
            ),
        ];
        let app = echo_app(Limits::new(1, BUFFERED_BUDGET_KIB));
        for (case, frame, python) in cases {
            let request = Request::post("/echo")
                .header(COMPRESSION_HEADER, "zstd")
                .body(Body::from(frame))
                .unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            let status = response.status();
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let (expected_status, expected_body) = match python {
                Some(body) => (StatusCode::OK, body),
                None => (StatusCode::BAD_REQUEST, &b"decompress failed"[..]),
            };
            assert_eq!(status, expected_status, "{case}");
            assert!(body == expected_body, "{case}: {} bytes", body.len());
        }
    }

    fn echo_app(limits: Limits) -> Router {
        with_decompression(
            Router::new().route("/echo", post(|body: Bytes| async move { body })),
            limits,
        )
    }

    /// Hands out its chunks only when polled, like a socket, counting the bytes
    /// read; `exact` declares the length, as hyper does from `Content-Length`.
    struct LazyBody {
        chunks: VecDeque<Bytes>,
        remaining: u64,
        exact: bool,
        read: Arc<AtomicUsize>,
    }

    impl http_body::Body for LazyBody {
        type Data = Bytes;
        type Error = Infallible;

        fn poll_frame(
            mut self: Pin<&mut Self>,
            _: &mut Context<'_>,
        ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
            let chunk = self.chunks.pop_front();
            Poll::Ready(chunk.map(|chunk| {
                self.remaining -= chunk.len() as u64;
                self.read.fetch_add(chunk.len(), Ordering::Relaxed);
                Ok(Frame::data(chunk))
            }))
        }

        fn size_hint(&self) -> SizeHint {
            if self.exact {
                SizeHint::with_exact(self.remaining)
            } else {
                SizeHint::default()
            }
        }
    }

    /// A lazily read zstd request, and the count of its body bytes read.
    fn lazy_request(compressed: &[u8], exact: bool) -> (Request, Arc<AtomicUsize>) {
        let read = Arc::new(AtomicUsize::new(0));
        let body = LazyBody {
            chunks: compressed.chunks(256).map(Bytes::copy_from_slice).collect(),
            remaining: compressed.len() as u64,
            exact,
            read: read.clone(),
        };
        let request = Request::post("/echo")
            .header(COMPRESSION_HEADER, "zstd")
            .body(Body::new(body))
            .unwrap();
        (request, read)
    }

    async fn still_waiting(
        response: &mut tokio::task::JoinHandle<Result<Response, Infallible>>,
    ) -> bool {
        tokio::time::timeout(Duration::from_millis(200), response)
            .await
            .is_err()
    }

    async fn echoed(response: tokio::task::JoinHandle<Result<Response, Infallible>>) -> Bytes {
        let response = response.await.unwrap().unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap()
    }

    /// A direct `/generate` POST or PUT keeps its body as received, the
    /// compression header included, when the MM processor asks; the route
    /// still reads the decompressed body. Another route or method, a
    /// wrapper's rewritten `/generate`, or a request the processor declines
    /// keeps nothing.
    #[tokio::test]
    async fn generate_bodies_are_kept_as_received_when_the_processor_asks() {
        use crate::api_server::handlers::{CoreConfig, CoreHandle, CoreMetadata};
        use crate::message::request::MmData;
        use crate::multi_modality::worker::{MediaError, MmProcessOutput, MmProcessor};

        /// Asks for the body of a request with `x-keep`.
        struct Keeps;
        impl MmProcessor for Keeps {
            fn process(
                &self,
                _input_ids: crate::message::types::TokenIds,
                _mm: MmData,
            ) -> Result<MmProcessOutput, MediaError> {
                unreachable!("no request is processed")
            }
            fn keeps_received_body(&self, parts: &http::request::Parts) -> bool {
                parts.headers.contains_key("x-keep")
            }
        }

        let core = CoreHandle::new(
            flume::unbounded().0,
            flume::unbounded().0,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Vec::new(),
                multimodal: true,
                metadata: CoreMetadata::default(),
                metrics: None,
                request_log: None,
                peer_endpoints: Vec::new(),
                generate_validator: None,
                abort_hook: None,
            },
        );
        assert!(core.set_mm_processor(Arc::new(Keeps)));
        let echo = |request: Request| async move {
            let kept = request.extensions().get::<ReceivedBody>().cloned();
            let body = axum::body::to_bytes(request.into_body(), usize::MAX)
                .await
                .unwrap();
            let kept = kept.map(|kept| {
                (
                    kept.bytes().clone(),
                    kept.compression()
                        .map(|value| value.to_str().unwrap().to_owned()),
                )
            });
            axum::Json(serde_json::json!({
                "body": String::from_utf8(body.to_vec()).unwrap(),
                "kept": kept.map(|(bytes, compression)| (bytes.to_vec(), compression)),
            }))
        };
        let app = keep_received_bodies(
            with_decompression(
                Router::new()
                    .route("/generate", axum::routing::any(echo))
                    .route("/other", post(echo)),
                Limits::new(1, BUFFERED_BUDGET_KIB),
            ),
            core,
        );
        let compressed = zstd::bulk::compress(GENERATE, 3).unwrap();
        let send = |method: &str, uri: &str, keep: bool, original: Option<&str>| {
            let mut request = Request::builder()
                .method(method)
                .uri(uri)
                .header(COMPRESSION_HEADER, "zstd");
            if keep {
                request = request.header("x-keep", "1");
            }
            if let Some(original) = original {
                request = request.extension(OriginalUri(original.parse().unwrap()));
            }
            let request = request.body(Body::from(compressed.clone())).unwrap();
            let app = app.clone();
            async move {
                let response = app.oneshot(request).await.unwrap();
                let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                serde_json::from_slice::<serde_json::Value>(&body).unwrap()
            }
        };
        let generate = std::str::from_utf8(GENERATE).unwrap();
        for method in ["POST", "PUT"] {
            let echoed = send(method, "/generate", true, None).await;
            assert_eq!(echoed["body"], generate, "{method}");
            assert_eq!(
                echoed["kept"],
                serde_json::json!([compressed, "zstd"]),
                "{method}"
            );
        }
        for (method, uri, keep, original) in [
            ("POST", "/generate", false, None),
            ("GET", "/generate", true, None),
            ("POST", "/other", true, None),
            ("POST", "/generate", true, Some("/vertex_generate")),
        ] {
            let echoed = send(method, uri, keep, original).await;
            assert_eq!(echoed["body"], generate, "{method} {uri} {original:?}");
            assert!(
                echoed["kept"].is_null(),
                "{method} {uri} {original:?}: {echoed}"
            );
        }
    }

    /// A decompression past the limit waits for a permit instead of failing,
    /// with its body already read. A body declaring its content size decodes
    /// without spare capacity.
    #[tokio::test]
    async fn decompressions_past_the_limit_wait() {
        assert!((5..=32).contains(&python_executor_workers()));
        let payload = br#"{"text":"hello"}"#;
        let compressed = zstd::bulk::compress(payload, 3).unwrap();
        let decoded = decode_zstd(&compressed).unwrap();
        assert_eq!(
            (decoded.as_slice(), decoded.capacity()),
            (&payload[..], payload.len())
        );

        let limits = Limits::new(1, BUFFERED_BUDGET_KIB);
        let app = echo_app(limits.clone());
        let held = limits.decompression().await.unwrap();
        let (request, read) = lazy_request(&compressed, false);
        let mut response = tokio::spawn(app.oneshot(request));
        assert!(
            still_waiting(&mut response).await,
            "decompressed without a permit"
        );
        assert_eq!(read.load(Ordering::Relaxed), compressed.len());
        drop(held);
        assert_eq!(&echoed(response).await[..], payload);
    }

    /// A body of known length is read while it waits for a permit, but only
    /// within the byte budget; one larger than the whole budget takes all of it.
    #[tokio::test]
    async fn known_lengths_wait_on_the_byte_budget() {
        // About 1.5 KiB that zstd cannot shrink, against a 1 KiB budget.
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let large: Vec<u8> = (0..1500)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let small = br#"{"text":"hello"}"#;
        let large_frame = zstd::bulk::compress(&large, 3).unwrap();
        let small_frame = zstd::bulk::compress(small, 3).unwrap();
        assert!(large_frame.len() > 1024);

        let limits = Limits::new(1, 1);
        let app = echo_app(limits.clone());
        let held = limits.decompression().await.unwrap();
        let (request, large_read) = lazy_request(&large_frame, true);
        let mut large_response = tokio::spawn(app.clone().oneshot(request));
        assert!(still_waiting(&mut large_response).await);
        assert_eq!(large_read.load(Ordering::Relaxed), large_frame.len());

        let (request, small_read) = lazy_request(&small_frame, true);
        let mut small_response = tokio::spawn(app.oneshot(request));
        assert!(still_waiting(&mut small_response).await);
        assert_eq!(
            small_read.load(Ordering::Relaxed),
            0,
            "read past the budget"
        );

        drop(held);
        assert_eq!(&echoed(large_response).await[..], &large[..]);
        assert_eq!(&echoed(small_response).await[..], small);
    }

    /// `len` bytes zstd cannot shrink, and their frame.
    fn incompressible(len: usize) -> (Vec<u8>, Vec<u8>) {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15 ^ len as u64;
        let raw: Vec<u8> = (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let frame = zstd::bulk::compress(&raw, 1).unwrap();
        (raw, frame)
    }

    /// Bodies of unknown length that stall while every permit is free do not
    /// take those permits: a complete body behind them still decompresses.
    #[tokio::test]
    async fn stalled_unknown_lengths_hold_no_permit() {
        let limits = Limits::new(2, BUFFERED_BUDGET_KIB);
        let app = echo_app(limits);
        let frame = zstd::bulk::compress(br#"{"text":"hello"}"#, 3).unwrap();
        let mut stalled = Vec::new();
        for _ in 0..2 {
            let first = Bytes::copy_from_slice(&frame[..4]);
            let body = futures::stream::iter([Ok::<_, Infallible>(first)])
                .chain(futures::stream::pending());
            let request = Request::post("/echo")
                .header(COMPRESSION_HEADER, "zstd")
                .body(Body::from_stream(body))
                .unwrap();
            stalled.push(tokio::spawn(app.clone().oneshot(request)));
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        let (request, _) = lazy_request(&frame, true);
        let response = tokio::time::timeout(Duration::from_secs(5), app.oneshot(request))
            .await
            .expect("stalled uploads held every permit")
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        for upload in stalled {
            assert!(!upload.is_finished());
            upload.abort();
        }
    }

    /// Over h2c, a stream that would wait on the byte budget is still read, so
    /// it does not fill the shared connection window while the stream holding
    /// the budget on the same connection still has bytes to send.
    #[tokio::test]
    async fn h2_streams_waiting_on_the_budget_do_not_stall_the_connection() {
        const WINDOW: u32 = 1 << 20;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let http2 = crate::message::config::Http2Config {
            max_concurrent_streams: 8,
            initial_connection_window_size: WINDOW,
        };
        let app = echo_app(Limits::new(4, WINDOW / 1024));
        tokio::spawn(async move {
            super::super::connections::serve(
                listener,
                app,
                Some(&http2),
                None,
                std::future::pending(),
            )
            .await;
        });

        let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        let (client, connection) = h2::client::Builder::new()
            .max_send_buffer_size(4 << 20)
            .handshake::<_, Bytes>(tcp)
            .await
            .unwrap();
        tokio::spawn(async move {
            let _ = connection.await;
        });
        let mut client = client.ready().await.unwrap();
        let mut post = |frame: &[u8]| {
            let request = http::Request::post("http://t/echo")
                .header(COMPRESSION_HEADER, "zstd")
                .header(header::CONTENT_LENGTH, frame.len())
                .body(())
                .unwrap();
            client.send_request(request, false).unwrap()
        };

        // The holder declares more than the whole budget, so it takes all of it.
        let (holder_raw, holder_frame) = incompressible(3 << 19);
        let (waiter_raw, waiter_frame) = incompressible(WINDOW as usize);
        let (holder_response, mut holder) = post(&holder_frame);
        let half = holder_frame.len() / 2;
        holder
            .send_data(Bytes::copy_from_slice(&holder_frame[..half]), false)
            .unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        let (waiter_response, mut waiter) = post(&waiter_frame);
        waiter
            .send_data(Bytes::from(waiter_frame.clone()), true)
            .unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        holder
            .send_data(Bytes::copy_from_slice(&holder_frame[half..]), true)
            .unwrap();

        let read = |response: h2::client::ResponseFuture| async move {
            let response = response.await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let mut body = response.into_body();
            let mut bytes = Vec::new();
            while let Some(chunk) = body.data().await {
                let chunk = chunk.unwrap();
                let _ = body.flow_control().release_capacity(chunk.len());
                bytes.extend_from_slice(&chunk);
            }
            bytes
        };
        let (holder_echo, waiter_echo) = tokio::time::timeout(
            Duration::from_secs(10),
            futures::future::join(read(holder_response), read(waiter_response)),
        )
        .await
        .expect("the connection stalled");
        assert!(holder_echo == holder_raw);
        assert!(waiter_echo == waiter_raw);
    }
}
