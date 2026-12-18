//! Resolve I/O-backed media sources on the async API runtime, before MM dispatch.
//!
//! The MM worker pool is fixed, core-pinned CPU capacity: a slow image host — or
//! a file on a hanging network mount — must never occupy it, and a request's
//! images must download concurrently. Built-in sources use the server's media
//! policy and one whole-request byte budget. External processors may validate
//! requests and resolve their own URI schemes.
//!
//! Resolved bytes ride out-of-band as
//! [`crate::message::request::MmData::prefetched`], which
//! [`crate::multi_modality::payload::resolve_media_work`] swaps back in.
//!
//! Blocking fetches share one global bound, so hung reads cannot take over the
//! runtime's blocking pool, which other request work shares. A source the
//! processor already holds skips the bound, and the processor's deadline
//! covers the wait for a slot as well as the fetch.

use std::sync::{Arc, LazyLock};
use std::time::Instant;

use bytes::Bytes;
use sglang_mm::common::fetch::{ByteBudget, MediaPolicy, fetch_with_policy};
use tokio::sync::Semaphore;

use crate::api_server::core::metrics::observe_fetch_slot_wait;
use crate::message::request::{GenerateRequest, MmData, ProcessorFetch};
use crate::multi_modality::encoded::MmModality;
use crate::multi_modality::payload::{effective_byte_limit, io_sources};
use crate::multi_modality::worker::{MediaError, MmProcessor};

/// Global bound on concurrent blocking media fetches across all in-flight
/// requests; excess acquisitions queue on the semaphore without holding a
/// thread.
const MAX_CONCURRENT_FETCHES: usize = 32;
static PERMITS: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(MAX_CONCURRENT_FETCHES)));

/// Fill [`MmData::prefetched`] for every request, all fetches across the batch
/// concurrent. Any failure rejects the call: bad input is a 400 and a fault on
/// the server side (a processor's media backend, a panicking fetch) a 500, as
/// on the Python path.
///
/// `modality_limits` is `--limit-mm-data-per-request`, checked before a single
/// byte is fetched, in its configured order and with Python's message
/// (`TokenizerManager._validate_mm_limits`). Unset means no per-modality limit,
/// as in Python. Python has no fixed item cap, and neither does this.
///
/// The global [`sglang_mm::driver::max_request_bytes`] or a lower processor
/// limit is enforced while fetching. In `sglang_mm::driver::process` every
/// source would already be resident.
/// It bounds buffered media bytes regardless of the item count. The driver
/// keeps its own byte check as the backstop for callers without a prefetch
/// layer.
pub async fn prefetch_all(
    requests: &mut [GenerateRequest],
    modality_limits: &[(String, usize)],
    processor: Option<&Arc<dyn MmProcessor>>,
    policy: &MediaPolicy,
) -> Result<(), MediaError> {
    // The per-modality limits and the processor's check reject before a
    // single byte is fetched.
    let plan = |mm: Option<&MmData>,
                ids: Option<&[i64]>|
     -> Result<Vec<(String, MmModality)>, MediaError> {
        let Some(mm) = mm else {
            return Ok(Vec::new());
        };
        let modalities = [
            (MmModality::Image, &mm.image_data),
            (MmModality::Video, &mm.video_data),
            (MmModality::Audio, &mm.audio_data),
        ];
        for (limit_name, limit) in modality_limits {
            let Some((name, items)) = modalities
                .iter()
                .map(|&(modality, items)| (modality_name(modality), items))
                .find(|(name, _)| name == limit_name)
            else {
                continue;
            };
            let count = items.len();
            if count > *limit {
                let display = name[..1].to_uppercase() + &name[1..];
                return Err(MediaError::Client(format!(
                    "{display} count {count} exceeds limit {limit} per request."
                )));
            }
        }
        if let Some(processor) = processor {
            processor
                .check_media_with_prompt(mm, ids)
                .map_err(MediaError::Client)?;
            if processor.resolves_media(mm) {
                return Ok(Vec::new());
            }
        }
        Ok(modalities
            .iter()
            .flat_map(|&(modality, items)| {
                io_sources(items)
                    .into_iter()
                    .map(move |source| (source, modality))
            })
            .collect())
    };
    let plans = requests
        .iter()
        .map(|r| plan(r.mm.as_deref(), r.input_ids.as_deref()))
        .collect::<Result<Vec<_>, MediaError>>()?;
    let byte_limit = effective_byte_limit(processor.and_then(|p| p.media_byte_limit()))?;
    let fetches = plans.into_iter().map(|sources| async {
        let started = Instant::now();
        let fetched =
            fetch_ordered(sources, byte_limit, processor.cloned(), &PERMITS, policy).await?;
        Ok::<_, MediaError>((fetched, started.elapsed()))
    });
    let fetched = futures::future::try_join_all(fetches).await?;
    for (req, (fetched, elapsed)) in requests.iter_mut().zip(fetched) {
        let Some(mm) = req.mm.as_mut() else {
            continue;
        };
        mm.admission.prefetch = elapsed;
        mm.admission.processor_fetches = fetched
            .iter()
            .filter_map(|source| source.by_processor)
            .collect();
        mm.prefetched = fetched.into_iter().map(|source| source.bytes).collect();
    }
    Ok(())
}

/// One resolved source, and its timing when the processor fetched it.
struct Fetched {
    bytes: Bytes,
    by_processor: Option<ProcessorFetch>,
}

/// The modality's name as `--limit-mm-data-per-request` keys it.
fn modality_name(modality: MmModality) -> &'static str {
    match modality {
        MmModality::Image => "image",
        MmModality::Video => "video",
        MmModality::Audio => "audio",
    }
}

/// Fetch sources in request order with shared byte and concurrency limits.
/// A processor's deadline covers both queue time and blocking I/O.
async fn fetch_ordered(
    sources: Vec<(String, MmModality)>,
    total_bytes: u64,
    processor: Option<Arc<dyn MmProcessor>>,
    permits: &Arc<Semaphore>,
    policy: &MediaPolicy,
) -> Result<Vec<Fetched>, MediaError> {
    let budget = Arc::new(ByteBudget::new(total_bytes));
    futures::future::try_join_all(sources.into_iter().map(|(src, modality)| {
        let budget = Arc::clone(&budget);
        let builtin = src.starts_with('/')
            || src.starts_with("file://")
            || src.starts_with("http://")
            || src.starts_with("https://");
        let policy = policy.clone();
        let processor = processor.clone();
        async move {
            if !builtin && let Some(processor) = &processor {
                let started = Instant::now();
                if let Some(bytes) = processor.cached_media(&src, modality, &budget) {
                    return Ok(Fetched {
                        by_processor: Some(ProcessorFetch {
                            started,
                            elapsed: started.elapsed(),
                            bytes: bytes.len(),
                        }),
                        bytes,
                    });
                }
            }
            let deadline = processor
                .as_ref()
                .and_then(|processor| processor.media_fetch_deadline());
            let source = src.clone();
            // Blocking I/O: parks a lazily-spawned blocking-pool thread, never
            // an API worker. Those threads are pinned round-robin over the api
            // core set (see `on_thread_start` in `runtime::start`) — off the
            // CPU-bound stages, and mostly I/O-parked, so sharing is fine.
            let fetch = run_blocking_bounded(Arc::clone(permits), move || {
                if !builtin && let Some(processor) = processor {
                    let started = Instant::now();
                    if let Some(bytes) = processor.fetch_media(&src, modality, &budget)? {
                        let by_processor = ProcessorFetch {
                            started,
                            elapsed: started.elapsed(),
                            bytes: bytes.len(),
                        };
                        return Ok(Fetched {
                            bytes,
                            by_processor: Some(by_processor),
                        });
                    }
                }
                let fetched = if builtin {
                    fetch_with_policy(&src, &budget, &policy)
                } else {
                    Err(format!("media fetch: unsupported URI: {src}"))
                };
                let bytes = fetched.map(Bytes::from).map_err(MediaError::Client)?;
                Ok(Fetched {
                    bytes,
                    by_processor: None,
                })
            });
            // Past the deadline the request fails; a fetch already running
            // finishes on its own, keeping its permit, and its result is
            // dropped.
            let joined = match deadline {
                None => fetch.await,
                Some(deadline) => tokio::time::timeout(deadline, fetch).await.map_err(|_| {
                    MediaError::Server(format!(
                        "Error while loading data {source}: fetch timed out after {deadline:?}"
                    ))
                })?,
            };
            joined.map_err(MediaError::Server)?
        }
    }))
    .await
}

/// A fetch waiting for a slot since its instant. The wait is observed when
/// this drops: once the slot is taken, or when the fetch is dropped first (its
/// deadline, a failed sibling, a gone client), so waits that end in a
/// timeout count too.
struct SlotWait(tokio::time::Instant);

impl Drop for SlotWait {
    fn drop(&mut self) {
        observe_fetch_slot_wait(self.0.elapsed());
    }
}

async fn run_blocking_bounded<F, T>(permits: Arc<Semaphore>, work: F) -> Result<T, String>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    let waiting = SlotWait(tokio::time::Instant::now());
    let permit = permits
        .acquire_owned()
        .await
        .expect("semaphore never closed");
    drop(waiting);
    tokio::task::spawn_blocking(move || {
        // Keep the permit with the blocking operation: dropping the async
        // caller cannot make uncancellable work disappear from the bound.
        let _permit = permit;
        work()
    })
    .await
    .map_err(|e| format!("media prefetch: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_policy() -> MediaPolicy {
        MediaPolicy {
            domains: vec!["127.0.0.1".into()],
            ..Default::default()
        }
    }
    use crate::message::multimodal::MmItem;

    fn src(s: impl Into<String>) -> MmItem {
        MmItem::Source(s.into())
    }

    async fn fetch_for_test(
        sources: Vec<String>,
        total_bytes: u64,
    ) -> Result<Vec<Bytes>, MediaError> {
        let sources = sources
            .into_iter()
            .map(|source| (source, MmModality::Image))
            .collect();
        let fetched =
            fetch_ordered(sources, total_bytes, None, &PERMITS, &fixture_policy()).await?;
        Ok(fetched.into_iter().map(|source| source.bytes).collect())
    }

    fn serve(bodies: Vec<Vec<u8>>) -> std::net::SocketAddr {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for body in bodies {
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
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(&body).unwrap();
            }
        });
        addr
    }

    fn mm_request(image_data: Vec<MmItem>) -> GenerateRequest {
        GenerateRequest {
            mm: Some(Box::new(MmData {
                image_data,
                ..Default::default()
            })),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn mixed_modalities_preserve_image_video_audio_order() {
        let base = std::env::temp_dir().join(format!("sglang-prefetch-mm-{}", std::process::id()));
        std::fs::create_dir_all(&base).unwrap();
        let paths = [base.join("image"), base.join("video"), base.join("audio")];
        for (path, body) in
            paths
                .iter()
                .zip([b"image".as_ref(), b"video".as_ref(), b"audio".as_ref()])
        {
            std::fs::write(path, body).unwrap();
        }
        let mut requests = vec![GenerateRequest {
            mm: Some(Box::new(MmData {
                image_data: vec![src(paths[0].display().to_string())],
                video_data: vec![src(paths[1].display().to_string())],
                audio_data: vec![src(paths[2].display().to_string())],
                ..Default::default()
            })),
            ..Default::default()
        }];
        prefetch_all(&mut requests, &[], None, &fixture_policy())
            .await
            .unwrap();
        std::fs::remove_dir_all(base).ok();
        let fetched = &requests[0].mm.as_ref().unwrap().prefetched;
        assert_eq!(
            fetched.iter().map(Bytes::as_ref).collect::<Vec<_>>(),
            vec![b"image".as_ref(), b"video".as_ref(), b"audio".as_ref()]
        );
    }

    /// URLs and file paths resolve concurrently into `prefetched` in source
    /// order; CPU-only sources and mm-free requests are untouched.
    #[tokio::test]
    async fn resolves_io_sources() {
        let addr = serve(vec![b"one".to_vec(), b"two".to_vec()]);
        let path = std::env::temp_dir().join(format!("sglang-prefetch-{}", std::process::id()));
        std::fs::write(&path, b"zzz").unwrap();
        let mut requests = vec![
            mm_request(vec![
                src(format!("http://{addr}/a.png")),
                src("data:image/png;base64,x"),
                src(format!("http://{addr}/b.png")),
                src(path.display().to_string()),
            ]),
            GenerateRequest::default(),
        ];
        prefetch_all(&mut requests, &[], None, &fixture_policy())
            .await
            .unwrap();
        std::fs::remove_file(&path).ok();
        let fetched = &requests[0].mm.as_ref().unwrap().prefetched;
        // The one-shot server answers in accept order, so contents may swap
        // between the two URLs; all three bodies must arrive.
        let mut got: Vec<&[u8]> = fetched.iter().map(|b| b.as_ref()).collect();
        got.sort();
        assert_eq!(got, vec![b"one".as_ref(), b"two".as_ref(), b"zzz".as_ref()]);
        assert!(requests[1].mm.is_none());
    }

    /// Every JPEG's base64 starts "/9j/": a '/' source that names no file
    /// decodes as bare base64, as in Python.
    #[tokio::test]
    async fn slash_leading_base64_decodes_when_no_file_exists() {
        let fetched = fetch_for_test(vec!["/9j/4A==".into()], MAX_REQUEST_BYTES).await;
        assert_eq!(
            fetched.unwrap(),
            [Bytes::from_static(&[0xFF, 0xD8, 0xFF, 0xE0])]
        );
    }

    #[tokio::test]
    async fn failed_download_rejects() {
        let mut requests = vec![mm_request(vec![src("http://127.0.0.1:1/nope.png")])];
        let err = prefetch_all(&mut requests, &[], None, &fixture_policy())
            .await
            .err()
            .unwrap();
        assert!(
            matches!(&err, MediaError::Client(message) if message.contains("media fetch")),
            "{err:?}"
        );
    }

    /// Serves `custom://` sources, each in [`CUSTOM_FETCH_TIME`] (or fails
    /// them, by name), rejects audio before any fetch, and leaves every other
    /// source to the built-in fetcher.
    struct CustomScheme;

    impl MmProcessor for CustomScheme {
        fn process(
            &self,
            _input_ids: crate::message::types::TokenIds,
            _mm: MmData,
        ) -> Result<crate::multi_modality::worker::MmProcessOutput, MediaError> {
            unreachable!("prefetch never processes")
        }

        fn check_media(&self, mm: &MmData) -> Result<(), String> {
            match mm.audio_data.is_empty() {
                true => Ok(()),
                false => Err("no audio".into()),
            }
        }

        fn fetch_media(
            &self,
            source: &str,
            modality: MmModality,
            budget: &ByteBudget,
        ) -> Result<Option<Bytes>, MediaError> {
            match source.strip_prefix("custom://") {
                None => Ok(None),
                Some("client") => Err(MediaError::Client("bad media".into())),
                Some("server") => Err(MediaError::Server("backend down".into())),
                Some("panic") => panic!("fetch panicked"),
                Some(name) => {
                    std::thread::sleep(CUSTOM_FETCH_TIME);
                    let bytes = Bytes::from(format!("{modality:?}:{name}"));
                    budget
                        .charge_existing(bytes.len(), source)
                        .map_err(MediaError::Client)?;
                    Ok(Some(bytes))
                }
            }
        }
    }

    /// How long [`CustomScheme`] takes to fetch one of its URIs.
    const CUSTOM_FETCH_TIME: std::time::Duration = std::time::Duration::from_millis(10);

    /// A processor's URIs resolve in request order beside built-in sources;
    /// its failures keep their class, a scheme nobody serves is a client error
    /// and a panicking fetch a server error; `check_media` rejects before any
    /// fetch.
    #[tokio::test]
    async fn processor_hooks_check_and_fetch_media() {
        let processor: Arc<dyn MmProcessor> = Arc::new(CustomScheme);
        let path =
            std::env::temp_dir().join(format!("sglang-prefetch-hook-{}", std::process::id()));
        std::fs::write(&path, b"zzz").unwrap();
        let mut requests = vec![GenerateRequest {
            mm: Some(Box::new(MmData {
                image_data: vec![
                    src("custom://a"),
                    src("aGk="),
                    src(path.display().to_string()),
                ],
                video_data: vec![src("custom://b")],
                ..Default::default()
            })),
            ..Default::default()
        }];
        prefetch_all(&mut requests, &[], Some(&processor), &fixture_policy())
            .await
            .unwrap();
        std::fs::remove_file(&path).ok();
        let mm = requests[0].mm.as_ref().unwrap();
        assert_eq!(
            mm.prefetched.iter().map(Bytes::as_ref).collect::<Vec<_>>(),
            vec![b"Image:a".as_ref(), b"zzz".as_ref(), b"Video:b".as_ref()]
        );
        // Only the processor's own fetches are timed, in source order; the
        // request's prefetch covers them all.
        let fetches = &mm.admission.processor_fetches;
        assert_eq!(
            fetches.iter().map(|fetch| fetch.bytes).collect::<Vec<_>>(),
            [7, 7]
        );
        assert!(
            fetches
                .iter()
                .all(|fetch| fetch.elapsed >= CUSTOM_FETCH_TIME)
        );
        assert!(mm.admission.prefetch >= CUSTOM_FETCH_TIME);
        assert!(mm.admission.queued_at.is_none());

        let unsupported =
            |source: &str| MediaError::Client(format!("media fetch: unsupported URI: {source}"));
        for (source, processor, expected) in [
            (
                "custom://client",
                Some(&processor),
                MediaError::Client("bad media".into()),
            ),
            (
                "custom://server",
                Some(&processor),
                MediaError::Server("backend down".into()),
            ),
            ("other://x", Some(&processor), unsupported("other://x")),
            ("custom://a", None, unsupported("custom://a")),
        ] {
            let mut requests = vec![mm_request(vec![src(source)])];
            let err = prefetch_all(&mut requests, &[], processor, &fixture_policy())
                .await
                .err()
                .unwrap();
            assert_eq!(err, expected, "{source}");
        }
        let mut requests = vec![mm_request(vec![src("custom://panic")])];
        let err = prefetch_all(&mut requests, &[], Some(&processor), &fixture_policy())
            .await
            .err()
            .unwrap();
        assert!(
            matches!(&err, MediaError::Server(message) if message.starts_with("media prefetch")),
            "{err:?}"
        );

        // A failing fetch would prove the check ran after fetching started.
        let mut requests = vec![GenerateRequest {
            mm: Some(Box::new(MmData {
                image_data: vec![src("custom://server")],
                audio_data: vec![src("custom://server")],
                ..Default::default()
            })),
            ..Default::default()
        }];
        let err = prefetch_all(&mut requests, &[], Some(&processor), &fixture_policy())
            .await
            .err()
            .unwrap();
        assert_eq!(err, MediaError::Client("no audio".into()));
    }

    /// A processor that resolves its media itself is checked as any other,
    /// then fetches none of it.
    #[tokio::test]
    async fn media_the_processor_resolves_is_checked_but_not_fetched() {
        struct Resolving;
        impl MmProcessor for Resolving {
            fn process(
                &self,
                _input_ids: crate::message::types::TokenIds,
                _mm: MmData,
            ) -> Result<crate::multi_modality::worker::MmProcessOutput, MediaError> {
                unreachable!("prefetch never processes")
            }
            fn check_media(&self, mm: &MmData) -> Result<(), String> {
                CustomScheme.check_media(mm)
            }
            fn resolves_media(&self, _mm: &MmData) -> bool {
                true
            }
        }
        let processor: Arc<dyn MmProcessor> = Arc::new(Resolving);
        // Fetched, the source would fail the request.
        let mut requests = vec![mm_request(vec![src("http://127.0.0.1:1/nope.png")])];
        prefetch_all(&mut requests, &[], Some(&processor), &fixture_policy())
            .await
            .unwrap();
        assert!(requests[0].mm.as_ref().unwrap().prefetched.is_empty());

        let mut requests = vec![GenerateRequest {
            mm: Some(Box::new(MmData {
                audio_data: vec![src("http://127.0.0.1:1/nope.wav")],
                ..Default::default()
            })),
            ..Default::default()
        }];
        let err = prefetch_all(&mut requests, &[], Some(&processor), &fixture_policy())
            .await
            .err()
            .unwrap();
        assert_eq!(err, MediaError::Client("no audio".into()));
    }

    /// Holds every `custom://hung` fetch until released, failing the request
    /// at [`HUNG_DEADLINE`], and serves `custom://cached` without a blocking
    /// fetch (its blocking fetch, unused, would serve it too).
    #[derive(Default)]
    struct Hung {
        started: std::sync::atomic::AtomicUsize,
        released: std::sync::Mutex<bool>,
        release: std::sync::Condvar,
    }

    const HUNG_DEADLINE: std::time::Duration = std::time::Duration::from_millis(200);

    impl Hung {
        async fn wait_started(&self, n: usize) {
            while self.started.load(std::sync::atomic::Ordering::SeqCst) < n {
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
        }
    }

    /// Releases the hung fetches when dropped, so a failing test's runtime
    /// does not wait on their threads forever.
    struct Release(Arc<Hung>);

    impl Drop for Release {
        fn drop(&mut self) {
            *self.0.released.lock().unwrap() = true;
            self.0.release.notify_all();
        }
    }

    impl MmProcessor for Hung {
        fn process(
            &self,
            _input_ids: crate::message::types::TokenIds,
            _mm: MmData,
        ) -> Result<crate::multi_modality::worker::MmProcessOutput, MediaError> {
            unreachable!("prefetch never processes")
        }

        fn cached_media(
            &self,
            source: &str,
            _modality: MmModality,
            _budget: &ByteBudget,
        ) -> Option<Bytes> {
            (source == "custom://cached").then(|| Bytes::from_static(b"cached"))
        }

        fn fetch_media(
            &self,
            source: &str,
            _modality: MmModality,
            _budget: &ByteBudget,
        ) -> Result<Option<Bytes>, MediaError> {
            match source {
                "custom://cached" => Ok(Some(Bytes::from_static(b"cached"))),
                "custom://hung" => {
                    self.started
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let released = self.released.lock().unwrap();
                    drop(self.release.wait_while(released, |released| !*released));
                    Ok(Some(Bytes::from_static(b"late")))
                }
                _ => Ok(None),
            }
        }

        fn media_fetch_deadline(&self) -> Option<std::time::Duration> {
            Some(HUNG_DEADLINE)
        }
    }

    /// With every permit held by a hung fetch, a source the processor holds
    /// still resolves; uncached sources queued behind the hung fetches fail
    /// at the deadline instead of waiting forever, and never start, so no
    /// more than [`MAX_CONCURRENT_FETCHES`] fetch threads are parked.
    #[tokio::test(flavor = "multi_thread")]
    async fn hung_fetches_hold_every_permit_but_not_cached_sources_or_the_deadline() {
        let hung = Arc::new(Hung::default());
        let _release = Release(Arc::clone(&hung));
        let processor: Arc<dyn MmProcessor> = hung.clone();
        let permits = Arc::new(Semaphore::new(MAX_CONCURRENT_FETCHES));
        let fetch = |source: String| {
            let processor = Arc::clone(&processor);
            let permits = Arc::clone(&permits);
            tokio::spawn(async move {
                let sources = vec![(source, MmModality::Image)];
                let fetched = fetch_ordered(
                    sources,
                    u64::MAX,
                    Some(processor),
                    &permits,
                    &fixture_policy(),
                )
                .await?;
                Ok::<_, MediaError>(fetched.into_iter().map(|f| f.bytes).collect::<Vec<_>>())
            })
        };
        let hung_requests = (0..MAX_CONCURRENT_FETCHES + 8)
            .map(|_| fetch("custom://hung".into()))
            .collect::<Vec<_>>();
        hung.wait_started(MAX_CONCURRENT_FETCHES).await;

        let path =
            std::env::temp_dir().join(format!("sglang-prefetch-queued-{}", std::process::id()));
        std::fs::write(&path, b"zzz").unwrap();
        let queued = fetch(path.display().to_string());
        let cached = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            fetch("custom://cached".into()),
        )
        .await
        .expect("a cached source waited for a permit")
        .unwrap();
        assert_eq!(cached, Ok(vec![Bytes::from_static(b"cached")]));

        let timed_out = |source: &str| {
            Err(MediaError::Server(format!(
                "Error while loading data {source}: fetch timed out after {HUNG_DEADLINE:?}"
            )))
        };
        let within = |request| tokio::time::timeout(std::time::Duration::from_secs(5), request);
        let queued = within(queued)
            .await
            .expect("a queued fetch outlived its deadline");
        std::fs::remove_file(&path).ok();
        assert_eq!(queued.unwrap(), timed_out(&path.display().to_string()));
        for request in hung_requests {
            let error = within(request)
                .await
                .expect("a hung fetch outlived its deadline");
            assert_eq!(error.unwrap(), timed_out("custom://hung"));
        }
        assert_eq!(
            hung.started.load(std::sync::atomic::Ordering::SeqCst),
            MAX_CONCURRENT_FETCHES
        );
    }

    /// Without `--limit-mm-data-per-request`, a request with far more items
    /// than the old fixed cap (64) is fetched in full, as Python serves it.
    #[tokio::test]
    async fn items_beyond_the_old_cap_are_fetched_without_a_limit() {
        let n = 200;
        let path =
            std::env::temp_dir().join(format!("sglang-prefetch-many-{}", std::process::id()));
        std::fs::write(&path, b"img").unwrap();
        let mut requests = vec![mm_request(
            (0..n).map(|_| src(path.display().to_string())).collect(),
        )];
        let fetched = prefetch_all(&mut requests, &[], None, &fixture_policy()).await;
        std::fs::remove_file(&path).ok();
        fetched.unwrap();
        assert_eq!(requests[0].mm.as_ref().unwrap().prefetched.len(), n);
    }

    /// `--limit-mm-data-per-request` matches Python `_validate_mm_limits`: a
    /// count at the limit passes, the first over-limit modality in configured
    /// order is reported with Python's message, and nothing is fetched.
    #[tokio::test]
    async fn per_modality_limits_match_python_before_fetching() {
        let request = || GenerateRequest {
            mm: Some(Box::new(MmData {
                image_data: vec![
                    src("/definitely/not/here-0.png"),
                    src("/definitely/not/here-1.png"),
                ],
                video_data: vec![
                    src("/definitely/not/here-0.mp4"),
                    src("/definitely/not/here-1.mp4"),
                ],
                ..Default::default()
            })),
            ..Default::default()
        };
        let owned = |pairs: &[(&str, usize)]| -> Vec<(String, usize)> {
            pairs.iter().map(|(m, n)| ((*m).to_owned(), *n)).collect()
        };
        for (limits, expected) in [
            (
                owned(&[("video", 1), ("image", 1)]),
                "Video count 2 exceeds limit 1 per request.",
            ),
            (
                owned(&[("audio", 0), ("image", 1), ("video", 1)]),
                "Image count 2 exceeds limit 1 per request.",
            ),
        ] {
            let mut requests = vec![request()];
            let err = prefetch_all(&mut requests, &limits, None, &fixture_policy())
                .await
                .err()
                .unwrap();
            assert_eq!(err, MediaError::Client(expected.into()));
            assert!(requests[0].mm.as_ref().unwrap().prefetched.is_empty());
        }

        // At the limit the request passes the count check and reaches fetching.
        let mut requests = vec![request()];
        let err = prefetch_all(
            &mut requests,
            &owned(&[("image", 2)]),
            None,
            &fixture_policy(),
        )
        .await
        .err()
        .unwrap();
        assert!(
            matches!(&err, MediaError::Client(message) if message.contains("media fetch")),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn native_audio_checks_supplied_ids_before_fetching_a_plain_ref() {
        use crate::message::config::MmSpec;
        use crate::multi_modality::worker::MmContext;

        let ctx = MmContext::new(MmSpec::qwen3_asr(2, 1, 3, 64, 480_000), None).unwrap();
        // Each fetch consumes the next response. The refused prompt must consume neither.
        let addr = serve(vec![b"first".to_vec(), b"second".to_vec()]);
        let request = |input_ids: Option<Vec<i64>>| GenerateRequest {
            text: input_ids.is_none().then(|| "text prompt".into()),
            input_ids,
            mm: Some(Box::new(MmData {
                audio_data: vec![MmItem::Ref {
                    url: format!("http://{addr}/audio.wav"),
                    hints: Default::default(),
                }],
                ..Default::default()
            })),
            ..Default::default()
        };
        let mut invalid = [request(Some(vec![7]))];
        let error = prefetch_all(&mut invalid, &[], Some(&ctx.processor), &fixture_policy())
            .await
            .unwrap_err();
        assert!(matches!(error, MediaError::Client(message) if message.contains("placeholder")));

        for (ids, expected) in [(Some(vec![1, 2, 3]), &b"first"[..]), (None, &b"second"[..])] {
            let mut valid = [request(ids)];
            prefetch_all(&mut valid, &[], Some(&ctx.processor), &fixture_policy())
                .await
                .unwrap();
            assert_eq!(valid[0].mm.as_ref().unwrap().prefetched, [expected]);
        }
    }

    #[tokio::test]
    async fn builtin_audio_budget_caps_unfinished_stream_without_content_length() {
        use crate::message::config::MmSpec;
        use crate::multi_modality::worker::MmContext;
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        const CAP: usize = 64;
        let ctx = MmContext::new(MmSpec::qwen3_asr(2, 1, 3, CAP, 480_000), None).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut reader = BufReader::new(stream);
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).await.unwrap() <= 2 {
                    break;
                }
            }
            let mut stream = reader.into_inner();
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            stream.write_all(&[0u8; CAP + 1]).await.unwrap();
            // The response never ends. Buffering the entire body before
            // checking the limit would hang until the test's deadline.
            std::future::pending::<()>().await;
        });
        let mut requests = [GenerateRequest {
            mm: Some(Box::new(MmData {
                audio_data: vec![src(format!("http://{addr}/audio.wav"))],
                ..Default::default()
            })),
            ..Default::default()
        }];
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            prefetch_all(&mut requests, &[], Some(&ctx.processor), &fixture_policy()),
        )
        .await;
        server.abort();
        let error = result
            .expect("prefetch waited for the whole body")
            .unwrap_err();
        assert!(
            matches!(error, MediaError::Client(message) if message.contains("request media byte budget"))
        );
        assert!(requests[0].mm.as_ref().unwrap().prefetched.is_empty());
    }

    /// Sources legal alone but collectively over the limit are rejected while
    /// downloading, not once every body is resident.
    #[tokio::test]
    async fn byte_budget_is_shared_across_sources() {
        let addr = serve(vec![vec![b'a'; 4096], vec![b'b'; 4096]]);
        let sources = vec![
            format!("http://{addr}/a.png"),
            format!("http://{addr}/b.png"),
        ];
        // Room for one body, not both.
        let err = fetch_for_test(sources, 6144).await.err().unwrap();
        assert!(
            err.to_string().contains("request media byte budget"),
            "{err}"
        );
    }

    /// ...and a fitting set still fetches: the budget never over-rejects.
    #[tokio::test]
    async fn byte_budget_admits_a_fitting_request() {
        let addr = serve(vec![vec![b'a'; 4096], vec![b'b'; 4096]]);
        let sources = vec![
            format!("http://{addr}/a.png"),
            format!("http://{addr}/b.png"),
        ];
        let fetched = fetch_for_test(sources, u64::MAX).await.unwrap();
        assert_eq!(fetched.iter().map(|b| b.len()).sum::<usize>(), 8192);
    }

    #[tokio::test]
    async fn local_files_share_the_request_budget() {
        let base = std::env::temp_dir().join(format!(
            "sglang-prefetch-local-budget-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&base).unwrap();
        let first = base.join("first.mp4");
        let second = base.join("second.mp4");
        std::fs::write(&first, b"first").unwrap();
        std::fs::write(&second, b"second").unwrap();

        let sources = vec![first.display().to_string(), second.display().to_string()];
        let fetched = fetch_for_test(sources.clone(), 11).await.unwrap();
        let error = fetch_for_test(sources, 10).await.err().unwrap();
        std::fs::remove_dir_all(base).ok();
        assert_eq!(fetched.len(), 2);
        assert!(
            error.to_string().contains("request media byte budget"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn cancelled_caller_does_not_release_blocking_permit_early() {
        let permits = Arc::new(Semaphore::new(1));
        let (started_tx, started_rx) = std::sync::mpsc::sync_channel(0);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(0);
        let task_permits = Arc::clone(&permits);
        let task = tokio::spawn(async move {
            run_blocking_bounded(task_permits, move || {
                started_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            })
            .await
        });

        tokio::task::spawn_blocking(move || started_rx.recv().unwrap())
            .await
            .unwrap();
        task.abort();
        tokio::task::yield_now().await;
        assert_eq!(
            permits.available_permits(),
            0,
            "the blocking operation must retain its permit after caller cancellation"
        );

        release_tx.send(()).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while permits.available_permits() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(permits.available_permits(), 1);
    }

    /// A fetch reports how long it waited for a slot, whether it then gets
    /// one or is dropped while still waiting.
    #[tokio::test(start_paused = true)]
    async fn slot_waits_are_observed_even_when_cut_short() {
        use crate::api_server::core::FrontendMetrics;
        use crate::message::config::{DisaggregationMode, MetricsConfig};
        use std::time::Duration;

        let dir = std::env::temp_dir().join(format!("prefetch-slot-wait-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let metrics =
            FrontendMetrics::new(&MetricsConfig::for_dir(&dir), DisaggregationMode::Null).unwrap();
        let waited = || {
            metrics
                .exported("sglang:frontend_media_fetch_slot_wait_seconds_sum ")
                .unwrap()
        };
        // Every fetch in the process is observed here, other tests' too: the
        // waits below are long enough that no other test's can stand in.
        let permits = Arc::new(Semaphore::new(1));
        let held = Arc::clone(&permits).acquire_owned().await.unwrap();

        let before = waited();
        let fetch = tokio::spawn(run_blocking_bounded(Arc::clone(&permits), || ()));
        tokio::time::sleep(Duration::from_secs(1000)).await;
        drop(held);
        fetch.await.unwrap().unwrap();
        let wait = waited() - before;
        assert!((1000.0..2000.0).contains(&wait), "{wait}");

        let _held = Arc::clone(&permits).acquire_owned().await.unwrap();
        let before = waited();
        let cut_short = tokio::time::timeout(
            Duration::from_secs(3000),
            run_blocking_bounded(Arc::clone(&permits), || ()),
        )
        .await;
        assert!(cut_short.is_err());
        let wait = waited() - before;
        std::fs::remove_dir_all(&dir).unwrap();
        assert!((3000.0..4000.0).contains(&wait), "{wait}");
    }
}
