//! Resolve a request's [`MmData`] into the encoded media bytes a multimodal
//! processor consumes. Every `Err` rejects the request back to the client:
//! `Client` when the input is malformed or merely outside the pipeline's
//! scope, `Server` when the API
//! layer's prefetch and this walk disagree.

use bytes::Bytes;
use sglang_mm::common::fetch::{ByteBudget, fetch_bytes_budgeted};

use crate::message::multimodal::{MediaHints, MmItem};
use crate::message::request::MmData;
use crate::message::types::TokenIds;
use crate::multi_modality::worker::MediaError;

/// Fully resolved media for a multimodal processor. I/O sources were
/// prefetched on the async API layer; data URLs and bare base64 are decoded on
/// the MM worker.
pub struct ResolvedMediaWork {
    /// The prompt ids with placeholders unexpanded -- always present, the
    /// tokenizer pool having run first for a text prompt.
    pub input_ids: TokenIds,
    pub images: Vec<Bytes>,
    pub videos: Vec<Bytes>,
    pub audios: Vec<Bytes>,
    /// Each item's hints, parallel to `images` / `videos` / `audios`.
    pub image_hints: Vec<MediaHints>,
    pub video_hints: Vec<MediaHints>,
    pub audio_hints: Vec<MediaHints>,
}

/// Resolve all modality fields in the fixed image/video/audio prefetch order.
pub fn resolve_media_work(
    input_ids: TokenIds,
    mm: MmData,
) -> Result<ResolvedMediaWork, MediaError> {
    resolve_media_work_with_budget(input_ids, mm, None)
}

pub(crate) fn effective_byte_limit(limit: Option<u64>) -> Result<u64, MediaError> {
    let server_limit = sglang_mm::driver::max_request_bytes().map_err(MediaError::Server)?;
    Ok(limit.unwrap_or(server_limit).min(server_limit))
}

/// Resolve inline and prefetched sources under the same whole-request budget.
/// A processor may lower the server limit; `None` uses the server limit.
pub fn resolve_media_work_with_budget(
    input_ids: TokenIds,
    mm: MmData,
    max_request_bytes: Option<u64>,
) -> Result<ResolvedMediaWork, MediaError> {
    let MmData {
        image_data,
        video_data,
        audio_data,
        prefetched,
        mm_hashes: _,
        admission: _,
        cancellation: _,
        ingress: _,
    } = mm;
    let mut prefetched = prefetched.into_iter();
    let budget = ByteBudget::new(effective_byte_limit(max_request_bytes)?);
    let (images, image_hints) = collect_media(image_data, &mut prefetched, "image_data", &budget)?;
    let (videos, video_hints) = collect_media(video_data, &mut prefetched, "video_data", &budget)?;
    let (audios, audio_hints) = collect_media(audio_data, &mut prefetched, "audio_data", &budget)?;
    if prefetched.next().is_some() {
        return Err(MediaError::Server(
            "media prefetch produced more payloads than the request consumes".into(),
        ));
    }
    Ok(ResolvedMediaWork {
        input_ids,
        images,
        videos,
        audios,
        image_hints,
        video_hints,
        audio_hints,
    })
}

fn collect_media(
    items: Vec<MmItem>,
    prefetched: &mut std::vec::IntoIter<Bytes>,
    field: &str,
    budget: &ByteBudget,
) -> Result<(Vec<Bytes>, Vec<MediaHints>), MediaError> {
    let resolved = items
        .into_iter()
        .map(|item| {
            let (source, hints) = match item {
                MmItem::Source(source) => (source, MediaHints::default()),
                MmItem::Ref { url, hints } => (url, hints),
            };
            let bytes = if is_io_source(&source) {
                let bytes = prefetched.next().ok_or_else(|| {
                    MediaError::Server(format!("I/O-backed {field} source was not prefetched"))
                })?;
                budget
                    .charge_existing(bytes.len(), field)
                    .map_err(MediaError::Client)?;
                bytes
            } else {
                // Only data URLs and bare base64 get here: malformed or over
                // budget, the request's fault.
                fetch_bytes_budgeted(&source, budget)
                    .map(Bytes::from)
                    .map_err(MediaError::Client)?
            };
            Ok((bytes, hints))
        })
        .collect::<Result<Vec<_>, MediaError>>()?;
    Ok(resolved.into_iter().unzip())
}

/// True for sources the API layer must resolve before MM dispatch: I/O — network
/// *or* disk, since a network mount can hang past any HTTP timeout — never runs
/// on the fixed MM worker pool (see `core::prefetch`). That is every source
/// that starts with '/' (a path, or bare base64 when no such file exists) and
/// every `scheme://` URI, so a scheme no fetcher serves is rejected there
/// instead of being decoded as base64. `data:` and other bare base64 are pure
/// CPU and stay on the worker. Lives next to [`collect_media`] so the prefetch
/// walk and the resolve walk cannot drift.
pub fn is_io_source(src: &str) -> bool {
    // A bounded scan of the scheme alone: an inline payload can be megabytes
    // of base64, and this runs on the async API workers.
    const MAX_SCHEME_LEN: usize = 32;
    let scheme_len = src
        .bytes()
        .take(MAX_SCHEME_LEN)
        .take_while(|&b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
        .count();
    src.starts_with('/') || (scheme_len > 0 && src[scheme_len..].starts_with("://"))
}

/// The I/O-backed sources of one modality's items, in item order.
pub fn io_sources(items: &[MmItem]) -> Vec<String> {
    items
        .iter()
        .filter_map(MmItem::source)
        .filter(|src| is_io_source(src))
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn src(s: &str) -> MmItem {
        MmItem::Source(s.to_owned())
    }

    #[test]
    fn native_audio_budget_rejects_inline_bytes_before_decode() {
        use base64::Engine as _;

        const CAP: usize = 1 << 20;
        for size in [CAP, CAP + 1] {
            let base64 = base64::engine::general_purpose::STANDARD.encode(vec![0u8; size]);
            let request = MmData {
                audio_data: vec![src(&format!("data:audio/wav;base64,{base64}"))],
                ..Default::default()
            };
            let result = resolve_media_work_with_budget(IDS.to_vec(), request, Some(CAP as u64));
            if size == CAP {
                assert_eq!(result.unwrap().audios[0].len(), CAP);
            } else {
                let Err(MediaError::Client(message)) = result else {
                    panic!("oversized inline audio must be rejected");
                };
                assert!(message.contains("request media byte budget"), "{message}");
            }
        }
    }

    const IDS: [i64; 3] = [7, 1, 8];

    fn image_work(image_data: Vec<MmItem>) -> MmData {
        MmData {
            image_data,
            ..Default::default()
        }
    }

    /// I/O-backed sources (URLs of any scheme, file paths) take their
    /// prefetched bytes in walk order; one left unfetched errors, so no I/O
    /// can reach an MM worker.
    #[test]
    fn io_sources_use_prefetched_bytes() {
        let image = vec![
            src("http://a/x.png"),
            src("data:image/png;base64,eA=="),
            MmItem::Ref {
                url: "/mnt/nfs/y.png".into(),
                hints: MediaHints::default(),
            },
            src("s3://bucket/z.png"),
        ];
        assert_eq!(
            io_sources(&image),
            vec!["http://a/x.png", "/mnt/nfs/y.png", "s3://bucket/z.png"]
        );
        for source in ["file:///x.png", "https://a/x", "custom+v1.x-y://z"] {
            assert!(is_io_source(source), "{source}");
        }
        // Bare base64 has no ':', and a data URL's prefix is no scheme.
        for source in ["aGk=", "data:text/plain,a://b", "://x", "a b://c"] {
            assert!(!is_io_source(source), "{source}");
        }
        // Only a bounded prefix is scanned, so a long scheme-alphabet run is
        // inline data however it ends.
        assert!(!is_io_source(&format!("{}://x", "A".repeat(64))));

        let mut work = image_work(image.clone());
        work.prefetched = vec![
            Bytes::from_static(b"aa"),
            Bytes::from_static(b"bb"),
            Bytes::from_static(b"cc"),
        ];
        let resolved = resolve_media_work(IDS.to_vec(), work).unwrap();
        let images: Vec<&[u8]> = resolved.images.iter().map(|b| b.as_ref()).collect();
        assert_eq!(images, [b"aa".as_slice(), b"x", b"bb", b"cc"]);

        let err = resolve_media_work(IDS.to_vec(), image_work(image))
            .err()
            .unwrap();
        assert!(
            matches!(&err, MediaError::Server(message) if message.contains("not prefetched")),
            "{err:?}"
        );
    }

    #[test]
    fn public_media_budget_cannot_exceed_server_limit() {
        let server_limit = sglang_mm::driver::max_request_bytes().unwrap();
        if server_limit == u64::MAX {
            return;
        }

        // Shared allocations let the request exceed the aggregate limit without
        // allocating one buffer per item.
        let chunk = Bytes::from(vec![0; 1 << 20]);
        let count = usize::try_from(server_limit / chunk.len() as u64 + 1).unwrap();
        let work = MmData {
            audio_data: vec![src("file:///sample.wav"); count],
            prefetched: vec![chunk; count],
            ..Default::default()
        };
        let result = crate::resolve_media_work_with_budget(IDS.to_vec(), work, Some(u64::MAX));
        assert!(
            matches!(result, Err(MediaError::Client(message)) if message.contains("request media byte budget"))
        );
    }

    #[test]
    fn resolved_media_shares_one_byte_budget_across_source_forms() {
        let work = MmData {
            image_data: vec![src("YWJjZA=="), src("ZWZnaA==")],
            ..Default::default()
        };
        let err = resolve_media_work_with_budget(IDS.to_vec(), work, Some(7))
            .err()
            .unwrap();
        assert!(
            matches!(&err, MediaError::Client(message) if message.contains("request media byte budget")),
            "{err:?}"
        );

        let work = MmData {
            image_data: vec![src("YWJjZA==")],
            video_data: vec![src("ZWZnaA==")],
            ..Default::default()
        };
        let err = resolve_media_work_with_budget(IDS.to_vec(), work, Some(7))
            .err()
            .unwrap();
        assert!(
            matches!(&err, MediaError::Client(message) if message.contains("request media byte budget")),
            "{err:?}"
        );
    }

    #[test]
    fn resolved_media_preserves_order_and_prefetched_allocations() {
        let image = Bytes::from(vec![1, 2]);
        let video = Bytes::from(vec![3, 4]);
        let image_ptr = image.as_ptr();
        let video_ptr = video.as_ptr();
        let work = MmData {
            image_data: vec![src("/image"), src("BQY=")],
            video_data: vec![MmItem::Ref {
                url: "https://example.test/video".into(),
                hints: MediaHints {
                    fps: Some(2.0),
                    ..Default::default()
                },
            }],
            audio_data: vec![src("Bwg=")],
            prefetched: vec![image, video],
            ..Default::default()
        };
        let resolved = resolve_media_work_with_budget(IDS.to_vec(), work, Some(8)).unwrap();
        assert_eq!(resolved.images[0].as_ptr(), image_ptr);
        assert_eq!(resolved.videos[0].as_ptr(), video_ptr);
        assert_eq!(resolved.images[1].as_ref(), [5, 6]);
        assert_eq!(resolved.audios[0].as_ref(), [7, 8]);
        // Hints stay parallel to their items; a bare source carries none.
        assert_eq!(resolved.image_hints, vec![MediaHints::default(); 2]);
        assert_eq!(resolved.video_hints[0].fps, Some(2.0));
        assert_eq!(resolved.audio_hints, vec![MediaHints::default()]);

        // A prefetch that disagrees with the walk is the server's fault.
        for work in [
            image_work(vec![src("/missing")]),
            MmData {
                prefetched: vec![Bytes::from_static(b"extra")],
                ..Default::default()
            },
        ] {
            assert!(matches!(
                resolve_media_work(IDS.to_vec(), work),
                Err(MediaError::Server(_))
            ));
        }
        let work = MmData {
            image_data: vec![src("/image")],
            audio_data: vec![src("Bwg=")],
            prefetched: vec![Bytes::from_static(b"1234")],
            ..Default::default()
        };
        assert!(resolve_media_work_with_budget(IDS.to_vec(), work, Some(5)).is_err());
    }
}
