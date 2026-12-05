//! Shared multimodal request driver for the server (pure-Rust) pipeline.
//!
//! Owns the request control flow — parallel fan-out, layout application,
//! failure semantics — while every model decision lives behind
//! [`MmFamilyProcessor`] (see `pipeline.rs`). Families produce data; they
//! cannot alter orchestration.

use std::sync::OnceLock;

use crate::common::{self, fetch, par, token_layout};
use crate::pipeline::{DecodedMedia, MmFamilyProcessor, PositionOutput, ProcessedItem};

/// Per-request media byte bound when `SGLANG_MM_RS_MAX_REQUEST_MB` is unset.
/// Every source consumes this aggregate budget; [`fetch::MAX_FETCH_BYTES`]
/// additionally caps each remote I/O stream. There is deliberately no
/// item-count bound: like the Python frontend, a request may carry any number
/// of items within the byte budget (per-modality counts are the server's
/// `--limit-mm-data-per-request`).
pub const DEFAULT_MAX_REQUEST_BYTES: u64 = 1280 << 20;

/// The per-request media byte bound: [`DEFAULT_MAX_REQUEST_BYTES`] unless
/// `SGLANG_MM_RS_MAX_REQUEST_MB` sets it in MiB, read once per process; `0`
/// removes it, as the Python frontend bounds each payload but not a request's
/// total. A value that is not a whole number of MiB is an error, never the
/// default: `sglang-server` stops at startup on it (`ServerArgs::validate`).
pub fn max_request_bytes() -> Result<u64, String> {
    static BYTES: OnceLock<Result<u64, String>> = OnceLock::new();
    BYTES
        .get_or_init(|| max_request_bytes_from(std::env::var(MAX_REQUEST_MB_ENV).ok().as_deref()))
        .clone()
}

const MAX_REQUEST_MB_ENV: &str = "SGLANG_MM_RS_MAX_REQUEST_MB";

fn max_request_bytes_from(value: Option<&str>) -> Result<u64, String> {
    // Empty reads as unset, as for every `EnvInt` on the Python side.
    let Some(mb) = value.map(str::trim).filter(|mb| !mb.is_empty()) else {
        return Ok(DEFAULT_MAX_REQUEST_BYTES);
    };
    match mb.parse::<u64>() {
        Ok(0) => Ok(u64::MAX),
        Ok(mb) => Ok(mb.saturating_mul(1 << 20)),
        Err(_) => Err(format!(
            "{MAX_REQUEST_MB_ENV}={mb:?} is not a whole number of MiB (0 removes the total)"
        )),
    }
}

/// One raw image source from the request.
#[derive(Debug)]
pub enum ImageSource {
    /// `data:`/base64/file/http — resolved by [`fetch::fetch_bytes`].
    String(String),
    /// Already-raw encoded image bytes.
    Bytes(Vec<u8>),
}

/// Typed multimodal request input. The server's message layer owns the wire
/// format and parses its payload into this before calling [`process`].
pub struct MmInput {
    /// The tokenized prompt with its placeholders still unexpanded -- the
    /// client's own ids or the tokenizer pool's. Tokenization is not this
    /// pipeline's job: the layout step only needs ids.
    pub input_ids: Vec<i64>,
    pub images: Vec<ImageSource>,
}

/// One processed media item at the request boundary.
pub struct OutputItem {
    pub feature: crate::pipeline::Tensor,
    pub aux: crate::pipeline::NamedTensors,
    /// [`common::content_hash_u64`] of the raw encoded source bytes — the same
    /// identity role as the Python path's `hash_feature`, but a different
    /// algorithm, so hashes are consistent within the server pipeline and
    /// never comparable across the two paths.
    pub hash: u64,
}

/// The per-request result parked for the scheduler drain.
pub struct Output {
    pub input_ids: Vec<i64>,
    /// In prompt order; `offsets[i]` is `items[i]`'s inclusive token range.
    pub items: Vec<OutputItem>,
    pub offsets: Vec<(u32, u32)>,
    pub positions: PositionOutput,
}

/// Run one request through the pipeline. Any `Err` rejects the request back
/// to the client — including inputs merely outside the pipeline's scope
/// (video/audio, precomputed features, undecodable images), since there is
/// no Python fallback path.
pub fn process(family: &dyn MmFamilyProcessor, input: MmInput) -> Result<Output, String> {
    process_with_policy(family, input, &fetch::MediaPolicy::default())
}

pub fn process_with_policy(
    family: &dyn MmFamilyProcessor,
    input: MmInput,
    policy: &fetch::MediaPolicy,
) -> Result<Output, String> {
    if input.input_ids.is_empty() {
        return Err("multimodal request without input_ids".into());
    }
    if input.images.is_empty() {
        return Err("multimodal request without image sources".into());
    }
    // Stage 1 (fetch) is blocking I/O and runs inline, sequentially — never on
    // the CPU pool, where a slow URL or file read would starve decode/resize
    // for other requests. Contract: callers on a fixed worker pool (the
    // server) must resolve I/O-backed string sources — URLs and file paths —
    // on their own I/O layer and pass `Bytes`.
    let mut fetched: Vec<std::borrow::Cow<'_, [u8]>> = Vec::with_capacity(input.images.len());
    let budget = fetch::ByteBudget::new(max_request_bytes()?);
    for source in &input.images {
        let bytes = match source {
            ImageSource::String(s) => fetch::fetch_with_policy(s, &budget, policy)?.into(),
            ImageSource::Bytes(b) => {
                budget.charge_existing(b.len(), "encoded image")?;
                b.as_slice().into()
            }
        };
        fetched.push(bytes);
    }
    let processed: Vec<(ProcessedItem, u64)> =
        par::try_map(&fetched, |bytes| -> Result<(ProcessedItem, u64), String> {
            let hash = common::content_hash_u64(bytes);
            // Inputs PIL accepts but decode_rgb refuses (e.g. 16-bit PNG)
            // error here and reject the request.
            let (rgb, height, width) = common::decode_rgb(bytes)?;
            let jpeg = common::is_jpeg(bytes);
            let item = family.process_item(&DecodedMedia::Image {
                rgb,
                height,
                width,
                jpeg,
            })?;
            Ok((item, hash))
        })?;

    let input_ids = input.input_ids;
    let geometries = processed
        .iter()
        .map(|(item, _)| item.geometry.clone())
        .collect::<Vec<_>>();
    let layout = family.layout(&input_ids, &geometries)?;
    let expanded = token_layout::apply_layout(&input_ids, &layout, processed.len())?;
    let positions = family.positions(expanded.input_ids.len(), &expanded.offsets, &geometries)?;

    Ok(Output {
        input_ids: expanded.input_ids,
        items: processed
            .into_iter()
            .map(|(item, hash)| OutputItem {
                feature: item.feature,
                aux: item.aux,
                hash,
            })
            .collect(),
        offsets: expanded.offsets,
        positions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::pipeline_from_spec;

    const SPEC: &str = r#"{"family":"qwen_vl","image_token_id":1,"patch_size":2,
        "merge_size":2,"temporal_patch_size":2,"min_pixels":4,
        "max_pixels":1073741824,"image_mean":[0.0,0.0,0.0],"image_std":[1.0,1.0,1.0]}"#;

    fn png(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_fn(w, h, |x, y| image::Rgb([x as u8, y as u8, 7]));
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    #[test]
    fn processes_typed_image_request() {
        let family = pipeline_from_spec(SPEC).unwrap();
        let input = MmInput {
            input_ids: vec![7, 1, 8],
            images: vec![ImageSource::Bytes(png(8, 8))],
        };
        let out = process(family.as_ref(), input).unwrap();
        // 8x8, factor 4 → grid [1, 4, 4] → 16 patches / merge² = 4 tokens.
        assert_eq!(out.input_ids, vec![7, 1, 1, 1, 1, 8]);
        assert_eq!(out.offsets, vec![(1, 4)]);
        let item = &out.items[0];
        assert_eq!(item.feature.shape, [16, 3 * 2 * 2 * 2]);
        assert_eq!(item.aux[0].0, "image_grid_thw");
        let crate::pipeline::PositionOutput::MRope { positions, .. } = &out.positions else {
            panic!("qwen emits mrope")
        };
        assert_eq!(positions.len(), 3 * out.input_ids.len());
    }

    /// String sources — HTTP URL, `file://`, and bare path — all resolve to
    /// the same bytes and flow through the full pipeline.
    #[test]
    fn fetches_url_and_file_sources() {
        let png = png(8, 8);
        let dir = std::env::temp_dir().join(format!("sglang-mm-driver-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("img.png");
        std::fs::write(&path, &png).unwrap();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let body = png.clone();
        let server = std::thread::spawn(move || {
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
        });

        let family = pipeline_from_spec(SPEC).unwrap();
        let input = MmInput {
            input_ids: vec![7, 1, 1, 1, 8],
            images: vec![
                ImageSource::String(format!("http://{addr}/img.png")),
                ImageSource::String(format!("file://{}", path.display())),
                ImageSource::String(path.display().to_string()),
            ],
        };
        let policy = fetch::MediaPolicy {
            domains: vec!["127.0.0.1".into()],
            ..Default::default()
        };
        let out = process_with_policy(family.as_ref(), input, &policy).unwrap();
        server.join().unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(out.items.len(), 3);
        // Identical source bytes → identical content hashes.
        assert_eq!(out.items[0].hash, out.items[1].hash);
        assert_eq!(out.items[1].hash, out.items[2].hash);
        assert_eq!(out.input_ids.len(), 5 + 3 * 3); // each placeholder → 4 tokens
    }

    /// Only bytes are bounded per request: a request with more images than the
    /// old 64-item cap processes in full, while the byte budget still rejects.
    #[test]
    fn per_request_bound_is_bytes_not_items() {
        let family = pipeline_from_spec(SPEC).unwrap();
        let n = 100;
        let many = MmInput {
            input_ids: vec![1; n],
            images: (0..n).map(|_| ImageSource::Bytes(png(8, 8))).collect(),
        };
        let out = process(family.as_ref(), many).unwrap();
        assert_eq!(out.items.len(), n);
        assert_eq!(out.input_ids.len(), 4 * n);

        let budget = fetch::ByteBudget::new(DEFAULT_MAX_REQUEST_BYTES);
        budget
            .charge_existing((DEFAULT_MAX_REQUEST_BYTES / 2) as usize, "image")
            .unwrap();
        assert!(
            budget
                .charge_existing((DEFAULT_MAX_REQUEST_BYTES / 2 + 1) as usize, "image")
                .is_err()
        );
    }

    /// Values Python's `int()` accepts but that are not a MiB count are
    /// errors, not a silent fallback to the default.
    #[test]
    fn request_bound_env_rejects_values_that_are_not_mib() {
        for value in ["-1", "1_280", "1.5", "lots"] {
            let error = max_request_bytes_from(Some(value)).unwrap_err();
            assert!(error.contains("SGLANG_MM_RS_MAX_REQUEST_MB"), "{error}");
        }
    }

    #[test]
    fn image_free_and_mismatched_requests_rejected() {
        let family = pipeline_from_spec(SPEC).unwrap();
        let no_images = MmInput {
            input_ids: vec![7, 1],
            images: vec![],
        };
        let err = process(family.as_ref(), no_images).err().unwrap();
        assert!(err.contains("image sources"));
        let no_placeholder = MmInput {
            input_ids: vec![7, 8],
            images: vec![ImageSource::Bytes(png(8, 8))],
        };
        let err = process(family.as_ref(), no_placeholder).err().unwrap();
        assert!(err.contains("placeholder"));
    }
}
