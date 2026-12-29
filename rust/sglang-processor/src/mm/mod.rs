//! Multimodal preprocessing over `dynamo-multimodal`.

mod spec;
mod video;

use dynamo_multimodal::audio::decode::{
    self as audio, DecodeLimits as AudioDecodeLimits, decode_wav_pcm16,
};
use dynamo_multimodal::image::decode::{DecodeLimits, decode_rgb_exif_transposed};
use dynamo_multimodal::image::resize::Resample;
use dynamo_multimodal::models::nemotron_vl::NemotronVlSpec;
use dynamo_multimodal::processor::{
    DecodedMedia, Geometry, MmFamilyProcessor, Modality, NamedTensors, PositionOutput, Tensor,
    TensorData, TextEncoder,
};
use dynamo_multimodal::registry::{ProcessorSpec, build_processor};
use dynamo_multimodal::video_decode::{Fit, FrameResize, RgbConversion, Video, VideoDecodeLimits};
use dynamo_multimodal::{MmError, content_hash_bytes, token_layout};

pub use spec::{NemotronValues, spec_from_model_dir};
pub use video::{SourceFrames, VideoConfig, VideoHints, VideoPolicy, VideoSampling, frame_indices};

use std::f32::consts::FRAC_1_SQRT_2;

use crate::ProcessorError;

/// PIL raises `DecompressionBombError` above twice its default `MAX_IMAGE_PIXELS`.
const PIL_DECOMPRESSION_BOMB_PIXELS: usize = 2 * 89_478_485;

/// `MAX_REQUEST_BYTES` and `MAX_DECODED_BYTES` of `multimodal/media_budget.py`.
const MAX_REQUEST_BYTES: usize = 1280 << 20;
const MAX_DECODED_BYTES: usize = 1280 << 20;

/// One model's media pipeline, resolved once at boot and shared by every request.
pub struct MmProcessor {
    family: Box<dyn MmFamilyProcessor>,
    limits: DecodeLimits,
    /// One SGLang item per feature run, as Python's Llama 4 items.
    split_runs: bool,
    /// Set for Nemotron, which holds a request's videos in one SGLang item.
    nemotron: Option<NemotronVlSpec>,
    /// `apply_exif_orientation`: decode as `exif_transpose(...).convert("RGB")`, where
    /// GLM, Inkling and Llama 4 decode as their own processors do.
    exif_transpose: bool,
    /// SGLang's frame sampling; `None` refuses video.
    video: Option<VideoPolicy>,
    presize_filter: Resample,
}

/// One video of a request: its encoded bytes and `MediaRef` hints.
pub struct MmVideo<'a> {
    pub bytes: &'a [u8],
    pub hints: VideoHints,
}

/// One decoded item of a request, from any source: [`MmProcessor::process_media`]
/// decodes encoded bytes into these, and a caller that already holds decoded media
/// passes them to [`MmProcessor::process_decoded`].
pub struct MmDecoded {
    pub media: DecodedMedia,
    /// Identifies the source; `process_media` uses blake3 of its encoded bytes.
    pub hash: u64,
}

/// One request's model inputs.
pub struct MmOutput {
    /// The prompt with each placeholder expanded to its item's feature tokens.
    pub input_ids: Vec<i32>,
    /// One per item, or per feature run where SGLang splits an item, in the caller's order:
    /// images, then videos, then audios, each in prompt order, as Python collects `mm_items`.
    pub items: Vec<MmOutputItem>,
    pub positions: PositionOutput,
}

pub struct MmOutputItem {
    pub modality: Modality,
    pub feature: Tensor,
    /// Model kwargs such as Qwen's `image_grid_thw` (Python's `model_specific_data`).
    pub aux: NamedTensors,
    /// Inclusive token range of each feature run, as Python's
    /// `get_mm_items_offset`: one for an image, one per temporal patch of a video.
    pub offsets: Vec<(u32, u32)>,
    /// The item's [`MmDecoded::hash`]; never comparable with Python's `hash_feature`.
    pub hash: u64,
}

impl MmProcessor {
    /// The pipeline for a spec from the model's HF processor (Python's
    /// `RustMmProcessor.resolve_spec`) or its checkpoint directory ([`spec_from_model_dir`]).
    pub fn from_spec(
        spec: ProcessorSpec,
        video: Option<VideoPolicy>,
    ) -> Result<Self, ProcessorError> {
        let limits = DecodeLimits {
            max_pixels: Some(PIL_DECOMPRESSION_BOMB_PIXELS),
            ..DecodeLimits::default()
        };
        Ok(Self {
            split_runs: matches!(spec, ProcessorSpec::Llama4(_)),
            nemotron: match &spec {
                ProcessorSpec::NemotronVl(spec) => Some(spec.clone()),
                _ => None,
            },
            exif_transpose: !matches!(
                spec,
                ProcessorSpec::Glm5NextImage(_)
                    | ProcessorSpec::Inkling(_)
                    | ProcessorSpec::Llama4(_)
            ),
            family: build_processor(spec).map_err(mm_error)?,
            limits,
            presize_filter: video::host_presize_filter(),
            video,
        })
    }

    /// Pre-resize video frames with `filter` instead of the host's kernel, to
    /// replay a reference recorded under another torch CPU dispatch.
    pub fn with_presize_filter(mut self, filter: Resample) -> Self {
        self.presize_filter = filter;
        self
    }

    /// The prompt ids to expand, when the family rewrites the prompt text before
    /// it splices media (Nemotron's `<video>`); `None` keeps `input_ids`.
    pub fn rewrite_prompt(
        &self,
        input_ids: &[i32],
        videos: usize,
        text: &dyn TextEncoder,
    ) -> Result<Option<Vec<i32>>, ProcessorError> {
        // The family keeps a spare `<video>` as text, where `load_mm_data` refuses it.
        if let Some(video) = self.nemotron.as_ref().and_then(|spec| spec.video.as_ref())
            && videos > 0
        {
            let prompt = text.decode(input_ids).map_err(mm_error)?;
            let placeholders = prompt.matches(&video.placeholder).count();
            if placeholders > videos {
                return Err(format!(
                    "Prompt has {placeholders} video placeholders but {videos} video inputs \
                     were provided"
                )
                .into());
            }
        }
        (self.family)
            .rewrite_prompt(input_ids, &vec![Modality::Video; videos], text)
            .map_err(mm_error)
    }

    /// Expand an images-only prompt; see [`Self::process_media`].
    pub fn process(&self, input_ids: &[i32], images: &[&[u8]]) -> Result<MmOutput, ProcessorError> {
        self.process_media(input_ids, images, &[], &[], &NoText)
    }

    pub fn video_policy(&self) -> Option<&VideoPolicy> {
        self.video.as_ref()
    }

    /// Whether the family takes audio items in [`Self::process_media`].
    pub fn takes_audio(&self) -> bool {
        self.family.capabilities().supports(Modality::Audio)
    }

    /// Process one PCM16 WAV through the selected shared audio family.
    pub fn process_audio(
        &self,
        input_ids: &[i32],
        bytes: &[u8],
        limits: &AudioDecodeLimits,
    ) -> Result<MmOutput, ProcessorError> {
        let decoded = decode_wav_pcm16(bytes, limits).map_err(mm_error)?;
        self.expand(
            input_ids,
            std::iter::once(Ok(MmDecoded {
                media: decoded,
                hash: content_hash_bytes(bytes),
            })),
            &NoText,
        )
    }

    /// Expand a prompt and preprocess its media, as Python's `process_mm_data_async`
    /// does; `text` encodes the text an expansion inserts (video timestamps).
    pub fn process_media(
        &self,
        input_ids: &[i32],
        images: &[&[u8]],
        videos: &[MmVideo<'_>],
        audios: &[&[u8]],
        text: &dyn TextEncoder,
    ) -> Result<MmOutput, ProcessorError> {
        let decoded = (images.iter().map(|bytes| self.decode_image(bytes)))
            .chain(videos.iter().map(|video| self.decode_video(video)))
            .chain(audios.iter().map(|bytes| decode_audio(bytes)));
        let rewritten = self.rewrite_prompt(input_ids, videos.len(), text)?;
        self.expand(rewritten.as_deref().unwrap_or(input_ids), decoded, text)
    }

    /// Expand a prompt for media decoded elsewhere. The n-th placeholder of a
    /// modality takes that modality's n-th item. Video frames are used as given:
    /// SGLang's frame sampling and pre-resize run only in [`Self::process_media`].
    pub fn process_decoded(
        &self,
        input_ids: &[i32],
        items: Vec<MmDecoded>,
        text: &dyn TextEncoder,
    ) -> Result<MmOutput, ProcessorError> {
        self.expand(input_ids, items.into_iter().map(Ok), text)
    }

    /// Every request's path after decode. The family takes all of a request's items
    /// in one call, because some families size an item against the whole request.
    fn expand(
        &self,
        input_ids: &[i32],
        items: impl Iterator<Item = Result<MmDecoded, ProcessorError>>,
        text: &dyn TextEncoder,
    ) -> Result<MmOutput, ProcessorError> {
        let items: Vec<MmDecoded> = items.collect::<Result<_, ProcessorError>>()?;
        if items.is_empty() {
            return Err("multimodal request without media".into());
        }
        let modalities: Vec<Modality> = items.iter().map(|item| item.media.modality()).collect();
        let order = self.prompt_order(input_ids, &modalities)?;
        let mut slots: Vec<Option<MmDecoded>> = items.into_iter().map(Some).collect();
        let (media, hashes): (Vec<DecodedMedia>, Vec<u64>) = order
            .iter()
            .map(|&i| {
                let item = slots[i].take().expect("a permutation");
                (item.media, item.hash)
            })
            .unzip();
        let processed = (self.family)
            .process_items(input_ids, &media)
            .map_err(mm_error)?;
        drop(media);

        let layout = (self.family)
            .layout_with_text(input_ids, &processed, text)
            .map_err(mm_error)?;
        let token_counts: Vec<usize> = processed
            .iter()
            .map(|item| item.feature_token_count)
            .collect();
        let expanded = token_layout::apply_layout(input_ids, &layout, &token_counts, usize::MAX)
            .map_err(mm_error)?;
        let positions = (self.family)
            .positions_with_features(
                expanded.input_ids.len(),
                &expanded.offsets,
                &expanded.feature_ranges,
                &processed,
            )
            .map_err(mm_error)?;

        let mut outputs: Vec<Option<MmOutputItem>> = (0..order.len()).map(|_| None).collect();
        for (((item, hash), ranges), &slot) in processed
            .into_iter()
            .zip(hashes)
            .zip(expanded.feature_ranges)
            .zip(&order)
        {
            let mut aux = item.aux;
            // SGLang names K2.5's grid like every other family's.
            if let Some((name, _)) = aux.iter_mut().find(|(name, _)| name == "grid_thws") {
                *name = "image_grid_thw".into();
            }
            if self.nemotron.is_some()
                && let Some(Geometry::FrameGroups { tokens, .. }) = &item.geometry
            {
                let count = |n: usize| Tensor {
                    shape: vec![1],
                    data: TensorData::I64(vec![n as i64]),
                };
                aux.push(("frames_per_video".into(), count(item.feature.shape[0])));
                aux.push(("frame_groups".into(), count(tokens.len())));
            }
            outputs[slot] = Some(MmOutputItem {
                modality: item.modality,
                feature: item.feature,
                aux,
                offsets: ranges.iter().map(|r| (r.start, r.end - 1)).collect(),
                hash,
            });
        }
        let mut items: Vec<MmOutputItem> = (outputs.into_iter())
            .map(|item| item.expect("every slot filled"))
            .collect();
        if self.split_runs {
            items = items.into_iter().flat_map(split_runs).collect();
        }
        if self.nemotron.is_some() && modalities[0] == Modality::Video {
            items = merge_videos(items).into_iter().collect();
        }
        Ok(MmOutput {
            input_ids: expanded.input_ids,
            items,
            positions,
        })
    }

    fn decode_image(&self, bytes: &[u8]) -> Result<MmDecoded, ProcessorError> {
        let media = if self.exif_transpose {
            let (rgb, height, width) =
                decode_rgb_exif_transposed(bytes, &self.limits).map_err(mm_error)?;
            DecodedMedia::Image { rgb, height, width }
        } else {
            (self.family)
                .decode_image(bytes, &self.limits)
                .map_err(mm_error)?
        };
        Ok(MmDecoded {
            media,
            hash: content_hash_bytes(bytes),
        })
    }

    /// The frames SGLang's processor for the family picks from one video.
    fn decode_video(&self, video: &MmVideo<'_>) -> Result<MmDecoded, ProcessorError> {
        let policy = (self.video.as_ref()).ok_or("this model takes no video input")?;
        let mut limits = VideoDecodeLimits::default();
        // Python bounds an encoded video only by the request's `MAX_REQUEST_BYTES`.
        limits.max_input_bytes = MAX_REQUEST_BYTES;
        let source = Video::open(&video.bytes, &limits).map_err(mm_error)?;
        let info = source.info();
        let sampling = match policy {
            VideoPolicy::Qwen(sampling) => sampling,
            VideoPolicy::AtSource(frames) => {
                limits.max_output_bytes = MAX_DECODED_BYTES;
                let indices = (frames.select(&video.hints, info.frame_count, info.average_fps))
                    .map_err(mm_error)?;
                return decode_frames(source, video.bytes, indices, None, &limits);
            }
        };
        let config = sampling.config.with_hints(&video.hints).map_err(mm_error)?;
        // torchcodec's `len()` and `average_fps`, which Python samples from.
        let plan = |config: &VideoConfig| -> Result<(Vec<u64>, usize, usize), MmError> {
            let num_frames = sampling.num_frames(config, info.frame_count, info.average_fps)?;
            let indices = frame_indices(info.frame_count, num_frames);
            let (height, width) = sampling.presize(
                config,
                indices.len(),
                info.height as usize,
                info.width as usize,
            )?;
            Ok((indices, height, width))
        };
        let (indices, height, width) = plan(&config).map_err(mm_error)?;
        let side = |v: usize| {
            u32::try_from(v).map_err(|_| ProcessorError::InvalidRequest("video too large".into()))
        };
        let presize = FrameResize {
            width: side(width)?,
            height: side(height)?,
            filter: self.presize_filter,
        };
        // Python decodes every frame the server's config plans, with a per-frame pixel floor;
        // that plan sets the output budget, so a request's hints cannot raise it.
        if let Ok((frames, height, width)) = plan(&sampling.config) {
            limits.max_output_bytes =
                (frames.len().saturating_mul(height * width * 3)).max(limits.max_output_bytes);
        }
        decode_frames(source, video.bytes, indices, Some(&presize), &limits)
    }

    /// Indices into the request's items (`modalities`, in the caller's order) in
    /// placeholder order: each placeholder takes the next unused item of its modality.
    fn prompt_order(
        &self,
        input_ids: &[i32],
        modalities: &[Modality],
    ) -> Result<Vec<usize>, ProcessorError> {
        // Families that take one modality per prompt report no placeholder modalities;
        // their layout checks the items against the placeholders.
        if modalities.iter().all(|&modality| modality == modalities[0]) {
            return Ok((0..modalities.len()).collect());
        }
        let placeholders = self
            .family
            .placeholder_modalities(input_ids)
            .map_err(mm_error)?;
        let mut taken = vec![false; modalities.len()];
        let order: Option<Vec<usize>> = placeholders
            .iter()
            .map(|&placeholder| {
                let next =
                    (0..modalities.len()).find(|&i| !taken[i] && modalities[i] == placeholder)?;
                taken[next] = true;
                Some(next)
            })
            .collect();
        match order {
            Some(order) if order.len() == modalities.len() => Ok(order),
            _ => Err(format!(
                "prompt has {} placeholder(s) but the request has {} item(s)",
                tally(&placeholders),
                tally(modalities)
            )
            .into()),
        }
    }
}

fn decode_frames(
    source: Video,
    bytes: &[u8],
    indices: Vec<u64>,
    presize: Option<&dyn Fit>,
    limits: &VideoDecodeLimits,
) -> Result<MmDecoded, ProcessorError> {
    let info = source.info();
    // torchcodec converts with swscale's x86 SIMD path, except at odd heights,
    // where swscale's generic path (not reproduced) runs.
    let conversion = match info.height % 2 {
        0 => RgbConversion::Swscale,
        _ => RgbConversion::Float,
    };
    let frames = source
        .decode_with(&indices, presize, limits, conversion)
        .map_err(mm_error)?;
    let (height, width) = (frames.height(), frames.width());
    Ok(MmDecoded {
        media: DecodedMedia::Video {
            rgb: frames.into_rgb(),
            height,
            width,
            frame_indices: indices,
            fps: info.average_fps,
        },
        hash: content_hash_bytes(bytes),
    })
}

/// The waveform SGLang's `load_audio` hands the processor: torchcodec decodes the
/// audio at its own rate, and a stereo one to mono through FFmpeg's default rematrix.
fn decode_audio(bytes: &[u8]) -> Result<MmDecoded, ProcessorError> {
    // `load_audio` refuses a mono float32 output over `MAX_DECODED_BYTES`.
    let limits = AudioDecodeLimits {
        max_bytes: MAX_REQUEST_BYTES,
        max_frames: MAX_DECODED_BYTES / 4,
    };
    // Python decodes other containers through FFmpeg; only WAV and FLAC have parity fixtures.
    let wav = bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WAVE".as_slice());
    if !wav && !bytes.starts_with(b"fLaC") {
        return Err(ProcessorError::InvalidRequest(
            "audio: only WAV and FLAC input is supported".into(),
        ));
    }
    let DecodedMedia::Audio {
        samples,
        sample_rate,
        channels,
    } = audio::decode(bytes, &limits).map_err(mm_error)?
    else {
        return Err(ProcessorError::Internal(
            "the audio decoder gave no audio".into(),
        ));
    };
    // The decoder refuses more than two channels. FFmpeg leaves a float output's
    // matrix unnormalized: each channel at 1/sqrt(2).
    let samples = if channels == 2 {
        (samples.chunks_exact(2))
            .map(|pair| pair[0] * FRAC_1_SQRT_2 + pair[1] * FRAC_1_SQRT_2)
            .collect()
    } else {
        samples
    };
    Ok(MmDecoded {
        media: DecodedMedia::Audio {
            samples,
            sample_rate,
            channels: 1,
        },
        hash: content_hash_bytes(bytes),
    })
}

/// One item per feature run, each with its row of the feature, as
/// `get_new_expanded_mm_items` splits it; a run's hash derives from the item's.
fn split_runs(item: MmOutputItem) -> Vec<MmOutputItem> {
    let TensorData::Bf16(values) = &item.feature.data else {
        unreachable!("Llama 4's features are bfloat16");
    };
    let mut shape = item.feature.shape;
    shape[0] = 1;
    (values.chunks_exact(values.len() / item.offsets.len()))
        .zip(&item.offsets)
        .zip(0u64..)
        .map(|((row, &offset), run)| MmOutputItem {
            modality: item.modality,
            feature: Tensor {
                shape: shape.clone(),
                data: TensorData::Bf16(row.to_vec()),
            },
            aux: NamedTensors::new(),
            offsets: vec![offset],
            hash: content_hash_bytes(&[item.hash.to_le_bytes(), run.to_le_bytes()].concat()),
        })
        .collect()
}

/// A request's videos as one item, as Python's Nemotron item holds them: the features
/// joined frame-wise, with each video's frame and group counts.
fn merge_videos(videos: Vec<MmOutputItem>) -> Option<MmOutputItem> {
    let hashes: Vec<u8> = (videos.iter())
        .flat_map(|video| video.hash.to_le_bytes())
        .collect();
    let mut merged = videos.into_iter().reduce(|mut merged, video| {
        join(&mut merged.feature, video.feature);
        for ((_, counts), (_, count)) in merged.aux.iter_mut().zip(video.aux) {
            join(counts, count);
        }
        merged.offsets.extend(video.offsets);
        merged
    })?;
    merged.hash = content_hash_bytes(&hashes);
    Some(merged)
}

/// Appends `next` to `tensor` along the first dimension.
fn join(tensor: &mut Tensor, next: Tensor) {
    tensor.shape[0] += next.shape[0];
    match (&mut tensor.data, next.data) {
        (TensorData::Bf16(values), TensorData::Bf16(next)) => values.extend(next),
        (TensorData::I64(values), TensorData::I64(next)) => values.extend(next),
        _ => unreachable!("Nemotron's features are bfloat16 and its counts int64"),
    }
}

/// Counts per modality, as `1 image, 2 video`.
fn tally(modalities: &[Modality]) -> String {
    let mut counts: Vec<(Modality, usize)> = Vec::new();
    for &modality in modalities {
        match counts.iter_mut().find(|(seen, _)| *seen == modality) {
            Some((_, count)) => *count += 1,
            None => counts.push((modality, 1)),
        }
    }
    let parts: Vec<String> = counts
        .iter()
        .map(|(modality, count)| format!("{count} {}", format!("{modality:?}").to_lowercase()))
        .collect();
    parts.join(", ")
}

/// Used by image and audio expansions that only insert placeholder tokens.
pub struct NoText;

impl TextEncoder for NoText {
    fn encode(&self, _text: &str) -> dynamo_multimodal::Result<Vec<i32>> {
        Err(MmError::internal(
            "media expansion requested a text encoder but none was supplied",
        ))
    }
}

fn mm_error(error: MmError) -> ProcessorError {
    match error {
        MmError::Internal { .. } => ProcessorError::Internal(error.to_string()),
        _ => ProcessorError::InvalidRequest(error.to_string()),
    }
}
