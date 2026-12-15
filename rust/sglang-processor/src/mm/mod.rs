//! Multimodal preprocessing over `dynamo-multimodal`.

mod spec;
mod video;

use dynamo_multimodal::audio::decode::{
    self as audio, DecodeLimits as AudioDecodeLimits, decode_wav_pcm16,
};
use dynamo_multimodal::engine_fields::{EngineField, FieldLayout};
use dynamo_multimodal::image::decode::{DecodeLimits, decode_rgb_exif_transposed};
use dynamo_multimodal::image::resize::Resample;
use dynamo_multimodal::processor::{
    DecodedMedia, Geometry, MmFamilyProcessor, Modality, NamedTensors, PositionOutput,
    ProcessedItem, Tensor, TensorData, TextEncoder,
};
use dynamo_multimodal::registry::{ProcessorSpec, build_processor};
use dynamo_multimodal::video_decode::{
    FrameResize, RgbConversion, Video, VideoDecodeLimits, VideoInfo,
};
use dynamo_multimodal::{MmError, content_hash_bytes, token_layout};

pub use spec::{MmDirFamily, spec_from_model_dir};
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
    /// Decode images as SGLang's loader and `convert("RGB")` do, not by the family.
    exif_rgb: bool,
    binding: spec::Binding,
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
    /// The pipeline for a spec SGLang resolved from the model's HF processor
    /// (`rust_server/multimodal.py::RustMmProcessor.resolve_spec`) or from
    /// its checkpoint directory ([`spec_from_model_dir`]).
    pub fn from_spec(
        spec: ProcessorSpec,
        video: Option<VideoPolicy>,
    ) -> Result<Self, ProcessorError> {
        let limits = DecodeLimits {
            max_pixels: Some(PIL_DECOMPRESSION_BOMB_PIXELS),
            ..DecodeLimits::default()
        };
        Ok(Self {
            exif_rgb: !spec::family_decode(&spec),
            binding: spec::binding(&spec),
            family: build_processor(spec).map_err(mm_error)?,
            limits,
            presize_filter: video::host_presize_filter(),
            video,
        })
    }

    /// Pre-resize video frames with `filter` instead of the host's kernel, to
    /// replay a reference recorded under another torch CPU dispatch.
    pub fn with_presize_filter(self, filter: Resample) -> Self {
        Self {
            presize_filter: filter,
            ..self
        }
    }

    /// The prompt ids to expand, when the family rewrites the prompt text before
    /// it splices media (Nemotron's `<video>`); `None` keeps `input_ids`.
    pub fn rewrite_prompt(
        &self,
        input_ids: &[i32],
        (images, videos): (usize, usize),
        text: &dyn TextEncoder,
    ) -> Result<Option<Vec<i32>>, ProcessorError> {
        let modalities: Vec<Modality> = std::iter::repeat_n(Modality::Image, images)
            .chain(std::iter::repeat_n(Modality::Video, videos))
            .collect();
        (self.family)
            .rewrite_prompt(input_ids, &modalities, text)
            .map_err(mm_error)
    }

    /// Expand an images-only prompt; see [`Self::process_media`].
    pub fn process(&self, input_ids: &[i32], images: &[&[u8]]) -> Result<MmOutput, ProcessorError> {
        self.process_media(input_ids, images, &[], &[], &NoText)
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
        self.expand(input_ids, decoded, text)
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
        let merges = self.binding.merge_videos && modalities.contains(&Modality::Video);
        let mut geometries = vec![None; if merges { order.len() } else { 0 }];
        for (((item, hash), ranges), &slot) in processed
            .into_iter()
            .zip(hashes)
            .zip(expanded.feature_ranges)
            .zip(&order)
        {
            let modality = item.modality;
            if merges && modality == Modality::Video {
                geometries[slot] = item.geometry.clone();
            }
            let (feature, aux) = self.model_inputs(item).map_err(mm_error)?;
            outputs[slot] = Some(MmOutputItem {
                modality,
                feature,
                aux,
                offsets: ranges.iter().map(|r| (r.start, r.end - 1)).collect(),
                hash,
            });
        }
        let mut items = Vec::with_capacity(outputs.len());
        for item in outputs
            .into_iter()
            .map(|item| item.expect("every slot filled"))
        {
            if self.binding.split_runs {
                items.extend(split_runs(item).map_err(mm_error)?);
            } else {
                items.push(item);
            }
        }
        if merges {
            items = merge_videos(items, geometries).map_err(mm_error)?;
        }
        Ok(MmOutput {
            input_ids: expanded.input_ids,
            items,
            positions,
        })
    }

    /// One item's feature and model kwargs as SGLang passes them. Engine fields are
    /// lowered to a batch of one item, and their float field is the feature.
    fn model_inputs(&self, item: ProcessedItem) -> Result<(Tensor, NamedTensors), MmError> {
        let kwarg = |name: &str| {
            let (_, sglang) = self.binding.kwargs.iter().find(|(own, _)| *own == name)?;
            Some(sglang.to_string())
        };
        if !self.binding.engine_fields {
            let kwargs = (item.aux.into_iter())
                .filter_map(|(name, tensor)| Some((kwarg(&name)?, tensor)))
                .collect();
            return Ok((item.feature, kwargs));
        }
        let (mut feature, mut kwargs) = (None, NamedTensors::new());
        for EngineField {
            name,
            mut value,
            layout,
            ..
        } in self.family.engine_fields(item)?
        {
            if layout == FieldLayout::Batched {
                value.shape.insert(0, 1);
            }
            if !matches!(value.data, TensorData::I64(_)) {
                if feature.replace(value).is_some() {
                    return Err(MmError::internal(format!("a second float field {name:?}")));
                }
            } else if let Some(name) = kwarg(name) {
                kwargs.push((name, value));
            }
        }
        let feature = feature.ok_or_else(|| MmError::internal("no float engine field"))?;
        Ok((feature, kwargs))
    }

    /// SGLang's loader applies the EXIF orientation, then `convert("RGB")`, or GLM's
    /// `smart_rgb_conversion`, which also composites alpha.
    fn decode_image(&self, bytes: &[u8]) -> Result<MmDecoded, ProcessorError> {
        let media = if self.exif_rgb {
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

    /// The frames `QwenVLImageProcessor._process_mm_data_uncached` hands HF for one video.
    fn decode_video(&self, video: &MmVideo<'_>) -> Result<MmDecoded, ProcessorError> {
        let sampling = match &self.video {
            Some(VideoPolicy::Qwen(sampling)) => sampling,
            Some(VideoPolicy::AtSource(frames)) => {
                return self.decode_at_source(video, |info| frames.select(&video.hints, info));
            }
            None => return Err("this model takes no video input".into()),
        };
        let config = sampling.config.with_hints(&video.hints).map_err(mm_error)?;
        let mut limits = video_limits();
        let source = Video::open(&video.bytes, &limits).map_err(mm_error)?;
        let info = source.info();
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
        let frames = source
            .decode_with(&indices, Some(&presize), &limits, rgb_conversion(&info))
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
            hash: content_hash_bytes(video.bytes),
        })
    }

    /// The frames `sample` picks from the video's torchcodec `len()` and
    /// `average_fps`, decoded at the source size.
    fn decode_at_source(
        &self,
        video: &MmVideo<'_>,
        sample: impl FnOnce(&VideoInfo) -> Result<Vec<u64>, MmError>,
    ) -> Result<MmDecoded, ProcessorError> {
        let mut limits = video_limits();
        limits.max_output_bytes = MAX_DECODED_BYTES;
        let source = Video::open(&video.bytes, &limits).map_err(mm_error)?;
        let info = source.info();
        let indices = sample(&info).map_err(mm_error)?;
        let frames = source
            .decode_with(&indices, None, &limits, rgb_conversion(&info))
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
            hash: content_hash_bytes(video.bytes),
        })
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

/// Python bounds an encoded video only by the request's `MAX_REQUEST_BYTES`.
fn video_limits() -> VideoDecodeLimits {
    let mut limits = VideoDecodeLimits::default();
    limits.max_input_bytes = MAX_REQUEST_BYTES;
    limits
}

/// torchcodec converts with swscale's x86 SIMD path, except at odd heights,
/// where swscale's generic path (not reproduced) runs.
fn rgb_conversion(info: &VideoInfo) -> RgbConversion {
    match info.height % 2 {
        0 => RgbConversion::Swscale,
        _ => RgbConversion::Float,
    }
}

/// One item per feature run, each with its row of the feature, as
/// `get_new_expanded_mm_items` splits it; a run's hash derives from the item's.
fn split_runs(item: MmOutputItem) -> Result<Vec<MmOutputItem>, MmError> {
    let runs = item.offsets.len();
    if runs == 0 || item.feature.shape.first() != Some(&runs) || !item.aux.is_empty() {
        return Err(MmError::internal(format!(
            "cannot split a feature of shape {:?} into {runs} runs",
            item.feature.shape
        )));
    }
    let run_hash = |run: usize| {
        content_hash_bytes(&[item.hash.to_le_bytes(), (run as u64).to_le_bytes()].concat())
    };
    if runs == 1 {
        return Ok(vec![MmOutputItem {
            hash: run_hash(0),
            ..item
        }]);
    }
    let rows = match &item.feature.data {
        TensorData::F32(values) => split_rows(values, runs, TensorData::F32),
        TensorData::I64(values) => split_rows(values, runs, TensorData::I64),
        TensorData::Bf16(values) => split_rows(values, runs, TensorData::Bf16),
        _ => return Err(MmError::internal("a feature of an unknown dtype")),
    };
    let mut shape = item.feature.shape.clone();
    shape[0] = 1;
    Ok((rows.into_iter().zip(&item.offsets).enumerate())
        .map(|(run, (data, &offset))| MmOutputItem {
            feature: Tensor {
                shape: shape.clone(),
                data,
            },
            aux: NamedTensors::new(),
            offsets: vec![offset],
            hash: run_hash(run),
            ..item
        })
        .collect())
}

/// A request's videos as one item in the first video's place, as Python's Nemotron
/// item holds them: the features joined frame-wise, with each video's frame and group counts.
fn merge_videos(
    items: Vec<MmOutputItem>,
    geometries: Vec<Option<Geometry>>,
) -> Result<Vec<MmOutputItem>, MmError> {
    let Some(first) = items
        .iter()
        .position(|item| item.modality == Modality::Video)
    else {
        return Ok(items);
    };
    let (videos, others): (Vec<_>, Vec<_>) =
        (items.into_iter().zip(geometries)).partition(|(item, _)| item.modality == Modality::Video);
    let mut merged: Vec<_> = others.into_iter().map(|(item, _)| item).collect();
    let mut shape = videos[0].0.feature.shape.clone();
    let (mut frames, mut groups, mut hashes) = (Vec::new(), Vec::new(), Vec::new());
    let (mut data, mut offsets) = (Vec::new(), Vec::new());
    for (video, geometry) in videos {
        if video.feature.shape.get(1..) != shape.get(1..) {
            return Err(MmError::invalid_input(
                "Videos in one request must resize to the same frame size",
            ));
        }
        let (Some(Geometry::FrameGroups { tokens, .. }), TensorData::Bf16(values), true) =
            (&geometry, video.feature.data, video.aux.is_empty())
        else {
            return Err(MmError::internal(
                "a merged video needs frame groups, a bfloat16 feature and no kwargs",
            ));
        };
        frames.push(video.feature.shape[0] as i64);
        groups.push(tokens.len() as i64);
        hashes.extend(video.hash.to_le_bytes());
        data.extend(values);
        offsets.extend(video.offsets);
    }
    shape[0] = frames.iter().sum::<i64>() as usize;
    let counts = |values: Vec<i64>| Tensor {
        shape: vec![values.len()],
        data: TensorData::I64(values),
    };
    let item = MmOutputItem {
        modality: Modality::Video,
        feature: Tensor {
            shape,
            data: TensorData::Bf16(data),
        },
        aux: vec![
            ("frames_per_video".into(), counts(frames)),
            ("frame_groups".into(), counts(groups)),
        ],
        offsets,
        hash: content_hash_bytes(&hashes),
    };
    merged.insert(first, item);
    Ok(merged)
}

fn split_rows<T: Clone>(
    values: &[T],
    rows: usize,
    data: fn(Vec<T>) -> TensorData,
) -> Vec<TensorData> {
    (values.chunks_exact(values.len() / rows))
        .map(|row| data(row.to_vec()))
        .collect()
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
