//! Specs `dynamo-multimodal` resolves from a checkpoint directory under SGLang's
//! knobs, given as a merge patch on the spec, with SGLang's video policy for the family.

use std::path::Path;

use dynamo_multimodal::engine_fields::FieldNames;
use dynamo_multimodal::models::qwen_vl::Resampler;
use dynamo_multimodal::registry::{MediaSettings, ModalitySettings, ProcessorSpec};
use serde_json::{Value, json};

use super::{SourceFrames, VideoPolicy, mm_error};
use crate::ProcessorError;

/// A family whose spec comes from the checkpoint directory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MmDirFamily {
    /// GLM-5.3-Flash (`glm5_next`), which `Glm4vImageProcessor` serves.
    Glm5Next,
    /// Inkling and Inkling-Small (`inkling_mm_model`), which `InklingMultimodalProcessor`
    /// serves with PIL Lanczos whatever image processor SGLang loaded.
    Inkling,
    /// Inkling 2 (`inkling2`, `inkling2_loop`), which `Inkling2MultimodalProcessor`
    /// serves with SGLang's own fixed `Inkling2ImageProcessor`.
    Inkling2,
    /// Nemotron 3.5 Super VL (`nemotron_h_omni`), which
    /// `NanoNemotronVLImageProcessor` serves with these server and config values.
    NemotronVl {
        /// `--context-length`, or 8192 when unset.
        max_model_len: u32,
        /// `hf_config.video_target_num_patches` and `video_maintain_aspect_ratio`,
        /// which SGLang reads from `vision_config` and the resolver does not.
        video_target_num_patches: u32,
        video_maintain_aspect_ratio: bool,
        /// `hf_config.video_pruning_rate`, which `--json-model-override-args` can set.
        video_pruning_rate: f64,
        /// `hf_config.desired_fps` and `max_frames`, or `DESIRED_FPS` and `MAX_FRAMES`.
        desired_fps: f64,
        max_frames: i64,
    },
    /// Muse Spark Omni (`muse_spark`), which `MuseSpark1xOmniMultimodalProcessor`
    /// serves: images, and video and audio when the tokenizer names their tokens.
    MuseSpark,
    /// Kimi-K2.5 (`kimi_k25`) images, which `KimiK2_5VLImageProcessor` serves on
    /// its CPU path with the checkpoint's `KimiK25Processor`.
    KimiK25,
    /// Kimi-K3 and K3.1 (`kimi_k3`, `kimi_k31`) images, which `KimiK3ImageProcessor`
    /// serves on its CPU path with the checkpoint's `KimiK3Processor`.
    KimiK3,
    /// Gemma 4 (`gemma4`) images, which `Gemma4SGLangProcessor` serves.
    Gemma4,
    /// Llama 4 (`llama4`) images, which `Mllama4ImageProcessor` serves.
    Llama4,
}

/// `family`'s spec for the checkpoint in `dir`, with the image `resample` of the
/// processor SGLang loaded, and how SGLang samples its videos (`None`: no video).
pub fn spec_from_model_dir(
    family: MmDirFamily,
    dir: &Path,
    resample: Resampler,
) -> Result<(ProcessorSpec, Option<VideoPolicy>), ProcessorError> {
    let patch = match family {
        // `--image-processor-backend` can load another class than the checkpoint declares,
        // and `glm4v.py` splits `max_image_tokens` across a request's videos.
        MmDirFamily::Glm5Next => json!({"resample": resample, "video": {"budget": "split"}}),
        MmDirFamily::NemotronVl {
            max_model_len,
            video_target_num_patches,
            video_maintain_aspect_ratio,
            video_pruning_rate,
            ..
        } => json!({
            "tile_rule": "native_round",
            "request_budget": "text_aware",
            "max_model_len": max_model_len,
            "video": {
                "target_num_patches": video_target_num_patches,
                "maintain_aspect_ratio": video_maintain_aspect_ratio,
                "pruning_rate": video_pruning_rate,
                "missing_fps": "zero",
            },
        }),
        MmDirFamily::Gemma4 => json!({"resample": resample}),
        // `Inkling2ImageProcessor` hard-codes these and never reads processor_config.json;
        // -101 is the renderer's placeholder (`inkling_tokenizer.IMAGE_TOKEN_ID`).
        MmDirFamily::Inkling2 => json!({
            "image_token_id": -101,
            "patch_height": 40,
            "patch_width": 40,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.2613026, 0.2757771],
            "bfloat16": true,
            "temporal_patch_size": 2,
        }),
        // Python resizes these with one kernel under every `--image-processor-backend`,
        // so `resample` does not apply.
        MmDirFamily::Inkling
        | MmDirFamily::MuseSpark
        | MmDirFamily::KimiK25
        | MmDirFamily::KimiK3
        | MmDirFamily::Llama4 => json!({}),
    };
    // A video spec the family refuses turns video off; images still serve.
    let mut image = patch.clone();
    image["video"] = Value::Null;
    let settings = |spec_patch| ModalitySettings {
        spec_patch,
        ..ModalitySettings::default()
    };
    let specs = MediaSettings {
        image: settings(image),
        video: settings(patch),
        ..MediaSettings::default()
    }
    .specs(dir);
    let spec = match specs.video {
        Ok(video) => video.spec,
        Err(_) => specs.image.map_err(mm_error)?.spec,
    };
    let video = match (family, &spec) {
        (MmDirFamily::Glm5Next, ProcessorSpec::Glm5NextImage(spec)) => {
            (spec.planner.video.as_ref()).map(|video| {
                VideoPolicy::AtSource(SourceFrames::Glm {
                    fps: video.fps,
                    max_frames: video.max_frames,
                })
            })
        }
        (
            MmDirFamily::NemotronVl {
                desired_fps,
                max_frames,
                ..
            },
            ProcessorSpec::NemotronVl(spec),
        ) => (spec.video.is_some()).then_some(VideoPolicy::AtSource(SourceFrames::Nemotron {
            fps: desired_fps,
            max_frames,
        })),
        (MmDirFamily::MuseSpark, ProcessorSpec::MuseSparkOmni(spec)) => {
            (spec.video.clone()).map(|muse| VideoPolicy::AtSource(SourceFrames::Muse(muse)))
        }
        (MmDirFamily::Gemma4, ProcessorSpec::Gemma4(_))
        | (MmDirFamily::Inkling, ProcessorSpec::Inkling(_))
        | (MmDirFamily::Inkling2, ProcessorSpec::Inkling2(_))
        | (MmDirFamily::MuseSpark, ProcessorSpec::MuseSpark(_))
        | (MmDirFamily::KimiK25, ProcessorSpec::KimiK25(_))
        | (MmDirFamily::KimiK3, ProcessorSpec::KimiK3(_))
        | (MmDirFamily::Llama4, ProcessorSpec::Llama4(_)) => None,
        _ => return Err(format!("{} does not hold a {family:?} checkpoint", dir.display()).into()),
    };
    Ok((spec, video))
}

/// `spec` as SGLang's loader decodes: the EXIF orientation applied before `convert("RGB")`,
/// through the spec's `exif_transpose` where it has one.
pub(super) fn exif_transposed(spec: ProcessorSpec) -> Result<ProcessorSpec, ProcessorError> {
    let internal = |error: serde_json::Error| ProcessorError::Internal(error.to_string());
    let mut value = serde_json::to_value(&spec).map_err(internal)?;
    let Some(flag) = value.get_mut("exif_transpose") else {
        return Ok(spec);
    };
    *flag = Value::Bool(true);
    serde_json::from_value(value).map_err(internal)
}

/// Whether SGLang applies the EXIF orientation where the family decodes without it
/// and its spec has no `exif_transpose`.
pub(super) fn host_exif(spec: &ProcessorSpec) -> bool {
    matches!(
        spec,
        ProcessorSpec::MuseSpark(_) | ProcessorSpec::MuseSparkOmni(_)
    )
}

/// How SGLang's items take one family's tensors.
pub(super) struct Binding {
    /// SGLang's names for the family's engine fields; `None`: the processed tensors,
    /// whose shape SGLang's items keep where the engine fields flatten them.
    pub names: Option<FieldNames>,
    /// One SGLang item per feature run, as Python's Llama 4 items.
    pub split_runs: bool,
    /// One SGLang item for all of a request's videos, as Python's Nemotron item.
    pub merge_videos: bool,
}

/// SGLang's binding for `spec`: the float field is the feature, and the named
/// integer fields are model kwargs under SGLang's names.
pub(super) fn binding(spec: &ProcessorSpec) -> Binding {
    type Names = &'static [(&'static str, &'static [&'static str])];
    const PIXELS: Names = &[("pixel_values", &["pixel_values"])];
    const GRIDS: Names = &[
        ("image_grid_thw", &["image_grid_thw"]),
        ("pixel_values", &["pixel_values"]),
        ("pixel_values_videos", &["pixel_values_videos"]),
        ("video_grid_thw", &["video_grid_thw"]),
    ];
    let names: Option<Names> = match spec {
        ProcessorSpec::QwenVl(_) | ProcessorSpec::Glm5NextImage(_) => Some(GRIDS),
        ProcessorSpec::Qwen3Asr(_) => Some(&[
            ("feature_attention_mask", &["feature_attention_mask"]),
            ("input_audio_features", &["input_audio_features"]),
        ]),
        ProcessorSpec::DeepseekV41(_) => Some(&[
            ("patches", &["patches"]),
            ("vit_grid", &["n_vit_h", "n_vit_w"]),
        ]),
        ProcessorSpec::KimiK25(_) | ProcessorSpec::KimiK3(_) => Some(&[
            ("grid_thws", &["image_grid_thw"]),
            ("pixel_values", &["pixel_values"]),
        ]),
        ProcessorSpec::Gemma4(_) => Some(&[
            ("pixel_position_ids", &["image_position_ids"]),
            ("pixel_values", &["pixel_values"]),
        ]),
        ProcessorSpec::Inkling2(_) => Some(&[
            ("vision_grid_thw", &["vision_grid_thw"]),
            ("vision_original_thw", &["vision_original_thw"]),
            ("vision_pixels", &["vision_pixels"]),
        ]),
        ProcessorSpec::MuseSpark(_) | ProcessorSpec::MuseSparkOmni(_) => None,
        // An empty map keeps every field: Nemotron's only one is its feature.
        ProcessorSpec::NemotronVl(_) => Some(&[]),
        _ => Some(PIXELS),
    };
    Binding {
        names: names.map(|names| {
            (names.iter())
                .map(|(own, sglang)| {
                    let sglang = sglang.iter().map(|name| name.to_string()).collect();
                    (own.to_string(), sglang)
                })
                .collect()
        }),
        split_runs: matches!(spec, ProcessorSpec::Llama4(_)),
        merge_videos: matches!(spec, ProcessorSpec::NemotronVl(_)),
    }
}
