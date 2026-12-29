//! Specs `dynamo-multimodal` resolves from a checkpoint directory under SGLang's
//! knobs, given as a merge patch on the spec, with SGLang's video policy for the family.

use std::path::Path;

use dynamo_multimodal::models::qwen_vl::Resampler;
use dynamo_multimodal::registry::{MediaSettings, ModalitySettings, ProcessorSpec};
use serde_json::{Value, json};

use super::{SourceFrames, VideoPolicy, mm_error};
use crate::ProcessorError;

/// A family whose spec comes from the checkpoint directory, by its `RustMmFamily.name`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MmDirFamily {
    /// GLM-5.3-Flash.
    Glm5Next,
    DeepseekV41,
    Inkling,
    /// Nemotron 3.5 Super VL, with the server and `hf_config` values of `RustMmNemotronSpec`.
    NemotronVl {
        max_model_len: u32,
        video_target_num_patches: u32,
        video_maintain_aspect_ratio: bool,
        video_pruning_rate: f64,
        desired_fps: f64,
        max_frames: u32,
    },
    /// Muse Spark Omni: images, and video and audio when the tokenizer names their tokens.
    MuseSpark,
    /// Kimi-K2.5 images.
    KimiK25,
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
        // Python resizes these with one kernel under every `--image-processor-backend`,
        // so `resample` does not apply.
        MmDirFamily::DeepseekV41
        | MmDirFamily::Inkling
        | MmDirFamily::MuseSpark
        | MmDirFamily::KimiK25
        | MmDirFamily::Llama4 => json!({}),
    };
    let Value::Object(patch) = patch else {
        unreachable!("every family's patch is a JSON object");
    };
    // A video spec the family refuses turns video off; images still serve.
    let mut image = patch.clone();
    image.insert("video".into(), Value::Null);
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
        (MmDirFamily::DeepseekV41, ProcessorSpec::DeepseekV41(_))
        | (MmDirFamily::Inkling, ProcessorSpec::Inkling(_))
        | (MmDirFamily::MuseSpark, ProcessorSpec::MuseSpark(_))
        | (MmDirFamily::KimiK25, ProcessorSpec::KimiK25(_))
        | (MmDirFamily::Llama4, ProcessorSpec::Llama4(_)) => None,
        _ => return Err(format!("{} does not hold a {family:?} checkpoint", dir.display()).into()),
    };
    Ok((spec, video))
}

/// How SGLang's items take one family's tensors.
pub(super) struct Binding {
    /// One SGLang item per feature run, as Python's Llama 4 items.
    pub split_runs: bool,
    /// One SGLang item for all of a request's videos, as Python's Nemotron item.
    pub merge_videos: bool,
    /// `apply_exif_orientation`: decode as `exif_transpose(...).convert("RGB")`, where
    /// every other family decodes as its own processor does.
    pub exif_transpose: bool,
}

pub(super) fn binding(spec: &ProcessorSpec) -> Binding {
    Binding {
        split_runs: matches!(spec, ProcessorSpec::Llama4(_)),
        merge_videos: matches!(spec, ProcessorSpec::NemotronVl(_)),
        exif_transpose: matches!(
            spec,
            ProcessorSpec::QwenVl(_)
                | ProcessorSpec::DeepseekV41(_)
                | ProcessorSpec::KimiK25(_)
                | ProcessorSpec::NemotronVl(_)
                | ProcessorSpec::MuseSpark(_)
                | ProcessorSpec::MuseSparkOmni(_)
        ),
    }
}
