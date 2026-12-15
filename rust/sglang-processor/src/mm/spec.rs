//! Specs `dynamo-multimodal` resolves from a checkpoint directory, finished
//! for SGLang's pixel pipeline, with SGLang's video policy for the family.

use std::path::Path;

use dynamo_multimodal::models::gemma4::Gemma4Spec;
use dynamo_multimodal::models::glm5_next::Glm5NextVideoBudget;
use dynamo_multimodal::models::nemotron_vl::{
    NemotronVlBudget, NemotronVlMissingFps, NemotronVlProcessor, NemotronVlTileRule,
};
use dynamo_multimodal::models::qwen_vl::Resampler;
use dynamo_multimodal::registry::{self, ProcessorSpec};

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
    match (
        family,
        registry::spec_from_model_dir(dir).map_err(mm_error)?,
    ) {
        (MmDirFamily::Glm5Next, ProcessorSpec::Glm5NextImage(mut spec)) => {
            // `--image-processor-backend` can load another class than the checkpoint declares.
            spec.resample = resample;
            if let Some(video) = &mut spec.planner.video {
                // `glm4v.py` splits `max_image_tokens` across a request's videos.
                video.budget = Glm5NextVideoBudget::Split;
            }
            let video = (spec.planner.video.as_ref()).map(|video| {
                VideoPolicy::AtSource(SourceFrames::Glm {
                    fps: video.fps,
                    max_frames: video.max_frames,
                })
            });
            Ok((ProcessorSpec::Glm5NextImage(spec), video))
        }
        (
            MmDirFamily::NemotronVl {
                max_model_len,
                video_target_num_patches,
                video_maintain_aspect_ratio,
                video_pruning_rate,
                desired_fps,
                max_frames,
            },
            ProcessorSpec::NemotronVl(mut spec),
        ) => {
            spec.tile_rule = NemotronVlTileRule::NativeRound;
            spec.request_budget = NemotronVlBudget::TextAware;
            spec.max_model_len = max_model_len;
            if let Some(video) = &mut spec.video {
                video.target_num_patches = video_target_num_patches;
                video.maintain_aspect_ratio = video_maintain_aspect_ratio;
                video.pruning_rate = video_pruning_rate;
                video.missing_fps = NemotronVlMissingFps::Zero;
            }
            // A video spec the family refuses turns video off; images still serve.
            if spec.video.is_some() && NemotronVlProcessor::new(spec.clone()).is_err() {
                spec.video = None;
            }
            let video =
                (spec.video.is_some()).then_some(VideoPolicy::AtSource(SourceFrames::Nemotron {
                    fps: desired_fps,
                    max_frames,
                }));
            Ok((ProcessorSpec::NemotronVl(spec), video))
        }
        // `--image-processor-backend` can load another class than the checkpoint declares.
        (MmDirFamily::Gemma4, ProcessorSpec::Gemma4(spec)) => {
            Ok((ProcessorSpec::Gemma4(Gemma4Spec { resample, ..spec }), None))
        }
        // Python resizes these with one kernel under every `--image-processor-backend`,
        // so `resample` does not apply.
        (MmDirFamily::Inkling, spec @ ProcessorSpec::Inkling(_))
        | (MmDirFamily::MuseSpark, spec @ ProcessorSpec::MuseSpark(_))
        | (MmDirFamily::KimiK25, spec @ ProcessorSpec::KimiK25(_))
        | (MmDirFamily::Llama4, spec @ ProcessorSpec::Llama4(_)) => Ok((spec, None)),
        (MmDirFamily::MuseSpark, ProcessorSpec::MuseSparkOmni(spec)) => {
            let video =
                (spec.video.clone()).map(|muse| VideoPolicy::AtSource(SourceFrames::Muse(muse)));
            Ok((ProcessorSpec::MuseSparkOmni(spec), video))
        }
        _ => Err(format!("{} does not hold a {family:?} checkpoint", dir.display()).into()),
    }
}

/// Whether SGLang decodes as the family does: GLM's `smart_rgb_conversion` applies the EXIF
/// orientation, and Inkling reads the raw bytes without it.
pub(super) fn family_decode(spec: &ProcessorSpec) -> bool {
    matches!(
        spec,
        ProcessorSpec::Glm5NextImage(_) | ProcessorSpec::Inkling(_)
    )
}

/// How SGLang's items take one family's tensors.
pub(super) struct Binding {
    /// From the family's engine fields, else from its processed tensors.
    pub engine_fields: bool,
    /// The integer tensors SGLang passes as model kwargs, each with its name there.
    pub kwargs: &'static [(&'static str, &'static str)],
    /// One SGLang item per feature run, as Python's Llama 4 items.
    pub split_runs: bool,
    /// One SGLang item for all of a request's videos, as Python's Nemotron item.
    pub merge_videos: bool,
}

/// SGLang's binding for `spec`: the engine fields unless SGLang's items hold the
/// processed tensors, and the integer kwargs under SGLang's names.
pub(super) fn binding(spec: &ProcessorSpec) -> Binding {
    const GRIDS: &[(&str, &str)] = &[
        ("image_grid_thw", "image_grid_thw"),
        ("video_grid_thw", "video_grid_thw"),
    ];
    let (engine_fields, kwargs): (bool, &[(&str, &str)]) = match spec {
        ProcessorSpec::QwenVl(_) | ProcessorSpec::Glm5NextImage(_) => (true, GRIDS),
        ProcessorSpec::Qwen3Asr(_) => (
            true,
            &[("feature_attention_mask", "feature_attention_mask")],
        ),
        ProcessorSpec::DeepseekV41(_) => (false, &[("n_vit_h", "n_vit_h"), ("n_vit_w", "n_vit_w")]),
        ProcessorSpec::KimiK25(_) => (true, &[("grid_thws", "image_grid_thw")]),
        ProcessorSpec::MuseSpark(_)
        | ProcessorSpec::MuseSparkOmni(_)
        | ProcessorSpec::NemotronVl(_) => (false, &[]),
        ProcessorSpec::Gemma4(_) => (true, &[("pixel_position_ids", "image_position_ids")]),
        _ => (true, &[]),
    };
    Binding {
        engine_fields,
        kwargs,
        split_runs: matches!(spec, ProcessorSpec::Llama4(_)),
        merge_videos: matches!(spec, ProcessorSpec::NemotronVl(_)),
    }
}
