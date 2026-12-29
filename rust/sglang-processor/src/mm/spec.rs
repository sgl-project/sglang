//! Specs `dynamo-multimodal` resolves from a checkpoint directory under SGLang's
//! knobs, given as a merge patch on the spec, with SGLang's video policy for the family.

use std::path::Path;

use dynamo_multimodal::models::muse_spark::MuseSparkOmniSpec;
use dynamo_multimodal::registry::{self, ProcessorSpec, build_processor};
use serde_json::json;

use super::{SourceFrames, VideoPolicy, mm_error};
use crate::ProcessorError;

/// The server and `hf_config` values of `RustMmNemotronSpec` that Rust reads.
#[derive(Clone, Copy, Debug, serde::Deserialize)]
pub struct NemotronValues {
    pub max_model_len: u32,
    pub video_target_num_patches: u32,
    pub video_maintain_aspect_ratio: bool,
    pub video_pruning_rate: f64,
    pub desired_fps: f64,
    pub max_frames: u32,
}

/// The spec of the checkpoint in `dir`, and how SGLang samples its videos (`None`: no
/// video). Nemotron needs `nemotron`.
pub fn spec_from_model_dir(
    dir: &Path,
    nemotron: Option<NemotronValues>,
) -> Result<(ProcessorSpec, Option<VideoPolicy>), ProcessorError> {
    let spec = registry::spec_from_model_dir(dir).map_err(mm_error)?;
    let (patch, frames) = match (&spec, nemotron) {
        // The launch takes only `Glm5NextImageProcessor`, whatever the checkpoint declares,
        // and `glm4v.py` splits `max_image_tokens` across a request's videos.
        (ProcessorSpec::Glm5NextImage(spec), _) => (
            json!({"resample": "aten_u8", "video": {"budget": "split"}}),
            (spec.planner.video.as_ref()).map(|video| SourceFrames::Glm {
                fps: video.fps,
                max_frames: video.max_frames,
            }),
        ),
        (ProcessorSpec::NemotronVl(spec), Some(values)) => (
            json!({
                "tile_rule": "native_round",
                "request_budget": "text_aware",
                "max_model_len": values.max_model_len,
                "video": {
                    "target_num_patches": values.video_target_num_patches,
                    "maintain_aspect_ratio": values.video_maintain_aspect_ratio,
                    "pruning_rate": values.video_pruning_rate,
                    "missing_fps": "zero",
                },
            }),
            spec.video.as_ref().map(|_| SourceFrames::Nemotron {
                fps: values.desired_fps,
                max_frames: values.max_frames,
            }),
        ),
        (ProcessorSpec::NemotronVl(_), None) => return Err("Nemotron needs its values".into()),
        (
            ProcessorSpec::MuseSparkOmni(MuseSparkOmniSpec {
                video: Some(video), ..
            }),
            _,
        ) => (json!({}), Some(SourceFrames::Muse(video.clone()))),
        (ProcessorSpec::MuseSparkOmni(_) | ProcessorSpec::MuseSpark(_), _) => {
            return Err("muse_spark: SGLang needs the checkpoint's video settings".into());
        }
        _ => (json!({}), None),
    };
    let patch = patch.as_object().expect("every patch is a JSON object");
    let spec = spec.merge_patch(patch).map_err(mm_error)?;
    // The launch serves a spec refused here with SGLang's Python processor.
    build_processor(spec.clone()).map_err(mm_error)?;
    Ok((spec, frames.map(VideoPolicy::AtSource)))
}
