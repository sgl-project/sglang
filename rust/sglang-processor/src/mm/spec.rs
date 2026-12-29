//! Specs `dynamo-multimodal` resolves from a checkpoint directory under SGLang's
//! knobs, given as a merge patch on the spec, with SGLang's video policy for the family.

use std::path::Path;

use dynamo_multimodal::models::muse_spark::MuseSparkOmniSpec;
use dynamo_multimodal::models::qwen_vl::Resampler;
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

/// The spec of the checkpoint in `dir`, with the image `resample` of the processor SGLang
/// loaded, and how SGLang samples its videos (`None`: no video). Nemotron needs `nemotron`.
pub fn spec_from_model_dir(
    dir: &Path,
    resample: Resampler,
    nemotron: Option<NemotronValues>,
) -> Result<(ProcessorSpec, Option<VideoPolicy>), ProcessorError> {
    let spec = registry::spec_from_model_dir(dir).map_err(mm_error)?;
    let patch = match (&spec, nemotron) {
        // `--image-processor-backend` can load another class than the checkpoint declares,
        // and `glm4v.py` splits `max_image_tokens` across a request's videos.
        (ProcessorSpec::Glm5NextImage(_), _) => {
            json!({"resample": resample, "video": {"budget": "split"}})
        }
        (ProcessorSpec::NemotronVl(_), Some(values)) => json!({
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
        (ProcessorSpec::NemotronVl(_), None) => return Err("Nemotron needs its values".into()),
        // Python resizes the others with one kernel under every `--image-processor-backend`,
        // so `resample` does not apply.
        _ => json!({}),
    };
    let patch = patch.as_object().expect("every patch is a JSON object");
    let spec = spec.merge_patch(patch).map_err(mm_error)?;
    // The launch serves a spec refused here with SGLang's Python processor.
    build_processor(spec.clone()).map_err(mm_error)?;
    let frames = match &spec {
        ProcessorSpec::Glm5NextImage(spec) => {
            (spec.planner.video.as_ref()).map(|video| SourceFrames::Glm {
                fps: video.fps,
                max_frames: video.max_frames,
            })
        }
        ProcessorSpec::NemotronVl(spec) => {
            (spec.video.as_ref().and(nemotron)).map(|values| SourceFrames::Nemotron {
                fps: values.desired_fps,
                max_frames: values.max_frames,
            })
        }
        ProcessorSpec::MuseSparkOmni(MuseSparkOmniSpec {
            video: Some(video),
            audio: Some(_),
            ..
        }) => Some(SourceFrames::Muse(video.clone())),
        ProcessorSpec::MuseSparkOmni(_) | ProcessorSpec::MuseSpark(_) => {
            return Err(
                "muse_spark: SGLang needs the checkpoint's video and audio settings".into(),
            );
        }
        _ => None,
    };
    Ok((spec, frames.map(VideoPolicy::AtSource)))
}
