//! Nemotron's video frame size. Workaround for `dynamo-multimodal` 0.2.52, whose video rule
//! predates sgl-project/sglang#53182; drop at the release that sizes frames as Python does.

use dynamo_multimodal::MmError;
use dynamo_multimodal::image::resize::{Filter, Resample, resize_rgb};
use dynamo_multimodal::models::nemotron_vl::{
    NemotronVlBudget, NemotronVlMissingFps, NemotronVlProcessor, NemotronVlSpec, NemotronVlTileRule,
};
use dynamo_multimodal::processor::DecodedMedia;

/// Resizes a request's frames to Python's size, and returns the family that keeps it: its
/// patch target is the frames' own grid.
pub(super) fn size_videos(
    mut spec: NemotronVlSpec,
    media: &mut [DecodedMedia],
) -> Result<NemotronVlProcessor, MmError> {
    let mut hf = spec.clone();
    if let (Some(video), Some(hf_video)) = (&mut spec.video, &mut hf.video)
        && video.target_num_patches > 0
    {
        // The Hugging Face profile sizes a frame as `get_video_target_size_and_feature_size`.
        hf_video.pruning_rate = 0.0;
        hf_video.missing_fps = NemotronVlMissingFps::Omit;
        hf.tile_rule = NemotronVlTileRule::ClosestPatch;
        hf.request_budget = NemotronVlBudget::PerImage;
        let sizer = NemotronVlProcessor::new(hf)?;
        for item in media {
            let DecodedMedia::Video {
                rgb, height, width, ..
            } = item
            else {
                continue;
            };
            let (h, w) = (*height, *width);
            let plan = sizer.plan_video(w as u32, h as u32, 1)?;
            video.target_num_patches = plan.group_tokens[0] * spec.downsample_factor.pow(2);
            (*height, *width) = (plan.resized_height as usize, plan.resized_width as usize);
            let mut resized = Vec::with_capacity(rgb.len() / (h * w) * *height * *width);
            for frame in rgb.chunks_exact(h * w * 3) {
                let bicubic = Resample::Pil(Filter::Bicubic);
                resized.extend(resize_rgb(frame, h, w, *height, *width, bicubic));
            }
            *rgb = resized;
        }
    }
    NemotronVlProcessor::new(spec)
}
