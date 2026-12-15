//! SGLang's own Qwen-VL video rules, which run before Dynamo's decoder and
//! family processor: how many frames to keep and which (`smart_nframes`, then
//! an int64 `np.linspace`), and the pre-resize to multiples of 28
//! (`preprocess_video`), all from `multimodal/qwen_vl_media_processing.py`.

use dynamo_multimodal::MmError;
use dynamo_multimodal::image::resize::Resample;
use dynamo_multimodal::models::muse_spark::MuseSparkVideoSpec;
use dynamo_multimodal::video::sample::{FrameRule, GlmWalk, SparseClip, plan_frames};
use dynamo_multimodal::video_decode::VideoInfo;

/// The keys of `--mm-process-config {"video": ...}` that `preprocess_video`
/// reads; a request's hints replace some of them ([`VideoConfig::with_hints`]).
/// Numbers are f64 because Python takes ints and floats alike.
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoConfig {
    pub fps: Option<f64>,
    pub nframes: Option<f64>,
    pub min_frames: Option<f64>,
    pub max_frames: Option<f64>,
    pub min_pixels: Option<f64>,
    pub max_pixels: Option<f64>,
    pub total_pixels: Option<f64>,
}

/// A request's `MediaRef` video hints.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Deserialize)]
pub struct VideoHints {
    pub fps: Option<f64>,
    pub num_frames: Option<i64>,
    pub min_frames: Option<i64>,
    pub max_frames: Option<i64>,
}

/// The server's [`VideoConfig`] and `qwen_vl_media_processing.py`'s module constants, as
/// `RustMmProcessor.resolve_spec` reads them at launch (`VIDEO_TOTAL_PIXELS`
/// comes from the environment).
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoSampling {
    pub config: VideoConfig,
    /// `FPS`, `FPS_MIN_FRAMES`, `FPS_MAX_FRAMES` and `FRAME_FACTOR`.
    pub fps: f64,
    pub min_frames: f64,
    pub max_frames: f64,
    pub frame_factor: f64,
    /// `IMAGE_FACTOR`, `VIDEO_MIN_PIXELS`, `VIDEO_MAX_PIXELS`, `VIDEO_TOTAL_PIXELS`.
    pub factor: f64,
    pub min_pixels: f64,
    pub max_pixels: f64,
    pub total_pixels: f64,
}

/// How SGLang picks a video's frames ahead of the model's family processor.
#[derive(Clone, Debug, PartialEq)]
pub enum VideoPolicy {
    /// `qwen_vl_media_processing.py`: `smart_nframes`, then the pre-resize.
    Qwen(VideoSampling),
    /// Frames picked and decoded at the source size; the family resizes them itself.
    AtSource(SourceFrames),
}

/// How a policy that decodes at the source size picks a video's frames.
#[derive(Clone, Debug, PartialEq)]
pub enum SourceFrames {
    /// `glm4v.py::glm_sample_frame_indices`. A request's hints lower `fps` and `max_frames`.
    Glm { fps: f64, max_frames: u32 },
    /// `nano_nemotron_vl.py::parse_video` at the processor's `desired_fps` and
    /// `max_frames`. A request's hints lower them.
    Nemotron { fps: f64, max_frames: i64 },
    /// `muse_spark_omni.py::_video_frames`, from the checkpoint's `video_processor` values.
    Muse(MuseSparkVideoSpec),
}

impl VideoPolicy {
    /// Python's chat path hands a video's hints to every processor as `preprocess_kwargs`,
    /// and only `glm4v.py` reads them.
    pub fn reads_preprocess_kwargs(&self) -> bool {
        matches!(self, Self::AtSource(SourceFrames::Glm { .. }))
    }

    /// `muse_spark_omni.py` hands a `/generate` video object to `load_video`, which refuses it.
    pub fn refuses_video_objects(&self) -> bool {
        matches!(self, Self::AtSource(SourceFrames::Muse(_)))
    }

    /// The token-budget hints Python honors and this pipeline takes but ignores.
    pub fn dropped_hints(&self) -> &'static [&'static str] {
        match self {
            // dynamo-multimodal takes GLM's budgets only from the checkpoint (glm5_next.rs:48).
            Self::AtSource(SourceFrames::Glm { .. }) => {
                &["max_tokens_per_frame", "max_image_tokens"]
            }
            _ => &[],
        }
    }
}

impl SourceFrames {
    /// The frames kept under `hints`, from torchcodec's `len()` and `average_fps`.
    pub(crate) fn select(&self, hints: &VideoHints, info: &VideoInfo) -> Result<Vec<u64>, MmError> {
        let (total, average_fps) = (info.frame_count, info.average_fps);
        match *self {
            // `glm4v.py::glm_sample_and_decode_sync` always sets `max_frames`, so
            // `glm_sample_frame_indices` runs, never HF's `sample_frames`.
            Self::Glm { fps, max_frames } => {
                let (fps, max_frames) = clamp_hints("GLM", hints, fps, max_frames)?;
                glm_frames(total, average_fps, fps, max_frames)
            }
            Self::Nemotron { fps, max_frames } => {
                let (fps, max_frames) = clamp_hints("Nemotron", hints, fps, max_frames)?;
                sample_video_frames(total, average_fps, fps, max_frames)
            }
            // `muse_spark_omni.py` reads no request hints.
            Self::Muse(ref spec) => spec.frame_indices(total, average_fps),
        }
    }
}

/// `MAX_RATIO` of SGLang's `smart_resize`.
const MAX_RATIO: f64 = 200.0;

impl VideoConfig {
    /// The server config with a request's hints over it. `num_frames`
    /// replaces the fps mode and the fps-mode keys replace `nframes`, so the
    /// result never holds both, which `smart_nframes` asserts.
    pub fn with_hints(&self, hints: &VideoHints) -> Result<Self, MmError> {
        let invalid = |message: &str| Err(MmError::invalid_input(message.to_owned()));
        if hints.fps.is_some_and(|fps| !(fps.is_finite() && fps > 0.0)) {
            return invalid("video fps must be a positive finite number");
        }
        let counts = [hints.num_frames, hints.min_frames, hints.max_frames];
        if counts.iter().flatten().any(|&n| n < 1) {
            return invalid("video num_frames, min_frames and max_frames must be at least 1");
        }
        let fps_mode =
            hints.fps.is_some() || hints.min_frames.is_some() || hints.max_frames.is_some();
        let mut config = self.clone();
        match hints.num_frames {
            Some(_) if fps_mode => {
                return invalid(
                    "video num_frames cannot be combined with fps, min_frames or max_frames",
                );
            }
            Some(n) => {
                config.nframes = Some(n as f64);
                (config.fps, config.min_frames, config.max_frames) = (None, None, None);
            }
            None if fps_mode => {
                config.nframes = None;
                config.fps = hints.fps.or(config.fps);
                config.min_frames = hints.min_frames.map(|n| n as f64).or(config.min_frames);
                config.max_frames = hints.max_frames.map(|n| n as f64).or(config.max_frames);
            }
            None => {}
        }
        Ok(config)
    }
}

impl VideoSampling {
    /// `smart_nframes`: the frame count to sample from a video of
    /// `total_frames` frames at `video_fps`.
    pub fn num_frames(
        &self,
        config: &VideoConfig,
        total_frames: u64,
        video_fps: f64,
    ) -> Result<u64, MmError> {
        let factor = self.frame_factor;
        let total = total_frames as f64;
        let nframes = match config.nframes {
            Some(nframes) => round_by_factor(nframes, factor),
            None => {
                let fps = config.fps.unwrap_or(self.fps);
                let min_frames =
                    ceil_by_factor(config.min_frames.unwrap_or(self.min_frames), factor);
                let max_frames = floor_by_factor(
                    config.max_frames.unwrap_or(self.max_frames.min(total)),
                    factor,
                );
                let nframes = total / video_fps * fps;
                floor_by_factor(nframes.max(min_frames).min(max_frames).min(total), factor)
            }
        };
        if !(factor <= nframes && nframes <= total) {
            return Err(MmError::invalid_input(format!(
                "nframes should in interval [{factor}, {total_frames}], but got {nframes}."
            )));
        }
        Ok(nframes as u64)
    }

    /// `preprocess_video`'s pre-resize target `(height, width)` for
    /// `num_frames` frames of `height` x `width`.
    pub fn presize(
        &self,
        config: &VideoConfig,
        num_frames: usize,
        height: usize,
        width: usize,
    ) -> Result<(usize, usize), MmError> {
        let min_pixels = config.min_pixels.unwrap_or(self.min_pixels);
        let total_pixels = config.total_pixels.unwrap_or(self.total_pixels);
        let max_pixels = config
            .max_pixels
            .unwrap_or(self.max_pixels)
            .min(total_pixels / num_frames as f64 * self.frame_factor)
            .max((min_pixels * 1.05).trunc());
        let max_pixels = config.max_pixels.map_or(max_pixels, |m| m.min(max_pixels));
        smart_resize(height, width, self.factor, min_pixels, max_pixels)
    }
}

/// `np.unique(np.linspace(0, total_frames - 1, num=num_frames, dtype=np.int64))`:
/// `i * step` floored, the last pinned to `total_frames - 1`.
pub fn frame_indices(total_frames: u64, num_frames: u64) -> Vec<u64> {
    // A step of at most 1 visits every frame.
    if num_frames >= total_frames {
        return (0..total_frames).collect();
    }
    if num_frames <= 1 {
        return vec![0; num_frames as usize];
    }
    let step = (total_frames - 1) as f64 / (num_frames - 1) as f64;
    let mut indices: Vec<u64> = (0..num_frames)
        .map(|i| (i as f64 * step).floor() as u64)
        .collect();
    indices[num_frames as usize - 1] = total_frames - 1;
    indices
}

/// The server's `fps` and `max_frames` with a request's hints over them, as
/// `glm4v.py::_clamp_glm_video_request_config` merges them: a hint only lowers a value.
fn clamp_hints<T: Copy + Ord + TryFrom<i64>>(
    family: &str,
    hints: &VideoHints,
    fps: f64,
    max_frames: T,
) -> Result<(f64, T), MmError> {
    let unread = [
        ("num_frames", hints.num_frames.is_some()),
        ("min_frames", hints.min_frames.is_some()),
    ];
    if let Some((hint, _)) = unread.iter().find(|(_, set)| *set) {
        return Err(MmError::invalid_input(format!(
            "video input does not take the `{hint}` hint"
        )));
    }
    let invalid = |key: &str| {
        MmError::invalid_input(format!(
            "{family} video {key} must be a positive finite number"
        ))
    };
    let fps = match hints.fps {
        Some(hint) if !(hint.is_finite() && hint > 0.0) => return Err(invalid("fps")),
        Some(hint) => hint.min(fps),
        None => fps,
    };
    let max_frames = match hints.max_frames {
        Some(hint) if hint < 1 => return Err(invalid("max_frames")),
        Some(hint) => T::try_from(hint).map_or(max_frames, |hint| hint.min(max_frames)),
        None => max_frames,
    };
    Ok((fps, max_frames))
}

/// `glm4v.py::glm_sample_frame_indices` over a clip of `total_frames` at `source_fps`;
/// with `max_frames` set, a clip shorter than one step still keeps one frame.
fn glm_frames(
    total_frames: u64,
    source_fps: f64,
    fps: f64,
    max_frames: u32,
) -> Result<Vec<u64>, MmError> {
    let rule = FrameRule::GlmWalk(GlmWalk {
        fps,
        max_frames,
        step_divisor: 1,
        sparse_clip: SparseClip::Walk,
    });
    plan_frames(
        &rule,
        total_frames,
        source_fps,
        Some(total_frames as f64 / source_fps),
    )
}

/// `media_io.py::sample_video_frames`: up to `max_frames` frames at
/// `min(desired_fps, average_fps)`, at least one, spread by an int `np.linspace`.
fn sample_video_frames(
    total_frames: u64,
    average_fps: f64,
    desired_fps: f64,
    max_frames: i64,
) -> Result<Vec<u64>, MmError> {
    if total_frames == 0 {
        return Err(MmError::invalid_input("Video must have at least one frame"));
    }
    let duration = if average_fps > 0.0 {
        total_frames as f64 / average_fps
    } else {
        0.0
    };
    // `math.floor` fails on a non-finite frame count.
    let num_frames = duration * desired_fps.min(average_fps);
    if !num_frames.is_finite() {
        return Err(MmError::invalid_input(format!(
            "cannot sample video at {desired_fps} fps"
        )));
    }
    let num_frames = (num_frames.floor() as u64)
        .min(u64::try_from(max_frames).unwrap_or(0))
        .min(total_frames)
        .max(1);
    Ok(frame_indices(total_frames, num_frames))
}

/// SGLang's own `smart_resize` (not HF's): sides round to `factor` with a
/// floor of `factor`, then shrink or grow toward the pixel bounds.
fn smart_resize(
    height: usize,
    width: usize,
    factor: f64,
    min_pixels: f64,
    max_pixels: f64,
) -> Result<(usize, usize), MmError> {
    let (h, w) = (height as f64, width as f64);
    if h.max(w) / h.min(w) > MAX_RATIO {
        return Err(MmError::invalid_input(format!(
            "absolute aspect ratio must be smaller than {MAX_RATIO}, got {}",
            h.max(w) / h.min(w)
        )));
    }
    let mut h_bar = factor.max(round_by_factor(h, factor));
    let mut w_bar = factor.max(round_by_factor(w, factor));
    if h_bar * w_bar > max_pixels {
        let beta = (h * w / max_pixels).sqrt();
        h_bar = floor_by_factor(h / beta, factor);
        w_bar = floor_by_factor(w / beta, factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels / (h * w)).sqrt();
        h_bar = ceil_by_factor(h * beta, factor);
        w_bar = ceil_by_factor(w * beta, factor);
    }
    Ok((h_bar as usize, w_bar as usize))
}

/// Python's `round(number / factor) * factor`: ties to even.
fn round_by_factor(number: f64, factor: f64) -> f64 {
    (number / factor).round_ties_even() * factor
}

fn ceil_by_factor(number: f64, factor: f64) -> f64 {
    (number / factor).ceil() * factor
}

fn floor_by_factor(number: f64, factor: f64) -> f64 {
    (number / factor).floor() * factor
}

/// `preprocess_video`'s bilinear kernel under ATen's `compute_cpu_capability`: AVX2 and
/// AVX-512 sum alike and round unlike DEFAULT, which `ATEN_CPU_CAPABILITY=default` forces.
fn presize_filter(aten_cpu_capability: Option<&str>, avx2_fma: bool) -> Resample {
    match aten_cpu_capability {
        Some("default") => Resample::AtenF32Bilinear,
        _ if avx2_fma => Resample::AtenF32BilinearAvx2,
        _ => Resample::AtenF32Bilinear,
    }
}

pub(crate) fn host_presize_filter() -> Resample {
    #[cfg(target_arch = "x86_64")]
    let avx2_fma =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2_fma = false;
    presize_filter(
        std::env::var("ATEN_CPU_CAPABILITY").ok().as_deref(),
        avx2_fma,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values from torch 2.14.1's `torch.backends.cpu.get_cpu_capability()`
    /// under each `ATEN_CPU_CAPABILITY`, on hosts with and without AVX2.
    #[test]
    fn presize_filter_follows_torch_dispatch() {
        let cases = [
            (None, true, Resample::AtenF32BilinearAvx2),
            (Some("default"), true, Resample::AtenF32Bilinear),
            (None, false, Resample::AtenF32Bilinear),
        ];
        for (env, avx2_fma, want) in cases {
            assert_eq!(presize_filter(env, avx2_fma), want, "{env:?} {avx2_fma}");
        }
    }

    /// `qwen_vl_media_processing.py`'s constants with `VIDEO_MAX_PIXELS` unset.
    fn sampling() -> VideoSampling {
        VideoSampling {
            config: VideoConfig::default(),
            fps: 2.0,
            min_frames: 4.0,
            max_frames: 768.0,
            frame_factor: 2.0,
            factor: 28.0,
            min_pixels: 100_352.0,
            max_pixels: 602_112.0,
            total_pixels: 90_316_800.0,
        }
    }

    /// Values from Python's `smart_nframes(ele, total_frames, video_fps)`.
    #[test]
    fn num_frames_matches_smart_nframes() {
        let s = sampling();
        let cases: [(VideoConfig, u64, f64, Option<u64>); 8] = [
            (VideoConfig::default(), 300, 30.0, Some(20)),
            (VideoConfig::default(), 60, 24.009_603_841_536_613, Some(4)),
            (
                VideoConfig {
                    fps: Some(1.0),
                    ..Default::default()
                },
                3,
                30.0,
                Some(2),
            ),
            (
                VideoConfig {
                    nframes: Some(7.0),
                    ..Default::default()
                },
                300,
                30.0,
                Some(8),
            ),
            (
                VideoConfig {
                    nframes: Some(5.0),
                    ..Default::default()
                },
                300,
                30.0,
                Some(4),
            ),
            (
                VideoConfig {
                    max_frames: Some(9.0),
                    ..Default::default()
                },
                300,
                30.0,
                Some(8),
            ),
            (
                VideoConfig {
                    min_frames: Some(5.0),
                    ..Default::default()
                },
                300,
                300.0,
                Some(6),
            ),
            (VideoConfig::default(), 1, 30.0, None),
        ];
        for (config, total, fps, want) in cases {
            assert_eq!(
                s.num_frames(&config, total, fps).ok(),
                want,
                "{config:?} {total} {fps}"
            );
        }
    }

    #[test]
    fn frame_indices_match_numpy_int64_linspace() {
        // np.linspace(0, 299, 20, dtype=np.int64)
        assert_eq!(
            frame_indices(300, 20),
            [
                0, 15, 31, 47, 62, 78, 94, 110, 125, 141, 157, 173, 188, 204, 220, 236, 251, 267,
                283, 299
            ]
        );
        assert_eq!(frame_indices(60, 4), [0, 19, 39, 59]);
        assert_eq!(frame_indices(2, 2), [0, 1]);
        // np.unique(np.linspace(0, 4, 9, dtype=np.int64))
        assert_eq!(frame_indices(5, 9), [0, 1, 2, 3, 4]);
        assert!(frame_indices(0, 2).is_empty());
    }

    /// Values from Python's `media_io.sample_video_frames(video, desired_fps=2, max_frames=128)`,
    /// and from `max_frames=-1`.
    #[test]
    fn sample_video_frames_matches_python() {
        let sample = |total, fps| sample_video_frames(total, fps, 2.0, 128).unwrap();
        assert_eq!(
            sample(180, 30.0),
            [0, 16, 32, 48, 65, 81, 97, 113, 130, 146, 162, 179]
        );
        assert_eq!(sample(96, 24.0), [0, 13, 27, 40, 54, 67, 81, 95]);
        assert_eq!(sample(75, 15.0), [0, 8, 16, 24, 32, 41, 49, 57, 65, 74]);
        assert_eq!(sample(30, 30.0), [0, 29]);
        assert_eq!(sample(25, 23.976), [0, 24]);
        assert_eq!(sample(10, 2.0), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(sample(1, 30.0), [0]);
        assert_eq!(sample(3, 30.0), [0]);
        assert_eq!(sample(7, 0.0), [0]);
        let capped = sample(3000, 10.0);
        assert_eq!(capped.len(), 128);
        assert_eq!(capped[..4], [0, 23, 47, 70]);
        assert_eq!(capped[123..], [2904, 2928, 2951, 2975, 2999]);
        assert!(sample_video_frames(0, 30.0, 2.0, 128).is_err());
        assert_eq!(sample_video_frames(180, 30.0, 2.0, -1).unwrap(), [0]);
    }

    /// Python's `math.floor` fails where `duration * fps` is not finite: a 10 s clip at
    /// -inf or -1e308 fps, and a clip without a rate at -inf; a 1/3 s clip at -1e308 keeps one.
    #[test]
    fn sample_video_frames_refuses_a_non_finite_frame_count() {
        assert!(sample_video_frames(300, 30.0, f64::NEG_INFINITY, 128).is_err());
        assert!(sample_video_frames(300, 30.0, -1e308, 128).is_err());
        assert!(sample_video_frames(10, 0.0, f64::NEG_INFINITY, 128).is_err());
        assert_eq!(sample_video_frames(10, 30.0, -1e308, 128).unwrap(), [0]);
    }

    fn hints(fps: Option<f64>, max_frames: Option<i64>) -> VideoHints {
        VideoHints {
            fps,
            max_frames,
            ..Default::default()
        }
    }

    /// Values from Python's `_clamp_glm_video_request_config`, then
    /// `glm_sample_frame_indices`, for a 300-frame clip at 30 fps.
    #[test]
    fn glm_hints_match_python() {
        let pick = |hints: VideoHints, max_frames| {
            let (fps, max_frames) = clamp_hints("GLM", &hints, 2.0, max_frames)?;
            glm_frames(300, 30.0, fps, max_frames)
        };
        let every_half_second: Vec<u64> = (0..20).map(|i| i * 15).collect();
        assert_eq!(pick(hints(None, None), 2048).unwrap(), every_half_second);
        assert_eq!(
            pick(hints(Some(1.0), None), 2048).unwrap(),
            [0, 30, 60, 90, 120, 150, 180, 210, 240, 270]
        );
        assert_eq!(
            pick(hints(Some(4.0), None), 2048).unwrap(),
            every_half_second
        );
        assert_eq!(pick(hints(None, Some(4)), 2048).unwrap(), [0, 99, 199, 299]);
        assert_eq!(
            pick(hints(Some(1.0), Some(4)), 2048).unwrap(),
            [0, 99, 199, 299]
        );
        assert_eq!(
            pick(hints(None, Some(16)), 8).unwrap(),
            [0, 42, 85, 128, 170, 213, 256, 299]
        );
        let error = |hints| pick(hints, 2048).unwrap_err().to_string();
        let num_frames = VideoHints {
            num_frames: Some(6),
            ..Default::default()
        };
        let min_frames = VideoHints {
            min_frames: Some(2),
            fps: Some(1.0),
            ..Default::default()
        };
        assert_eq!(
            error(num_frames),
            "video input does not take the `num_frames` hint"
        );
        assert_eq!(
            error(min_frames),
            "video input does not take the `min_frames` hint"
        );
        for fps in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert_eq!(
                error(hints(Some(fps), None)),
                "GLM video fps must be a positive finite number"
            );
        }
        for max_frames in [0, -3] {
            assert_eq!(
                error(hints(None, Some(max_frames))),
                "GLM video max_frames must be a positive finite number"
            );
        }
    }

    /// Values from Python's `sample_video_frames` at `DESIRED_FPS` and
    /// `MAX_FRAMES`, each lowered by the hint.
    #[test]
    fn nemotron_hints_match_python() {
        let pick = |total, video_fps, hints: VideoHints| {
            let (fps, max_frames) = clamp_hints("Nemotron", &hints, 2.0, 128)?;
            sample_video_frames(total, video_fps, fps, max_frames)
        };
        let default = [0, 16, 32, 48, 65, 81, 97, 113, 130, 146, 162, 179];
        assert_eq!(pick(180, 30.0, hints(None, None)).unwrap(), default);
        assert_eq!(
            pick(180, 30.0, hints(Some(1.0), None)).unwrap(),
            [0, 35, 71, 107, 143, 179]
        );
        assert_eq!(pick(180, 30.0, hints(Some(4.0), None)).unwrap(), default);
        assert_eq!(
            pick(180, 30.0, hints(None, Some(4))).unwrap(),
            [0, 59, 119, 179]
        );
        let capped = pick(3000, 10.0, hints(None, Some(500))).unwrap();
        assert_eq!(capped, pick(3000, 10.0, hints(None, None)).unwrap());
        assert_eq!(capped.len(), 128);
    }

    /// Values from Python's `preprocess_video` sizing.
    #[test]
    fn presize_matches_preprocess_video() {
        let s = sampling();
        let config = VideoConfig::default();
        assert_eq!(s.presize(&config, 4, 288, 352).unwrap(), (280, 364));
        assert_eq!(s.presize(&config, 20, 1080, 1920).unwrap(), (560, 1008));
        assert_eq!(s.presize(&config, 4, 20, 24).unwrap(), (308, 364));
        let capped = VideoConfig {
            max_pixels: Some(50_000.0),
            ..Default::default()
        };
        assert_eq!(s.presize(&capped, 4, 288, 352).unwrap(), (196, 224));
        assert!(s.presize(&config, 4, 10, 2010).is_err(), "aspect ratio");
    }

    #[test]
    fn hints_replace_the_sampling_mode() {
        let server = VideoConfig {
            fps: Some(1.0),
            min_frames: Some(8.0),
            max_pixels: Some(1e5),
            ..Default::default()
        };
        let by_count = server
            .with_hints(&VideoHints {
                num_frames: Some(6),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            by_count,
            VideoConfig {
                nframes: Some(6.0),
                max_pixels: Some(1e5),
                ..Default::default()
            }
        );
        let by_rate = VideoConfig {
            nframes: Some(4.0),
            ..Default::default()
        }
        .with_hints(&VideoHints {
            fps: Some(3.0),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            by_rate,
            VideoConfig {
                fps: Some(3.0),
                ..Default::default()
            }
        );
        for bad in [
            VideoHints {
                fps: Some(1.0),
                num_frames: Some(4),
                ..Default::default()
            },
            VideoHints {
                max_frames: Some(4),
                num_frames: Some(4),
                ..Default::default()
            },
            VideoHints {
                fps: Some(0.0),
                ..Default::default()
            },
            VideoHints {
                num_frames: Some(0),
                ..Default::default()
            },
        ] {
            assert!(server.with_hints(&bad).is_err(), "{bad:?}");
        }
    }
}
