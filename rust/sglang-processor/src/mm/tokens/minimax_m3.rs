// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Exact visual-token computation for MiniMax-M3 / MiniMax-M3.1 VLMs.
//!
//! Mirrors `python/sglang/srt/multimodal/processors/minimax_m3_vl.py`
//! (`_compute_aligned_size`, `_resize_image_to_long_side`,
//! `_resize_image_to_max_pixels`, and `_image_placeholder_text`).

use serde_json::{Map, Value};

use super::{FallbackReason, ImageSize, TokenComputation, generic};

/// Per-image pixel cap enforced by MiniMax-M3 (`MAX_IMAGE_PIXELS`).
const MAX_IMAGE_PIXELS: u64 = 12_845_056;
/// Minimum short side enforced by `_compute_aligned_size` (`MIN_SHORT_SIDE`).
const MIN_SHORT_SIDE: u32 = 112;
const MIN_LONG_SIDE_PIXEL: u32 = 112;
const MAX_LONG_SIDE_PIXEL: u32 = 3584;
const MAX_ASPECT_RATIO: f64 = 200.0;
const DEFAULT_IMAGE_LONG_SIDE: u32 = 2016;
/// `qwen_vl_media_processing.MIN_PIXELS` used by `smart_resize` default.
const SMART_RESIZE_MIN_PIXELS: u64 = 4 * 28 * 28;
/// `IMAGE_START_TOKEN` + `IMAGE_END_TOKEN` emitted around image tokens in
/// `_image_placeholder_text`.
const IMAGE_BOUNDARY_TOKENS: usize = 2;

/// Effective server-level `max_pixels` override (`--mm-process-config`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectiveMaxPixels {
    /// Confirmed from Engine runtime `/server_info`: either `Some(n)` or
    /// `None` (confirmed no server `max_pixels` override).
    Known(Option<u64>),
    /// Engine runtime `mm_process_config` is unknown (not yet introspected or
    /// heterogeneous across workers). Requests without a per-image
    /// `max_long_side_pixel` cannot promise `Exact`.
    Unknown,
}

/// Validated MiniMax-M3 vision preprocessing configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MiniMaxM3VisionConfig {
    pub patch_size: u32,
    pub merge_size: u32,
    /// Effective server-level `--mm-process-config '{"image": {"max_pixels": ...}}'`.
    pub max_pixels: EffectiveMaxPixels,
}

impl MiniMaxM3VisionConfig {
    pub const fn factor(&self) -> u32 {
        self.patch_size.saturating_mul(self.merge_size)
    }

    /// Update effective runtime `mm_process_config` once introspected from the
    /// Engine's `/server_info`.
    pub fn with_mm_process_config(&self, mm_process_config: Option<&Value>) -> Self {
        Self {
            max_pixels: parse_effective_max_pixels(mm_process_config),
            ..*self
        }
    }

    /// Resolve from checkpoint `config.json`, `preprocessor_config.json`, and
    /// optional effective runtime `mm_process_config`.
    ///
    /// Mirrors `_get_minimax_m31_processor` in
    /// `python/sglang/srt/hf_transformers/processor.py`:
    /// - `patch_size`: `preprocessor_config.patch_size` -> `vision_config.patch_size` -> `14`
    /// - `merge_size`: `preprocessor_config.img_token_compression_config.spatial_merge_size`
    ///   -> `preprocessor_config.merge_size` -> `vision_config.spatial_merge_size` -> `2`
    pub fn from_configs(
        model_config: Option<&Value>,
        preprocessor_config: Option<&Value>,
        mm_process_config: Option<&Value>,
    ) -> Option<Self> {
        let model_type = model_config?.get("model_type")?.as_str()?;
        if model_type != "minimax_m3_vl" {
            return None;
        }
        let vision_cfg = model_config.and_then(|c| c.get("vision_config"));
        let compression = preprocessor_config.and_then(|p| p.get("img_token_compression_config"));
        let patch_size = match preprocessor_config
            .and_then(|p| p.get("patch_size"))
            .or_else(|| vision_cfg.and_then(|v| v.get("patch_size")))
        {
            Some(v) => v.as_u64().and_then(|n| u32::try_from(n).ok())?,
            None => 14,
        };
        let merge_size = match compression
            .and_then(|c| c.get("spatial_merge_size"))
            .or_else(|| preprocessor_config.and_then(|p| p.get("merge_size")))
            .or_else(|| vision_cfg.and_then(|v| v.get("spatial_merge_size")))
        {
            Some(v) => v.as_u64().and_then(|n| u32::try_from(n).ok())?,
            None => 2,
        };
        if patch_size == 0 || merge_size == 0 {
            return None;
        }
        Some(Self {
            patch_size,
            merge_size,
            max_pixels: parse_effective_max_pixels(mm_process_config),
        })
    }
}

fn parse_effective_max_pixels(mm_process_config: Option<&Value>) -> EffectiveMaxPixels {
    let Some(cfg) = mm_process_config else {
        return EffectiveMaxPixels::Unknown;
    };
    let Some(val) = cfg.get("image").and_then(|img| img.get("max_pixels")) else {
        return EffectiveMaxPixels::Known(None);
    };
    if val.is_null() {
        return EffectiveMaxPixels::Known(None);
    }
    // Python's `smart_resize` compares `area > max_pixels` directly as a JSON
    // number (int or finite positive float); string values raise TypeError in
    // Python and must NOT be treated as exact.
    if let Some(v) = val.as_u64() {
        return if v > 0 {
            EffectiveMaxPixels::Known(Some(v))
        } else {
            EffectiveMaxPixels::Unknown
        };
    }
    if let Some(f) = val.as_f64() {
        if f.is_finite() && f > 0.0 && f.fract() == 0.0 && f <= (u64::MAX as f64) {
            return EffectiveMaxPixels::Known(Some(f as u64));
        }
    }
    EffectiveMaxPixels::Unknown
}

/// Exact MiniMax-M3 visual token count (grid tokens + 2 boundary tokens), or
/// explicit [`TokenComputation::Heuristic`] fallback when dimensions are
/// missing, server `max_pixels` is unknown for a request without
/// `max_long_side_pixel`, or request options fall outside the valid spec.
pub fn compute(
    size: Option<ImageSize>,
    options: Option<&Map<String, Value>>,
    config: &MiniMaxM3VisionConfig,
) -> TokenComputation {
    let Some(ImageSize { width, height }) = size.filter(|s| s.width > 0 && s.height > 0) else {
        return generic::compute(None, FallbackReason::MissingImageDimensions);
    };
    let factor = config.factor();
    if factor == 0 {
        return generic::compute(size, FallbackReason::MissingProcessorConfig);
    }

    let limit = match parse_max_long_side_pixel(options, factor) {
        Ok(limit) => limit,
        Err(()) => return generic::compute(size, FallbackReason::UnknownPreprocessingRules),
    };

    // Per M3 priority, an explicit `max_long_side_pixel` overrides server
    // `max_pixels`, so it can still be computed exactly even when server
    // `mm_process_config` has not been introspected yet.
    let (resized, exact) = match (limit, config.max_pixels) {
        (None, EffectiveMaxPixels::Known(Some(max_pixels))) => {
            (smart_resize(height, width, factor, max_pixels), true)
        }
        (None, EffectiveMaxPixels::Unknown) => {
            let dims = compute_aligned_size(height, width, factor, DEFAULT_IMAGE_LONG_SIDE)
                .and_then(|(h, w)| {
                    ((u64::from(h) * u64::from(w)) <= MAX_IMAGE_PIXELS).then_some((h, w))
                });
            (dims, false)
        }
        _ => {
            let cap = limit.unwrap_or(DEFAULT_IMAGE_LONG_SIDE);
            let dims = compute_aligned_size(height, width, factor, cap).and_then(|(h, w)| {
                ((u64::from(h) * u64::from(w)) <= MAX_IMAGE_PIXELS).then_some((h, w))
            });
            (dims, true)
        }
    };

    let Some((new_h, new_w)) = resized else {
        return generic::compute(size, FallbackReason::UnknownPreprocessingRules);
    };
    let grid_tokens = ((new_h / factor) as usize).saturating_mul((new_w / factor) as usize);
    let total = grid_tokens.saturating_add(IMAGE_BOUNDARY_TOKENS);
    if exact {
        TokenComputation::Exact(total)
    } else {
        TokenComputation::Heuristic {
            estimated: total,
            reason: FallbackReason::MissingProcessorConfig,
        }
    }
}

/// Matches `_check_max_long_side_pixel` in `minimax_m3_vl.py` and Pydantic's
/// `Optional[int]` coercion on `ImageURL.max_long_side_pixel` (accepting
/// integer JSON numbers, exact-integer floats such as `560.0`, and decimal
/// integer strings such as `"560"`).
fn parse_max_long_side_pixel(
    options: Option<&Map<String, Value>>,
    factor: u32,
) -> Result<Option<u32>, ()> {
    let Some(value) = options.and_then(|m| m.get("max_long_side_pixel")) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let v =
        u32::try_from(crate::media_options::unsigned_integer(value).ok_or(())?).map_err(|_| ())?;
    if !(MIN_LONG_SIDE_PIXEL..=MAX_LONG_SIDE_PIXEL).contains(&v) || v % factor != 0 {
        return Err(());
    }
    Ok(Some(v))
}

/// Matches `_compute_aligned_size(height, width, factor, max_long_side_pixel)`
/// in `minimax_m3_vl.py`, using `round_ties_even` to match Python `round()`.
fn compute_aligned_size(
    height: u32,
    width: u32,
    factor: u32,
    max_long_side_pixel: u32,
) -> Option<(u32, u32)> {
    let long = height.max(width);
    let short = height.min(width);
    if short == 0 || f64::from(long) / f64::from(short) > MAX_ASPECT_RATIO {
        return None;
    }
    let cap = max_long_side_pixel - (max_long_side_pixel % factor);
    if cap == 0 {
        return None;
    }
    let beta = if long > cap {
        f64::from(cap) / f64::from(long)
    } else if short < MIN_SHORT_SIDE {
        (f64::from(MIN_SHORT_SIDE) / f64::from(short)).min(f64::from(cap) / f64::from(long))
    } else {
        1.0
    };
    let f = f64::from(factor);
    let new_h = ((f64::from(height) * beta / f).round_ties_even() as u32)
        .saturating_mul(factor)
        .max(factor);
    let new_w = ((f64::from(width) * beta / f).round_ties_even() as u32)
        .saturating_mul(factor)
        .max(factor);
    Some((new_h, new_w))
}

/// Matches `qwen_vl_media_processing.smart_resize(height, width, factor, max_pixels)`.
fn smart_resize(height: u32, width: u32, factor: u32, max_pixels: u64) -> Option<(u32, u32)> {
    let long = height.max(width);
    let short = height.min(width);
    if short == 0 || f64::from(long) / f64::from(short) > MAX_ASPECT_RATIO {
        return None;
    }
    let f = f64::from(factor);
    let round_by_factor = |n: u32| -> u32 {
        ((f64::from(n) / f).round_ties_even() as u32)
            .saturating_mul(factor)
            .max(factor)
    };
    let mut h_bar = round_by_factor(height);
    let mut w_bar = round_by_factor(width);
    let area = u64::from(h_bar).saturating_mul(u64::from(w_bar));
    if area > max_pixels {
        let beta = ((f64::from(height) * f64::from(width)) / (max_pixels as f64)).sqrt();
        h_bar = ((f64::from(height) / beta / f).floor() as u32)
            .saturating_mul(factor)
            .max(factor);
        w_bar = ((f64::from(width) / beta / f).floor() as u32)
            .saturating_mul(factor)
            .max(factor);
    } else if area < SMART_RESIZE_MIN_PIXELS {
        let beta =
            ((SMART_RESIZE_MIN_PIXELS as f64) / (f64::from(height) * f64::from(width))).sqrt();
        h_bar = ((f64::from(height) * beta / f).ceil() as u32)
            .saturating_mul(factor)
            .max(factor);
        w_bar = ((f64::from(width) * beta / f).ceil() as u32)
            .saturating_mul(factor)
            .max(factor);
    }
    Some((h_bar, w_bar))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn default_m3() -> MiniMaxM3VisionConfig {
        MiniMaxM3VisionConfig {
            patch_size: 14,
            merge_size: 2,
            max_pixels: EffectiveMaxPixels::Known(None),
        }
    }

    #[test]
    fn matches_python_minimax_m3_visual_token_counts_exact() {
        let cfg = default_m3();
        let cases: &[(u32, u32, Option<u32>, usize)] = &[
            // (width, height, max_long_side_pixel, expected grid tokens + 2 boundary)
            (2240, 1120, Some(560), 200 + 2),
            (2240, 1120, Some(1120), 800 + 2),
            (2240, 1140, Some(560), 200 + 2),
            (560, 56, None, 160 + 2),
            (2016, 2016, Some(2016), 5184 + 2),
            (3840, 1080, None, 1440 + 2),
            (112, 112, None, 16 + 2),
        ];
        for &(width, height, limit, expected) in cases {
            let opts = limit.map(|v| {
                let mut m = Map::new();
                m.insert("max_long_side_pixel".into(), json!(v));
                m
            });
            assert_eq!(
                compute(Some(ImageSize { width, height }), opts.as_ref(), &cfg),
                TokenComputation::Exact(expected),
                "mismatch for {width}x{height} limit={limit:?}"
            );
        }
    }

    #[test]
    fn supports_server_max_pixels_when_per_image_limit_absent() {
        let cfg = MiniMaxM3VisionConfig {
            patch_size: 14,
            merge_size: 2,
            max_pixels: EffectiveMaxPixels::Known(Some(28 * 28 * 200)),
        };
        assert_eq!(
            compute(
                Some(ImageSize {
                    width: 2240,
                    height: 1120,
                }),
                None,
                &cfg,
            ),
            TokenComputation::Exact(200 + 2)
        );
    }

    #[test]
    fn unknown_server_max_pixels_is_heuristic_unless_request_sets_long_side() {
        let cfg = MiniMaxM3VisionConfig {
            patch_size: 14,
            merge_size: 2,
            max_pixels: EffectiveMaxPixels::Unknown,
        };
        // Without per-image `max_long_side_pixel`, unknown server `max_pixels`
        // must NOT claim `Exact`.
        assert_eq!(
            compute(
                Some(ImageSize {
                    width: 2240,
                    height: 1120,
                }),
                None,
                &cfg,
            ),
            TokenComputation::Heuristic {
                estimated: 2594,
                reason: FallbackReason::MissingProcessorConfig,
            }
        );
        // With explicit valid `max_long_side_pixel`, M3 ignores server
        // `max_pixels`, so Exact is still valid.
        let mut opts = Map::new();
        opts.insert("max_long_side_pixel".into(), json!(560));
        assert_eq!(
            compute(
                Some(ImageSize {
                    width: 2240,
                    height: 1120,
                }),
                Some(&opts),
                &cfg,
            ),
            TokenComputation::Exact(202)
        );
    }

    #[test]
    fn falls_back_with_reason_on_missing_size_or_invalid_option() {
        let cfg = default_m3();
        assert_eq!(
            compute(None, None, &cfg),
            TokenComputation::Heuristic {
                estimated: super::super::UNKNOWN_IMAGE_TOKENS,
                reason: FallbackReason::MissingImageDimensions,
            }
        );
        let mut bad = Map::new();
        bad.insert("max_long_side_pixel".into(), json!(500)); // not multiple of 28
        assert!(matches!(
            compute(
                Some(ImageSize {
                    width: 560,
                    height: 280,
                }),
                Some(&bad),
                &cfg,
            ),
            TokenComputation::Heuristic {
                reason: FallbackReason::UnknownPreprocessingRules,
                ..
            }
        ));
    }

    #[test]
    fn resolves_from_official_checkpoint_configs() {
        // Official MiniMax-M3 / MiniMax-M3.1-Flash checkpoint schema uses
        // `img_token_compression_config.spatial_merge_size` (no top-level `merge_size`).
        let model_cfg = json!({"model_type": "minimax_m3_vl"});
        let official_preproc = json!({
            "patch_size": 14,
            "img_token_compression_config": {
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            }
        });
        let cfg = MiniMaxM3VisionConfig::from_configs(
            Some(&model_cfg),
            Some(&official_preproc),
            Some(&json!({})),
        )
        .expect("official M3 config");
        assert_eq!(cfg.factor(), 28);
        assert_eq!(cfg.max_pixels, EffectiveMaxPixels::Known(None));

        let with_cap = cfg.with_mm_process_config(Some(&json!({"image": {"max_pixels": 156800}})));
        assert_eq!(with_cap.max_pixels, EffectiveMaxPixels::Known(Some(156800)));

        let other = json!({"model_type": "qwen2_vl"});
        assert!(
            MiniMaxM3VisionConfig::from_configs(Some(&other), Some(&official_preproc), None)
                .is_none()
        );
    }

    #[test]
    fn coerces_pydantic_integer_forms_for_max_long_side_pixel() {
        let cfg = MiniMaxM3VisionConfig {
            patch_size: 14,
            merge_size: 2,
            max_pixels: EffectiveMaxPixels::Known(None),
        };
        let size = Some(ImageSize {
            width: 2240,
            height: 1120,
        });
        for raw in [
            json!(560),
            json!(560.0),
            json!("560"),
            json!(" 560 "),
            json!("560.00"),
            json!("5_60"),
        ] {
            let mut opts = Map::new();
            opts.insert("max_long_side_pixel".into(), raw);
            assert_eq!(
                compute(size, Some(&opts), &cfg),
                TokenComputation::Exact(202)
            );
        }
        for invalid in [
            json!(560.5),
            json!("560.5"),
            json!("5.6e2"),
            json!("abc"),
            json!(true),
        ] {
            let mut opts = Map::new();
            opts.insert("max_long_side_pixel".into(), invalid);
            assert!(matches!(
                compute(size, Some(&opts), &cfg),
                TokenComputation::Heuristic {
                    reason: FallbackReason::UnknownPreprocessingRules,
                    ..
                }
            ));
        }
    }

    #[test]
    fn server_max_pixels_normalizes_exact_floats_and_degrades_invalid_values() {
        let size = Some(ImageSize {
            width: 2240,
            height: 1120,
        });
        for raw in [json!(156800), json!(156800.0)] {
            let mm_cfg = json!({"image": {"max_pixels": raw}});
            let cfg = MiniMaxM3VisionConfig {
                patch_size: 14,
                merge_size: 2,
                max_pixels: parse_effective_max_pixels(Some(&mm_cfg)),
            };
            assert_eq!(compute(size, None, &cfg), TokenComputation::Exact(202));
        }
        for invalid in [
            json!("156800"),
            json!(156800.5),
            json!("bad"),
            json!(0),
            json!(-1),
        ] {
            let mm_cfg = json!({"image": {"max_pixels": invalid}});
            let cfg = MiniMaxM3VisionConfig {
                patch_size: 14,
                merge_size: 2,
                max_pixels: parse_effective_max_pixels(Some(&mm_cfg)),
            };
            assert!(matches!(
                compute(size, None, &cfg),
                TokenComputation::Heuristic {
                    reason: FallbackReason::MissingProcessorConfig,
                    ..
                }
            ));
        }
    }
}
