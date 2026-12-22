// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Exact visual-token computation for GLM-5.3 / GLM-5-Next and GLM-4V / GLM-4.6V.
//!
//! Mirrors:
//! - `transformers.models.glm5_next.image_processing_glm5_next.smart_resize`
//!   (token-budget align-ceil + binary search, used by GLM-5.3-Flash / Glm5Next)
//! - `transformers.models.glm4v.image_processing_glm4v.smart_resize` /
//!   `glm46v` (pixel-budget round-ties-even resize, used by GLM-4V / GLM-4.6V / GLM-OCR)
//!
//! Unlike MiniMax-M3, GLM chat templates already emit `<|begin_of_image|>` and
//! `<|end_of_image|>` around the `<|image|>` placeholder, so the visual token
//! count replacing each `<|image|>` placeholder is purely
//! `(grid_h * grid_w) / (merge_size * merge_size)`.

use serde_json::{Map, Value};

use super::{FallbackReason, ImageSize, TokenComputation, generic};

const DEFAULT_PATCH_SIZE: usize = 14;
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;
const DEFAULT_PATCH_EXPAND_FACTOR: usize = 1;
const DEFAULT_GLM5_NEXT_MIN_IMAGE_TOKENS: usize = 16;
const DEFAULT_GLM5_NEXT_MAX_IMAGE_TOKENS: usize = 8000;
const DEFAULT_GLM4V_MIN_PIXELS: u64 = 112 * 112;
const DEFAULT_GLM4V_MAX_PIXELS: u64 = 14 * 14 * 2 * 2 * 2 * 6144;

/// Resize mode for GLM vision models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlmResizeMode {
    /// GLM-5.3 / GLM-5-Next token-budget align-ceil + binary search.
    TokenBudget {
        patch_expand_factor: usize,
        min_image_tokens: usize,
        max_image_tokens: usize,
    },
    /// GLM-4V / GLM-4.6V / GLM-OCR pixel-budget smart_resize.
    PixelBudget { min_pixels: u64, max_pixels: u64 },
}

/// Resolved GLM vision configuration used for exact visual-token computation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlmVisionConfig {
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    pub mode: GlmResizeMode,
    /// Set to `false` when `do_resize: false` or an unrecognised runtime
    /// override is configured; computation then degrades to heuristic.
    pub exact_enabled: bool,
}

impl GlmVisionConfig {
    /// Resolve GLM vision config from checkpoint `config.json`,
    /// `preprocessor_config.json`, and optional runtime `mm_process_config`.
    pub fn from_configs(
        model_config: Option<&Value>,
        preprocessor_config: Option<&Value>,
        mm_process_config: Option<&Value>,
    ) -> Option<Self> {
        let is_glm5_next = is_glm5_next_model(model_config, preprocessor_config);
        let is_glm4v = !is_glm5_next && is_glm4v_model(model_config, preprocessor_config);
        if !is_glm5_next && !is_glm4v {
            return None;
        }

        let vision_cfg = model_config.and_then(|c| c.get("vision_config"));

        let patch_size = read_positive_usize(preprocessor_config, "patch_size")
            .or_else(|| read_positive_usize(vision_cfg, "patch_size"))
            .unwrap_or(DEFAULT_PATCH_SIZE);
        let merge_size = read_positive_usize(preprocessor_config, "merge_size")
            .or_else(|| read_positive_usize(preprocessor_config, "spatial_merge_size"))
            .or_else(|| read_positive_usize(vision_cfg, "spatial_merge_size"))
            .unwrap_or(DEFAULT_MERGE_SIZE);
        let temporal_patch_size = read_positive_usize(preprocessor_config, "temporal_patch_size")
            .or_else(|| read_positive_usize(vision_cfg, "temporal_patch_size"))
            .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE);

        let do_resize = preprocessor_config
            .and_then(|c| c.get("do_resize"))
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let has_max_image_tokens = preprocessor_config
            .and_then(|c| c.get("max_image_tokens"))
            .is_some_and(|v| !v.is_null());

        let mode = if is_glm5_next || has_max_image_tokens {
            let patch_expand_factor =
                read_positive_usize(preprocessor_config, "patch_expand_factor")
                    .unwrap_or(DEFAULT_PATCH_EXPAND_FACTOR);
            let min_image_tokens = read_usize(preprocessor_config, "min_image_tokens")
                .unwrap_or(DEFAULT_GLM5_NEXT_MIN_IMAGE_TOKENS);
            let max_image_tokens = read_positive_usize(preprocessor_config, "max_image_tokens")
                .unwrap_or(DEFAULT_GLM5_NEXT_MAX_IMAGE_TOKENS);
            GlmResizeMode::TokenBudget {
                patch_expand_factor,
                min_image_tokens,
                max_image_tokens,
            }
        } else {
            let size = preprocessor_config.and_then(|c| c.get("size"));
            let min_pixels = read_positive_u64(size, "shortest_edge")
                .or_else(|| read_positive_u64(preprocessor_config, "min_pixels"))
                .unwrap_or(DEFAULT_GLM4V_MIN_PIXELS);
            let max_pixels = read_positive_u64(size, "longest_edge")
                .or_else(|| read_positive_u64(preprocessor_config, "max_pixels"))
                .unwrap_or(DEFAULT_GLM4V_MAX_PIXELS);
            GlmResizeMode::PixelBudget {
                min_pixels,
                max_pixels,
            }
        };

        let base = Self {
            patch_size,
            merge_size,
            temporal_patch_size,
            mode,
            exact_enabled: do_resize,
        };
        Some(base.with_mm_process_config(mm_process_config))
    }

    /// Apply effective runtime `mm_process_config` overrides from `/server_info`.
    pub fn with_mm_process_config(&self, mm_process_config: Option<&Value>) -> Self {
        let mut updated = self.clone();
        let Some(image_cfg) = mm_process_config
            .and_then(|c| c.get("image"))
            .and_then(Value::as_object)
        else {
            return updated;
        };

        if let Some(do_resize) = image_cfg.get("do_resize") {
            match do_resize.as_bool() {
                Some(b) => updated.exact_enabled = updated.exact_enabled && b,
                None => updated.exact_enabled = false,
            }
        }

        match &mut updated.mode {
            GlmResizeMode::TokenBudget {
                min_image_tokens,
                max_image_tokens,
                ..
            } => {
                if let Some(raw) = image_cfg.get("max_image_tokens") {
                    match parse_positive_usize(raw) {
                        Some(v) => *max_image_tokens = v,
                        None => updated.exact_enabled = false,
                    }
                }
                if let Some(raw) = image_cfg.get("min_image_tokens") {
                    match parse_usize(raw) {
                        Some(v) => *min_image_tokens = v,
                        None => updated.exact_enabled = false,
                    }
                }
            }
            GlmResizeMode::PixelBudget {
                min_pixels,
                max_pixels,
            } => {
                if let Some(size) = image_cfg.get("size") {
                    if let Some(size_obj) = size.as_object() {
                        if let Some(raw) = size_obj.get("shortest_edge") {
                            match parse_positive_u64(raw) {
                                Some(v) => *min_pixels = v,
                                None => updated.exact_enabled = false,
                            }
                        }
                        if let Some(raw) = size_obj.get("longest_edge") {
                            match parse_positive_u64(raw) {
                                Some(v) => *max_pixels = v,
                                None => updated.exact_enabled = false,
                            }
                        }
                    } else if !size.is_null() {
                        updated.exact_enabled = false;
                    }
                }
            }
        }

        updated
    }
}

/// Compute exact visual tokens for a single GLM image, degrading to heuristic
/// when dimensions are missing or preprocessing rules are unsupported.
pub fn compute(
    size: Option<ImageSize>,
    _options: Option<&Map<String, Value>>,
    config: &GlmVisionConfig,
) -> TokenComputation {
    let Some(size) = size.filter(|s| s.width > 0 && s.height > 0) else {
        return generic::compute(None, FallbackReason::MissingImageDimensions);
    };
    if !config.exact_enabled
        || config.patch_size == 0
        || config.merge_size == 0
        || config.temporal_patch_size == 0
    {
        return generic::compute(Some(size), FallbackReason::UnknownPreprocessingRules);
    }

    let resized = match config.mode {
        GlmResizeMode::TokenBudget {
            patch_expand_factor,
            min_image_tokens,
            max_image_tokens,
        } => {
            let factor = config
                .patch_size
                .saturating_mul(config.merge_size)
                .saturating_mul(patch_expand_factor);
            glm5_next_smart_resize(
                config.temporal_patch_size as u64,
                size.height as u64,
                size.width as u64,
                config.temporal_patch_size as u64,
                factor as u64,
                min_image_tokens as u64,
                max_image_tokens as u64,
            )
        }
        GlmResizeMode::PixelBudget {
            min_pixels,
            max_pixels,
        } => {
            let factor = config.patch_size.saturating_mul(config.merge_size);
            glm4v_smart_resize(
                config.temporal_patch_size as u64,
                size.height as u64,
                size.width as u64,
                config.temporal_patch_size as u64,
                factor as u64,
                min_pixels,
                max_pixels,
            )
        }
    };

    let Some((resized_h, resized_w)) = resized else {
        return generic::compute(Some(size), FallbackReason::UnknownPreprocessingRules);
    };

    let grid_h = (resized_h as usize) / config.patch_size;
    let grid_w = (resized_w as usize) / config.patch_size;
    let merge_area = config.merge_size * config.merge_size;
    let tokens = (grid_h * grid_w) / merge_area;
    TokenComputation::Exact(tokens.max(1))
}

/// Exact replica of `transformers.models.glm5_next.image_processing_glm5_next.smart_resize`.
pub fn glm5_next_smart_resize(
    num_frames: u64,
    height: u64,
    width: u64,
    temporal_factor: u64,
    factor: u64,
    min_tokens: u64,
    max_tokens: u64,
) -> Option<(u64, u64)> {
    if num_frames == 0 || height == 0 || width == 0 || temporal_factor == 0 || factor == 0 {
        return None;
    }

    let pixels_per_token = u128::from(temporal_factor) * u128::from(factor) * u128::from(factor);
    let min_pixels = u128::from(min_tokens).checked_mul(pixels_per_token)?;
    let max_pixels = u128::from(max_tokens).checked_mul(pixels_per_token)?;

    let align = |value: u64| -> u64 { value.div_ceil(factor).saturating_mul(factor) };

    let aligned_frames = {
        let rounded = ((num_frames as f64) / (temporal_factor as f64)).round_ties_even() as u64;
        temporal_factor.max(rounded.saturating_mul(temporal_factor))
    };

    let fit_within_budget = |aligned_frames: u64| -> Option<(u64, u64)> {
        let minimum_pixels = u128::from(aligned_frames) * u128::from(factor) * u128::from(factor);
        if max_pixels < minimum_pixels {
            return None;
        }
        let (mut low, mut high) = (1u64, height);
        let (mut best_h, mut best_w) = (factor, factor);
        while low <= high {
            let content_h = (low + high) / 2;
            let content_w =
                (((width as f64) * (content_h as f64) / (height as f64)).floor() as u64).max(1);
            let cand_h = align(content_h);
            let cand_w = align(content_w);
            let budget = u128::from(aligned_frames) * u128::from(cand_h) * u128::from(cand_w);
            if budget <= max_pixels {
                best_h = cand_h;
                best_w = cand_w;
                low = content_h + 1;
            } else {
                if content_h == 0 {
                    break;
                }
                high = content_h - 1;
            }
        }
        Some((best_h, best_w))
    };

    let mut aligned_h = align(height);
    let mut aligned_w = align(width);
    let mut aligned_budget =
        u128::from(aligned_frames) * u128::from(aligned_h) * u128::from(aligned_w);

    if aligned_budget < min_pixels {
        let denom = (num_frames as f64) * (height as f64) * (width as f64);
        let scale = ((min_pixels as f64) / denom).sqrt();
        aligned_h = align(((height as f64) * scale).ceil().max(1.0) as u64);
        aligned_w = align(((width as f64) * scale).ceil().max(1.0) as u64);
        aligned_budget = u128::from(aligned_frames) * u128::from(aligned_h) * u128::from(aligned_w);
    }

    if aligned_budget > max_pixels {
        (aligned_h, aligned_w) = fit_within_budget(aligned_frames)?;
    }

    Some((aligned_h, aligned_w))
}

/// Exact replica of `transformers.models.glm4v.image_processing_glm4v.smart_resize`
/// (identical to `glm46v`).
pub fn glm4v_smart_resize(
    num_frames: u64,
    mut height: u64,
    mut width: u64,
    temporal_factor: u64,
    factor: u64,
    min_pixels: u64,
    max_pixels: u64,
) -> Option<(u64, u64)> {
    if num_frames < temporal_factor
        || height == 0
        || width == 0
        || temporal_factor == 0
        || factor == 0
        || max_pixels == 0
    {
        return None;
    }

    if height < factor || width < factor {
        let scale = ((factor as f64) / (height as f64)).max((factor as f64) / (width as f64));
        height = ((height as f64) * scale) as u64;
        width = ((width as f64) * scale) as u64;
    }

    let max_dim = height.max(width) as f64;
    let min_dim = height.min(width) as f64;
    if min_dim == 0.0 || max_dim / min_dim > 200.0 {
        return None;
    }

    let mut h_bar = (((height as f64) / (factor as f64)).round_ties_even() as u64) * factor;
    let mut w_bar = (((width as f64) / (factor as f64)).round_ties_even() as u64) * factor;
    let t_bar = (((num_frames as f64) / (temporal_factor as f64)).round_ties_even() as u64)
        * temporal_factor;

    let current = u128::from(t_bar) * u128::from(h_bar) * u128::from(w_bar);
    if current > u128::from(max_pixels) {
        let beta =
            (((num_frames as f64) * (height as f64) * (width as f64)) / (max_pixels as f64)).sqrt();
        h_bar = factor.max((((height as f64) / beta / (factor as f64)).floor() as u64) * factor);
        w_bar = factor.max((((width as f64) / beta / (factor as f64)).floor() as u64) * factor);
    } else if current < u128::from(min_pixels) {
        let beta =
            ((min_pixels as f64) / ((num_frames as f64) * (height as f64) * (width as f64))).sqrt();
        h_bar = (((height as f64) * beta / (factor as f64)).ceil() as u64) * factor;
        w_bar = (((width as f64) * beta / (factor as f64)).ceil() as u64) * factor;
    }

    Some((h_bar, w_bar))
}

fn is_glm5_next_model(model_config: Option<&Value>, preprocessor_config: Option<&Value>) -> bool {
    if let Some(mt) = model_config
        .and_then(|c| c.get("model_type"))
        .and_then(Value::as_str)
        && mt.eq_ignore_ascii_case("glm5_next")
    {
        return true;
    }
    if model_config
        .and_then(|c| c.get("architectures"))
        .and_then(Value::as_array)
        .is_some_and(|archs| {
            archs.iter().any(|a| {
                a.as_str()
                    .is_some_and(|s| s.eq_ignore_ascii_case("Glm5NextForConditionalGeneration"))
            })
        })
    {
        return true;
    }
    preprocessor_config
        .and_then(|c| c.get("image_processor_type"))
        .and_then(Value::as_str)
        .is_some_and(|t| t.to_ascii_lowercase().starts_with("glm5next"))
}

fn is_glm4v_model(model_config: Option<&Value>, preprocessor_config: Option<&Value>) -> bool {
    if let Some(mt) = model_config
        .and_then(|c| c.get("model_type"))
        .and_then(Value::as_str)
        && matches!(
            mt.to_ascii_lowercase().as_str(),
            "glm4v" | "glm4v_moe" | "glm46v" | "glm_ocr"
        )
    {
        return true;
    }
    if model_config
        .and_then(|c| c.get("architectures"))
        .and_then(Value::as_array)
        .is_some_and(|archs| {
            archs.iter().any(|a| {
                a.as_str().is_some_and(|s| {
                    matches!(
                        s,
                        "Glm4vForConditionalGeneration"
                            | "Glm4vMoeForConditionalGeneration"
                            | "GlmOcrForConditionalGeneration"
                    )
                })
            })
        })
    {
        return true;
    }
    preprocessor_config
        .and_then(|c| c.get("image_processor_type"))
        .and_then(Value::as_str)
        .is_some_and(|t| {
            let lower = t.to_ascii_lowercase();
            lower.starts_with("glm4v") || lower.starts_with("glm46v")
        })
}

fn parse_usize(value: &Value) -> Option<usize> {
    value.as_u64().and_then(|v| usize::try_from(v).ok())
}

fn parse_positive_usize(value: &Value) -> Option<usize> {
    parse_usize(value).filter(|&v| v > 0)
}

fn parse_positive_u64(value: &Value) -> Option<u64> {
    value.as_u64().filter(|&v| v > 0)
}

fn read_usize(config: Option<&Value>, key: &str) -> Option<usize> {
    config.and_then(|c| c.get(key)).and_then(parse_usize)
}

fn read_positive_usize(config: Option<&Value>, key: &str) -> Option<usize> {
    config
        .and_then(|c| c.get(key))
        .and_then(parse_positive_usize)
}

fn read_positive_u64(config: Option<&Value>, key: &str) -> Option<u64> {
    config.and_then(|c| c.get(key)).and_then(parse_positive_u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn glm5_next_exact_token_counts_match_transformers() {
        let model_cfg = json!({
            "model_type": "glm5_next",
            "architectures": ["Glm5NextForConditionalGeneration"],
        });
        let preproc_cfg = json!({
            "image_processor_type": "Glm5NextImageProcessor",
            "patch_size": 14,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "patch_expand_factor": 1,
            "min_image_tokens": 16,
            "max_image_tokens": 8000,
        });
        let cfg = GlmVisionConfig::from_configs(Some(&model_cfg), Some(&preproc_cfg), None)
            .expect("should resolve Glm5Next");

        // Golden values verified against transformers.models.glm5_next.image_processing_glm5_next.smart_resize
        let cases: &[(u32, u32, usize)] = &[
            (16, 16, 16),
            (28, 28, 16),
            (100, 100, 16),
            (224, 224, 64),
            (280, 560, 200),
            (560, 280, 200),
            (544, 544, 400),
            (640, 480, 414),
            (1024, 768, 1036),
            (1280, 720, 1196),
            (1920, 1080, 2691),
            (2240, 1120, 3200),
            (3840, 1080, 5382),
            (4096, 4096, 7921),
            (8000, 200, 2288),
            (200, 8000, 2288),
            (113, 122, 25),
            (189, 125, 35),
            (333, 777, 336),
            (1500, 3000, 5832),
            (20000, 100, 2860),
            (100, 20000, 2860),
        ];
        for &(width, height, expected) in cases {
            assert_eq!(
                compute(Some(ImageSize { width, height }), None, &cfg),
                TokenComputation::Exact(expected),
                "glm5_next mismatch for {width}x{height}"
            );
        }
    }

    #[test]
    fn glm4v_exact_token_counts_and_do_resize_false_fallback() {
        let model_cfg = json!({"model_type": "glm4v"});
        let preproc_cfg = json!({
            "image_processor_type": "Glm4vImageProcessor",
            "patch_size": 14,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "size": {
                "shortest_edge": 12544,
                "longest_edge": 9633792
            }
        });
        let cfg = GlmVisionConfig::from_configs(Some(&model_cfg), Some(&preproc_cfg), None)
            .expect("should resolve Glm4v");
        // Golden values verified against transformers.models.glm4v.image_processing_glm4v.smart_resize
        let cases: &[(u32, u32, usize)] = &[
            (16, 16, 9),
            (28, 28, 9),
            (100, 100, 16),
            (224, 224, 64),
            (280, 560, 200),
            (560, 280, 200),
            (544, 544, 361),
            (640, 480, 391),
            (1024, 768, 999),
            (1280, 720, 1196),
            (1920, 1080, 2691),
            (2240, 1120, 3200),
            (3840, 1080, 5343),
            (4096, 4096, 6084),
            (8000, 200, 2002),
            (200, 8000, 2002),
            (113, 122, 16),
            (189, 125, 28),
            (333, 777, 336),
            (1500, 3000, 5778),
            (20000, 100, 2856),
            (100, 20000, 2856),
        ];
        for &(width, height, expected) in cases {
            assert_eq!(
                compute(Some(ImageSize { width, height }), None, &cfg),
                TokenComputation::Exact(expected),
                "glm4v mismatch for {width}x{height}"
            );
        }

        // Runtime do_resize=false degrades cleanly to heuristic.
        let disabled = cfg.with_mm_process_config(Some(&json!({"image": {"do_resize": false}})));
        assert_eq!(
            compute(
                Some(ImageSize {
                    width: 560,
                    height: 280,
                }),
                None,
                &disabled,
            )
            .fallback_reason(),
            Some(FallbackReason::UnknownPreprocessingRules)
        );
    }
}
