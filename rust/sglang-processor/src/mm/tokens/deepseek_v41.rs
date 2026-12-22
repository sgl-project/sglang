// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Exact visual-token computation for DeepSeek-V4.1 Flash.
//!
//! Mirrors `python/sglang/srt/multimodal/deepseek_v41_image_processing.py`
//! (`plan_image_grid`, `safe_resize`, `solve_resize_ratio`, `llm_grid`,
//! `num_image_tokens`) and `python/sglang/srt/configs/deepseek_v41.py`.
//!
//! DeepSeek-V4.1 replaces each single `image_token_id` placeholder with
//! `n_llm_h * (n_llm_w + 1) + 2` copies of `image_token_id`
//! (`[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]`).

use serde_json::{Map, Value};

use super::{FallbackReason, ImageSize, TokenComputation, generic};

const DEFAULT_VISION_PATCH_SIZE: u64 = 14;
const DEFAULT_VISION_DOWNSAMPLE_RATIO: u64 = 3;
const DEFAULT_VISION_MAX_N_TOKEN: u64 = 1024;
const DEFAULT_VISION_MIN_PIXELS: u64 = 295_936;

/// Resolved DeepSeek-V4.1 vision configuration from checkpoint `config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeepSeekV41VisionConfig {
    pub patch_size: u64,
    pub downsample_ratio: u64,
    pub max_n_token: u64,
    pub min_pixels: u64,
    pub max_wh_ratio: Option<u64>,
}

impl DeepSeekV41VisionConfig {
    /// Resolve DeepSeek-V4.1 vision config from checkpoint `config.json`.
    ///
    /// Supports both flat `vision_*` fields and nested `vision_config.*` fields
    /// per `normalize_deepseek_v41_config`.
    pub fn from_configs(model_config: Option<&Value>) -> Option<Self> {
        let model_cfg = model_config?;
        if !is_deepseek_v41_vision_model(model_cfg) {
            return None;
        }
        let vision_cfg = model_cfg.get("vision_config");

        let patch_size = read_positive_u64(Some(model_cfg), "vision_patch_size")
            .or_else(|| read_positive_u64(vision_cfg, "patch_size"))
            .unwrap_or(DEFAULT_VISION_PATCH_SIZE);
        let downsample_ratio = read_positive_u64(Some(model_cfg), "vision_downsample_ratio")
            .or_else(|| read_positive_u64(vision_cfg, "downsample_ratio"))
            .unwrap_or(DEFAULT_VISION_DOWNSAMPLE_RATIO);
        let max_n_token = read_positive_u64(Some(model_cfg), "vision_max_n_token")
            .or_else(|| read_positive_u64(vision_cfg, "max_image_tokens"))
            .unwrap_or(DEFAULT_VISION_MAX_N_TOKEN);
        let min_pixels = read_u64(Some(model_cfg), "vision_min_pixels")
            .or_else(|| read_u64(vision_cfg, "min_pixels"))
            .unwrap_or(DEFAULT_VISION_MIN_PIXELS);
        let max_wh_ratio = read_positive_u64(Some(model_cfg), "vision_max_wh_ratio")
            .or_else(|| read_positive_u64(vision_cfg, "max_wh_ratio"));

        if max_n_token < 4 {
            return None;
        }

        Some(Self {
            patch_size,
            downsample_ratio,
            max_n_token,
            min_pixels,
            max_wh_ratio,
        })
    }
}

/// Compute exact visual tokens for a single DeepSeek-V4.1 image.
pub fn compute(
    size: Option<ImageSize>,
    _options: Option<&Map<String, Value>>,
    config: &DeepSeekV41VisionConfig,
) -> TokenComputation {
    let Some(size) = size.filter(|s| s.width > 0 && s.height > 0) else {
        return generic::compute(None, FallbackReason::MissingImageDimensions);
    };
    if config.patch_size == 0 || config.downsample_ratio == 0 || config.max_n_token < 4 {
        return generic::compute(Some(size), FallbackReason::UnknownPreprocessingRules);
    }

    let (n_llm_h, n_llm_w) = plan_llm_grid(size.width as u64, size.height as u64, config);
    TokenComputation::Exact(num_image_tokens(n_llm_h, n_llm_w) as usize)
}

/// Exact replica of `deepseek_v41_image_processing.num_image_tokens`.
pub const fn num_image_tokens(n_llm_h: u64, n_llm_w: u64) -> u64 {
    n_llm_h * (n_llm_w + 1) + 2
}

/// Exact replica of `deepseek_v41_image_processing.llm_grid`.
pub const fn llm_grid(
    best_height: u64,
    best_width: u64,
    patch_size: u64,
    downsample_ratio: u64,
) -> (u64, u64) {
    (
        (best_height / patch_size).div_ceil(downsample_ratio),
        (best_width / patch_size).div_ceil(downsample_ratio),
    )
}

/// Exact replica of `deepseek_v41_image_processing.solve_resize_ratio`.
fn solve_resize_ratio(
    height: u64,
    width: u64,
    patch_size: u64,
    downsample_ratio: u64,
    max_n_token: u64,
) -> (u64, u64) {
    let r = (height as f64) / (width as f64);
    let max_w_float = (((max_n_token - 2) as f64) / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let cell = patch_size * downsample_ratio;
    if max_w_float < 1.0 {
        return (((max_n_token - 2) / 2) * cell, cell);
    }
    if max_h_float < 1.0 {
        return (cell, (max_n_token - 3) * cell);
    }
    let beta = (max_w_float.floor() * (cell as f64) / (width as f64))
        .min(max_h_float.floor() * (cell as f64) / (height as f64));
    let best_h = (((height as f64) * beta / (patch_size as f64)).floor() as u64) * patch_size;
    let best_w = (((width as f64) * beta / (patch_size as f64)).floor() as u64) * patch_size;
    (best_h, best_w)
}

/// Exact replica of `deepseek_v41_image_processing.plan_image_grid` returning `(n_llm_h, n_llm_w)`.
pub fn plan_llm_grid(
    mut width: u64,
    mut height: u64,
    config: &DeepSeekV41VisionConfig,
) -> (u64, u64) {
    let p = config.patch_size;
    if let Some(max_ratio) = config.max_wh_ratio
        && width > height.saturating_mul(max_ratio)
    {
        width = height.saturating_mul(max_ratio);
    }
    let area = u128::from(width) * u128::from(height);
    if area > 0 && area < u128::from(config.min_pixels) {
        let ratio = ((config.min_pixels as f64) / (area as f64)).sqrt();
        width = ((width as f64) * ratio) as u64;
        height = ((height as f64) * ratio) as u64;
    }
    let mut best_width = width.div_ceil(p) * p;
    let mut best_height = height.div_ceil(p) * p;
    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_height, best_width, p, config.downsample_ratio);
    if num_image_tokens(n_llm_h, n_llm_w) > config.max_n_token {
        (best_height, best_width) = solve_resize_ratio(
            height,
            width,
            p,
            config.downsample_ratio,
            config.max_n_token,
        );
        (n_llm_h, n_llm_w) = llm_grid(best_height, best_width, p, config.downsample_ratio);
    }
    (n_llm_h, n_llm_w)
}

fn is_deepseek_v41_vision_model(model_cfg: &Value) -> bool {
    let is_v41 = model_cfg
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|mt| {
            let lower = mt.to_ascii_lowercase();
            lower == "deepseek_v41" || lower == "deepseek_v41_text"
        })
        || model_cfg
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|archs| {
                archs.iter().any(|a| {
                    a.as_str()
                        .is_some_and(|s| s.eq_ignore_ascii_case("DeepseekV41ForCausalLM"))
                })
            });
    if !is_v41 {
        return false;
    }
    let has_vision_config = model_cfg
        .get("vision_config")
        .is_some_and(|v| v.is_object());
    let has_vision_layers = model_cfg
        .get("vision_n_layers")
        .and_then(Value::as_u64)
        .is_some_and(|n| n > 0);
    let has_vision_fields = [
        "vision_patch_size",
        "vision_downsample_ratio",
        "vision_max_n_token",
        "vision_min_pixels",
    ]
    .iter()
    .any(|k| model_cfg.get(k).is_some_and(|v| !v.is_null()));

    has_vision_config || has_vision_layers || has_vision_fields
}

fn read_u64(config: Option<&Value>, key: &str) -> Option<u64> {
    config.and_then(|c| c.get(key)).and_then(Value::as_u64)
}

fn read_positive_u64(config: Option<&Value>, key: &str) -> Option<u64> {
    read_u64(config, key).filter(|&v| v > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn resolves_nested_and_flat_deepseek_v41_configs() {
        let nested = json!({
            "model_type": "deepseek_v41",
            "vision_config": {
                "patch_size": 14,
                "downsample_ratio": 3,
                "max_image_tokens": 1024,
                "min_pixels": 295936,
                "max_wh_ratio": 12
            }
        });
        let cfg = DeepSeekV41VisionConfig::from_configs(Some(&nested))
            .expect("nested vision_config should resolve");
        assert_eq!(cfg.patch_size, 14);
        assert_eq!(cfg.downsample_ratio, 3);
        assert_eq!(cfg.max_n_token, 1024);
        assert_eq!(cfg.min_pixels, 295_936);
        assert_eq!(cfg.max_wh_ratio, Some(12));

        let flat = json!({
            "model_type": "deepseek_v41",
            "vision_n_layers": 24,
            "vision_patch_size": 14,
            "vision_downsample_ratio": 3,
            "vision_max_n_token": 512,
            "vision_min_pixels": 295936
        });
        let flat_cfg =
            DeepSeekV41VisionConfig::from_configs(Some(&flat)).expect("flat config should resolve");
        assert_eq!(flat_cfg.max_n_token, 512);

        // Text-only deepseek_v41 without vision config should not match.
        let text_only = json!({"model_type": "deepseek_v41", "vision_n_layers": 0});
        assert!(DeepSeekV41VisionConfig::from_configs(Some(&text_only)).is_none());
    }

    #[test]
    fn computes_exact_tokens_including_tall_wide_and_budget_clamping() {
        let cfg = DeepSeekV41VisionConfig {
            patch_size: 14,
            downsample_ratio: 3,
            max_n_token: 1024,
            min_pixels: 295_936,
            max_wh_ratio: None,
        };
        // Golden values verified against python/sglang/srt/multimodal/deepseek_v41_image_processing.py
        let cases: &[(u32, u32, usize)] = &[
            (16, 16, 184),
            (28, 28, 184),
            (100, 100, 184),
            (224, 224, 184),
            (280, 560, 211),
            (560, 280, 202),
            (544, 544, 184),
            (640, 480, 206),
            (1024, 768, 496),
            (1280, 720, 578),
            (1920, 1080, 968),
            (2240, 1120, 992),
            (3840, 1080, 930),
            (4096, 4096, 994),
            (8000, 200, 962),
            (200, 8000, 802),
            (113, 122, 198),
            (189, 125, 189),
            (333, 777, 202),
            (1500, 3000, 1014),
            (20000, 100, 804),
            (100, 20000, 402),
        ];
        for &(width, height, expected) in cases {
            assert_eq!(
                compute(Some(ImageSize { width, height }), None, &cfg),
                TokenComputation::Exact(expected),
                "dsv41 mismatch for {width}x{height}"
            );
        }

        let cfg_wh = DeepSeekV41VisionConfig {
            max_wh_ratio: Some(12),
            ..cfg
        };
        for &(width, height, expected) in &[
            (8000, 200, 297),
            (20000, 100, 186),
            (1920, 1080, 968),
            (100, 20000, 402),
        ] {
            assert_eq!(
                compute(Some(ImageSize { width, height }), None, &cfg_wh),
                TokenComputation::Exact(expected),
                "dsv41 max_wh_ratio=12 mismatch for {width}x{height}"
            );
        }
    }
}
