// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Exact visual-token computation for the Qwen-VL family:
//! Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5-VL, Qwen3-Omni, and Qwen4 / Qwen4-Exp.
//!
//! Mirrors `python/sglang/srt/multimodal/qwen_vl_media_processing.py::smart_resize`.
//! Qwen-VL chat templates already emit `<|vision_start|>` and `<|vision_end|>`
//! around `<|image_pad|>`, so each placeholder expands to
//! `(h_bar / patch_size) * (w_bar / patch_size) / (merge_size * merge_size)`.

use serde_json::{Map, Value};

use super::{FallbackReason, ImageSize, TokenComputation, generic};

const DEFAULT_QWEN2_PATCH_SIZE: usize = 14;
const DEFAULT_QWEN3_PATCH_SIZE: usize = 16;
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_MIN_PIXELS: u64 = 4 * 28 * 28;
const DEFAULT_MAX_PIXELS: u64 = 16_384 * 28 * 28;

/// Resolved Qwen-VL / Qwen4 vision configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QwenVLVisionConfig {
    pub patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: u64,
    pub max_pixels: u64,
    pub exact_enabled: bool,
}

impl QwenVLVisionConfig {
    /// Resolve Qwen-VL / Qwen4 vision config from checkpoint `config.json`,
    /// `preprocessor_config.json`, and optional runtime `mm_process_config`.
    pub fn from_configs(
        model_config: Option<&Value>,
        preprocessor_config: Option<&Value>,
        mm_process_config: Option<&Value>,
    ) -> Option<Self> {
        if !is_qwen_vl_model(model_config, preprocessor_config) {
            return None;
        }
        let vision_cfg = model_config.and_then(|c| c.get("vision_config"));
        let default_patch = if is_qwen3_or_4_model(model_config) {
            DEFAULT_QWEN3_PATCH_SIZE
        } else {
            DEFAULT_QWEN2_PATCH_SIZE
        };

        let patch_size = read_positive_usize(preprocessor_config, "patch_size")
            .or_else(|| read_positive_usize(vision_cfg, "patch_size"))
            .unwrap_or(default_patch);
        let merge_size = read_positive_usize(preprocessor_config, "merge_size")
            .or_else(|| read_positive_usize(preprocessor_config, "spatial_merge_size"))
            .or_else(|| read_positive_usize(vision_cfg, "spatial_merge_size"))
            .unwrap_or(DEFAULT_MERGE_SIZE);

        let size = preprocessor_config.and_then(|c| c.get("size"));
        let min_pixels = read_positive_u64(preprocessor_config, "min_pixels")
            .or_else(|| read_positive_u64(size, "shortest_edge"))
            .unwrap_or(DEFAULT_MIN_PIXELS);
        let max_pixels = read_positive_u64(preprocessor_config, "max_pixels")
            .or_else(|| read_positive_u64(size, "longest_edge"))
            .unwrap_or(DEFAULT_MAX_PIXELS);

        let do_resize = preprocessor_config
            .and_then(|c| c.get("do_resize"))
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let base = Self {
            patch_size,
            merge_size,
            min_pixels,
            max_pixels,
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
        if let Some(raw) = image_cfg.get("min_pixels") {
            match parse_positive_u64(raw) {
                Some(v) => updated.min_pixels = v,
                None => updated.exact_enabled = false,
            }
        }
        if let Some(raw) = image_cfg.get("max_pixels") {
            match parse_positive_u64(raw) {
                Some(v) => updated.max_pixels = v,
                None => updated.exact_enabled = false,
            }
        }
        if let Some(size) = image_cfg.get("size") {
            if let Some(size_obj) = size.as_object() {
                if let Some(raw) = size_obj.get("shortest_edge") {
                    match parse_positive_u64(raw) {
                        Some(v) => updated.min_pixels = v,
                        None => updated.exact_enabled = false,
                    }
                }
                if let Some(raw) = size_obj.get("longest_edge") {
                    match parse_positive_u64(raw) {
                        Some(v) => updated.max_pixels = v,
                        None => updated.exact_enabled = false,
                    }
                }
            } else if !size.is_null() {
                updated.exact_enabled = false;
            }
        }
        updated
    }
}

/// Compute exact visual tokens for a single Qwen-VL / Qwen4 image.
pub fn compute(
    size: Option<ImageSize>,
    options: Option<&Map<String, Value>>,
    config: &QwenVLVisionConfig,
) -> TokenComputation {
    let Some(size) = size.filter(|s| s.width > 0 && s.height > 0) else {
        return generic::compute(None, FallbackReason::MissingImageDimensions);
    };
    if !config.exact_enabled || config.patch_size == 0 || config.merge_size == 0 {
        return generic::compute(Some(size), FallbackReason::UnknownPreprocessingRules);
    }

    // Per-image overrides on `image_url` (if supplied by caller).
    let mut min_pixels = config.min_pixels;
    let mut max_pixels = config.max_pixels;
    if let Some(opts) = options {
        if opts.contains_key("resized_height") || opts.contains_key("resized_width") {
            return generic::compute(Some(size), FallbackReason::UnknownPreprocessingRules);
        }
        if let Some(raw) = opts.get("min_pixels") {
            match parse_positive_u64(raw) {
                Some(v) => min_pixels = v,
                None => {
                    return generic::compute(Some(size), FallbackReason::UnknownPreprocessingRules);
                }
            }
        }
        if let Some(raw) = opts.get("max_pixels") {
            match parse_positive_u64(raw) {
                Some(v) => max_pixels = v,
                None => {
                    return generic::compute(Some(size), FallbackReason::UnknownPreprocessingRules);
                }
            }
        }
    }

    let factor = (config.patch_size * config.merge_size) as u64;
    let Some((h_bar, w_bar)) = qwen_smart_resize(
        size.height as u64,
        size.width as u64,
        factor,
        min_pixels,
        max_pixels,
    ) else {
        return generic::compute(Some(size), FallbackReason::UnknownPreprocessingRules);
    };

    let grid_h = (h_bar as usize) / config.patch_size;
    let grid_w = (w_bar as usize) / config.patch_size;
    let merge_area = config.merge_size * config.merge_size;
    TokenComputation::Exact(((grid_h * grid_w) / merge_area).max(1))
}

/// Exact replica of `qwen_vl_media_processing.smart_resize`.
pub fn qwen_smart_resize(
    height: u64,
    width: u64,
    factor: u64,
    min_pixels: u64,
    max_pixels: u64,
) -> Option<(u64, u64)> {
    if height == 0 || width == 0 || factor == 0 || max_pixels == 0 || min_pixels > max_pixels {
        return None;
    }
    let max_dim = height.max(width) as f64;
    let min_dim = height.min(width) as f64;
    if max_dim / min_dim > 200.0 {
        return None;
    }
    let mut h_bar =
        factor.max((((height as f64) / (factor as f64)).round_ties_even() as u64) * factor);
    let mut w_bar =
        factor.max((((width as f64) / (factor as f64)).round_ties_even() as u64) * factor);
    let area = u128::from(h_bar) * u128::from(w_bar);
    if area > u128::from(max_pixels) {
        let beta = (((height as f64) * (width as f64)) / (max_pixels as f64)).sqrt();
        h_bar = factor.max((((height as f64) / beta / (factor as f64)).floor() as u64) * factor);
        w_bar = factor.max((((width as f64) / beta / (factor as f64)).floor() as u64) * factor);
    } else if area < u128::from(min_pixels) {
        let beta = ((min_pixels as f64) / ((height as f64) * (width as f64))).sqrt();
        h_bar = (((height as f64) * beta / (factor as f64)).ceil() as u64) * factor;
        w_bar = (((width as f64) * beta / (factor as f64)).ceil() as u64) * factor;
    }
    Some((h_bar, w_bar))
}

fn is_qwen3_or_4_model(model_config: Option<&Value>) -> bool {
    model_config
        .and_then(|c| c.get("model_type"))
        .and_then(Value::as_str)
        .is_some_and(|mt| {
            let lower = mt.to_ascii_lowercase();
            lower.starts_with("qwen3") || lower.starts_with("qwen4")
        })
}

fn is_qwen_vl_model(model_config: Option<&Value>, preprocessor_config: Option<&Value>) -> bool {
    if let Some(cfg) = model_config {
        if let Some(mt) = cfg.get("model_type").and_then(Value::as_str) {
            let lower = mt.to_ascii_lowercase();
            let has_vision = cfg.get("vision_config").is_some_and(Value::is_object);
            if matches!(
                lower.as_str(),
                "qwen2_vl" | "qwen2_5_vl" | "qwen3_vl" | "qwen3_vl_moe" | "qwen3_omni_moe"
            ) {
                return true;
            }
            if has_vision
                && matches!(
                    lower.as_str(),
                    "qwen3_5" | "qwen3_5_moe" | "qwen4" | "qwen4_moe" | "qwen4_exp"
                )
            {
                return true;
            }
        }
        if cfg
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|archs| {
                archs.iter().any(|a| {
                    a.as_str().is_some_and(|s| {
                        matches!(
                            s,
                            "Qwen2VLForConditionalGeneration"
                                | "Qwen2_5_VLForConditionalGeneration"
                                | "Qwen3VLForConditionalGeneration"
                                | "Qwen3VLMoeForConditionalGeneration"
                                | "Qwen3_5ForConditionalGeneration"
                                | "Qwen3_5MoeForConditionalGeneration"
                                | "Qwen3OmniMoeForConditionalGeneration"
                                | "Qwen4ExpForConditionalGeneration"
                                | "Qwen4ForConditionalGeneration"
                                | "Qwen4MoeForConditionalGeneration"
                        )
                    })
                })
            })
        {
            return true;
        }
    }
    preprocessor_config
        .and_then(|c| c.get("image_processor_type"))
        .and_then(Value::as_str)
        .is_some_and(|t| {
            let lower = t.to_ascii_lowercase();
            lower.starts_with("qwen2vl")
                || lower.starts_with("qwen3vl")
                || lower.starts_with("qwen4vl")
        })
}

fn parse_positive_u64(value: &Value) -> Option<u64> {
    value.as_u64().filter(|&v| v > 0)
}

fn read_positive_usize(config: Option<&Value>, key: &str) -> Option<usize> {
    config
        .and_then(|c| c.get(key))
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
}

fn read_positive_u64(config: Option<&Value>, key: &str) -> Option<u64> {
    config.and_then(|c| c.get(key)).and_then(parse_positive_u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn resolves_qwen2_qwen3_and_qwen4_configs() {
        let qwen4 = json!({
            "model_type": "qwen4_moe",
            "vision_config": {"patch_size": 16, "spatial_merge_size": 2}
        });
        let preproc = json!({
            "patch_size": 16,
            "merge_size": 2,
            "size": {"shortest_edge": 4096, "longest_edge": 16777216}
        });
        let cfg = QwenVLVisionConfig::from_configs(Some(&qwen4), Some(&preproc), None)
            .expect("should resolve qwen4_moe with vision_config");
        assert_eq!(cfg.patch_size, 16);
        assert_eq!(cfg.merge_size, 2);
        assert_eq!(cfg.min_pixels, 4096);
        assert_eq!(cfg.max_pixels, 16_777_216);

        // Text-only qwen4 without vision_config should not match.
        let text_only = json!({"model_type": "qwen4"});
        assert!(QwenVLVisionConfig::from_configs(Some(&text_only), None, None).is_none());

        // Golden values verified against qwen_vl_media_processing.smart_resize (Qwen3/Qwen4 factor=32).
        let qwen34_cases: &[(u32, u32, usize)] = &[
            (16, 16, 4),
            (28, 28, 4),
            (100, 100, 9),
            (224, 224, 49),
            (280, 560, 162),
            (560, 280, 162),
            (544, 544, 289),
            (640, 480, 300),
            (1024, 768, 768),
            (1280, 720, 880),
            (1920, 1080, 2040),
            (2240, 1120, 2450),
            (3840, 1080, 4080),
            (4096, 4096, 16384),
            (8000, 200, 1500),
            (200, 8000, 1500),
            (113, 122, 16),
            (189, 125, 24),
            (333, 777, 240),
            (1500, 3000, 4418),
            (20000, 100, 1875),
            (100, 20000, 1875),
        ];
        for &(width, height, expected) in qwen34_cases {
            assert_eq!(
                compute(Some(ImageSize { width, height }), None, &cfg),
                TokenComputation::Exact(expected),
                "qwen3/4 mismatch for {width}x{height}"
            );
        }

        // Golden values for Qwen2-VL / Qwen2.5-VL (factor=28).
        let qwen2_cfg = QwenVLVisionConfig::from_configs(
            Some(&json!({"model_type": "qwen2_5_vl"})),
            None,
            None,
        )
        .expect("qwen2_5_vl should resolve");
        let qwen2_cases: &[(u32, u32, usize)] = &[
            (16, 16, 4),
            (28, 28, 4),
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
            (4096, 4096, 16384),
            (8000, 200, 2002),
            (200, 8000, 2002),
            (113, 122, 16),
            (189, 125, 28),
            (333, 777, 336),
            (1500, 3000, 5778),
            (20000, 100, 2856),
            (100, 20000, 2856),
        ];
        for &(width, height, expected) in qwen2_cases {
            assert_eq!(
                compute(Some(ImageSize { width, height }), None, &qwen2_cfg),
                TokenComputation::Exact(expected),
                "qwen2 mismatch for {width}x{height}"
            );
        }
    }
}
