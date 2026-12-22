// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Exact visual-token computation for Hunyuan-V4-VL (`hy_v4_vl`) and
//! Hunyuan-V4-Flash (`hy_v4_flash`).
//!
//! Mirrors `python/sglang/srt/configs/hy_v4_vl_processing.py`
//! (`smart_resize`, `vision_token_grid`, `vision_token_count`) and
//! `python/sglang/srt/configs/hy_v4.py::HYV4VLVisionConfig`.

use serde_json::{Map, Value};

use super::{FallbackReason, ImageSize, TokenComputation, generic};

const DEFAULT_PATCH_SIZE: usize = 16;
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_MIN_PIXELS: u64 = 512 * 512;
const DEFAULT_MAX_PIXELS: u64 = 2048 * 2048;

/// Resolved HY4VL / HY4Flash vision configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HYV4VLVisionConfig {
    pub patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: u64,
    pub max_pixels: u64,
    pub use_image_newline_token: bool,
    pub cat_extra_token: bool,
    pub exact_enabled: bool,
}

impl HYV4VLVisionConfig {
    /// Resolve HY4VL / HY4Flash vision config from checkpoint `config.json`,
    /// `preprocessor_config.json`, and optional runtime `mm_process_config`.
    pub fn from_configs(
        model_config: Option<&Value>,
        preprocessor_config: Option<&Value>,
        mm_process_config: Option<&Value>,
    ) -> Option<Self> {
        if !is_hy_v4_vl_model(model_config, preprocessor_config) {
            return None;
        }
        let vision_cfg = model_config.and_then(|c| c.get("vision_config"));

        let patch_size = read_positive_usize(preprocessor_config, "patch_size")
            .or_else(|| read_positive_usize(vision_cfg, "patch_size"))
            .unwrap_or(DEFAULT_PATCH_SIZE);
        let merge_size = read_positive_usize(preprocessor_config, "merge_size")
            .or_else(|| read_positive_usize(vision_cfg, "spatial_merge_size"))
            .unwrap_or(DEFAULT_MERGE_SIZE);

        let size = preprocessor_config.and_then(|c| c.get("size"));
        let min_pixels = read_positive_u64(preprocessor_config, "min_pixels")
            .or_else(|| read_positive_u64(size, "shortest_edge"))
            .unwrap_or(DEFAULT_MIN_PIXELS);
        let max_pixels = read_positive_u64(preprocessor_config, "max_pixels")
            .or_else(|| read_positive_u64(size, "longest_edge"))
            .unwrap_or(DEFAULT_MAX_PIXELS);

        let use_image_newline_token = vision_cfg
            .and_then(|c| c.get("use_image_newline_token"))
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let cat_extra_token = vision_cfg
            .and_then(|c| c.get("cat_extra_token"))
            .map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0))
            .unwrap_or(false);

        let do_resize = preprocessor_config
            .and_then(|c| c.get("do_resize"))
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let base = Self {
            patch_size,
            merge_size,
            min_pixels,
            max_pixels,
            use_image_newline_token,
            cat_extra_token,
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

/// Compute exact visual tokens for a single HY4VL / HY4Flash image.
pub fn compute(
    size: Option<ImageSize>,
    _options: Option<&Map<String, Value>>,
    config: &HYV4VLVisionConfig,
) -> TokenComputation {
    let Some(size) = size.filter(|s| s.width > 0 && s.height > 0) else {
        return generic::compute(None, FallbackReason::MissingImageDimensions);
    };
    if !config.exact_enabled || config.patch_size == 0 || config.merge_size == 0 {
        return generic::compute(Some(size), FallbackReason::UnknownPreprocessingRules);
    }

    let factor = (config.patch_size * config.merge_size) as u64;
    let Some((h, w)) = hy_v4_smart_resize(
        size.height as u64,
        size.width as u64,
        factor,
        config.min_pixels,
        config.max_pixels,
    ) else {
        return generic::compute(Some(size), FallbackReason::UnknownPreprocessingRules);
    };

    let grid_h = (h as usize) / config.patch_size;
    let grid_w = (w as usize) / config.patch_size;
    let rows = grid_h / config.merge_size;
    let cols = grid_w / config.merge_size + usize::from(config.use_image_newline_token);
    let extra = if config.cat_extra_token { 2 } else { 0 };
    TokenComputation::Exact((rows * cols + extra).max(1))
}

/// Exact replica of `hy_v4_vl_processing.smart_resize`.
pub fn hy_v4_smart_resize(
    height: u64,
    width: u64,
    factor: u64,
    min_pixels: u64,
    max_pixels: u64,
) -> Option<(u64, u64)> {
    if height == 0 || width == 0 || factor == 0 || min_pixels == 0 || max_pixels < min_pixels {
        return None;
    }
    let max_dim = height.max(width) as f64;
    let min_dim = height.min(width) as f64;
    if max_dim / min_dim > 200.0 {
        return None;
    }
    let mut h = (((height as f64) / (factor as f64)).round_ties_even() as u64) * factor;
    let mut w = (((width as f64) / (factor as f64)).round_ties_even() as u64) * factor;
    let area = u128::from(h) * u128::from(w);
    if area > u128::from(max_pixels) {
        let scale = (((height as f64) * (width as f64)) / (max_pixels as f64)).sqrt();
        h = factor.max((((height as f64) / scale / (factor as f64)).floor() as u64) * factor);
        w = factor.max((((width as f64) / scale / (factor as f64)).floor() as u64) * factor);
    } else if area < u128::from(min_pixels) {
        let scale = ((min_pixels as f64) / ((height as f64) * (width as f64))).sqrt();
        h = (((height as f64) * scale / (factor as f64)).ceil() as u64) * factor;
        w = (((width as f64) * scale / (factor as f64)).ceil() as u64) * factor;
    }
    h = h.max(factor);
    w = w.max(factor);
    if u128::from(h) * u128::from(w) > u128::from(max_pixels) {
        return None;
    }
    Some((h, w))
}

fn is_hy_v4_vl_model(model_config: Option<&Value>, preprocessor_config: Option<&Value>) -> bool {
    if let Some(cfg) = model_config {
        if let Some(mt) = cfg.get("model_type").and_then(Value::as_str)
            && matches!(mt.to_ascii_lowercase().as_str(), "hy_v4_vl" | "hy_v4_flash")
        {
            return true;
        }
        if cfg
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|archs| {
                archs.iter().any(|a| {
                    a.as_str().is_some_and(|s| {
                        matches!(
                            s,
                            "HYV4VLForConditionalGeneration" | "HYV4FlashForConditionalGeneration"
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
        .is_some_and(|t| t.to_ascii_lowercase().starts_with("hyv4vl"))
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
    fn resolves_hy_v4_vl_and_flash_configs() {
        let model_cfg = json!({
            "model_type": "hy_v4_vl",
            "vision_config": {
                "patch_size": 16,
                "spatial_merge_size": 2,
                "use_image_newline_token": true,
                "cat_extra_token": 0
            }
        });
        let cfg = HYV4VLVisionConfig::from_configs(Some(&model_cfg), None, None)
            .expect("hy_v4_vl should resolve");
        assert_eq!(cfg.patch_size, 16);
        assert_eq!(cfg.merge_size, 2);
        assert!(cfg.use_image_newline_token);
        assert!(!cfg.cat_extra_token);

        // Golden values verified against hy_v4_vl_processing.smart_resize + vision_token_count.
        let cases: &[(u32, u32, usize)] = &[
            (16, 16, 272),
            (28, 28, 272),
            (100, 100, 272),
            (224, 224, 272),
            (280, 560, 299),
            (560, 280, 288),
            (544, 544, 306),
            (640, 480, 315),
            (1024, 768, 792),
            (1280, 720, 902),
            (1920, 1080, 2074),
            (2240, 1120, 2485),
            (3840, 1080, 4114),
            (4096, 4096, 4160),
            (8000, 200, 1506),
            (200, 8000, 1750),
            (113, 122, 289),
            (189, 125, 294),
            (333, 777, 300),
            (1500, 3000, 4140),
            (20000, 100, 1878),
            (100, 20000, 2500),
        ];
        for &(width, height, expected) in cases {
            assert_eq!(
                compute(Some(ImageSize { width, height }), None, &cfg),
                TokenComputation::Exact(expected),
                "hy_v4_vl mismatch for {width}x{height}"
            );
        }
    }
}
