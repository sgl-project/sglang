// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Exact visual-token computation for Inkling2.
//!
//! Mirrors `python/sglang/srt/multimodal/inkling2/image_processing.py::Inkling2ImageProcessor.count_tokens_for_image`:
//! `ceil(width / patch_size) * ceil(height / patch_size)` (default `patch_size = 40`).

use serde_json::{Map, Value};

use super::{FallbackReason, ImageSize, TokenComputation, generic};

const DEFAULT_PATCH_SIZE: u64 = 40;

/// Resolved Inkling2 vision configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inkling2VisionConfig {
    pub patch_size: u64,
}

impl Inkling2VisionConfig {
    /// Resolve Inkling2 vision config from checkpoint `config.json` and
    /// optional `preprocessor_config.json`.
    pub fn from_configs(
        model_config: Option<&Value>,
        preprocessor_config: Option<&Value>,
    ) -> Option<Self> {
        let model_cfg = model_config?;
        if !is_inkling2_vision_model(model_cfg) {
            return None;
        }
        let vision_cfg = model_cfg.get("vision_config");
        let patch_size = preprocessor_config
            .and_then(|c| c.get("patch_size"))
            .and_then(Value::as_u64)
            .filter(|&v| v > 0)
            .or_else(|| {
                vision_cfg
                    .and_then(|c| c.get("patch_size"))
                    .and_then(Value::as_u64)
                    .filter(|&v| v > 0)
            })
            .unwrap_or(DEFAULT_PATCH_SIZE);
        Some(Self { patch_size })
    }
}

/// Compute exact visual tokens for a single Inkling2 image.
pub fn compute(
    size: Option<ImageSize>,
    _options: Option<&Map<String, Value>>,
    config: &Inkling2VisionConfig,
) -> TokenComputation {
    let Some(size) = size.filter(|s| s.width > 0 && s.height > 0) else {
        return generic::compute(None, FallbackReason::MissingImageDimensions);
    };
    if config.patch_size == 0 {
        return generic::compute(Some(size), FallbackReason::UnknownPreprocessingRules);
    }
    let rows = (size.height as u64).div_ceil(config.patch_size);
    let cols = (size.width as u64).div_ceil(config.patch_size);
    TokenComputation::Exact((rows.saturating_mul(cols)) as usize)
}

fn is_inkling2_vision_model(model_cfg: &Value) -> bool {
    let is_inkling2 = model_cfg
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|mt| {
            matches!(
                mt.to_ascii_lowercase().as_str(),
                "inkling2" | "inkling2_loop" | "inkling2_model"
            )
        })
        || model_cfg
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|archs| {
                archs.iter().any(|a| {
                    a.as_str().is_some_and(|s| {
                        matches!(
                            s,
                            "Inkling2ForConditionalGeneration"
                                | "Inkling2LoopForConditionalGeneration"
                        )
                    })
                })
            });
    is_inkling2 && model_cfg.get("vision_config").is_some_and(Value::is_object)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn inkling2_counts_match_image_processor() {
        let model_cfg = json!({
            "model_type": "inkling2",
            "vision_config": {"patch_size": 40}
        });
        let cfg = Inkling2VisionConfig::from_configs(Some(&model_cfg), None)
            .expect("inkling2 with vision_config should resolve");
        assert_eq!(
            compute(
                Some(ImageSize {
                    width: 168,
                    height: 84,
                }),
                None,
                &cfg,
            ),
            TokenComputation::Exact(15)
        );
        assert_eq!(
            compute(
                Some(ImageSize {
                    width: 40,
                    height: 40,
                }),
                None,
                &cfg,
            ),
            TokenComputation::Exact(1)
        );
        assert_eq!(
            compute(
                Some(ImageSize {
                    width: 41,
                    height: 80,
                }),
                None,
                &cfg,
            ),
            TokenComputation::Exact(4)
        );

        let text_only = json!({"model_type": "inkling2"});
        assert!(Inkling2VisionConfig::from_configs(Some(&text_only), None).is_none());

        for &(width, height, expected) in &[
            (16, 16, 1),
            (28, 28, 1),
            (100, 100, 9),
            (224, 224, 36),
            (280, 560, 98),
            (560, 280, 98),
            (544, 544, 196),
            (640, 480, 192),
            (1024, 768, 520),
            (1280, 720, 576),
        ] {
            assert_eq!(
                compute(Some(ImageSize { width, height }), None, &cfg),
                TokenComputation::Exact(expected),
                "inkling2 mismatch for {width}x{height}"
            );
        }
    }
}
