// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Exact-first multimodal token computation from image metadata and model
//! configs, with heuristic estimation only as an explicit last resort.
//!
//! Computes visual token counts without decoding pixels or depending on
//! `dynamo-multimodal`.

pub mod deepseek_v41;
pub mod generic;
pub mod glm_v;
pub mod hy_v4_vl;
pub mod inkling2;
pub mod minimax_m3;
pub mod qwen_vl;

pub use deepseek_v41::DeepSeekV41VisionConfig;
pub use generic::UNKNOWN_IMAGE_TOKENS;
pub use glm_v::{GlmResizeMode, GlmVisionConfig};
pub use hy_v4_vl::HYV4VLVisionConfig;
pub use inkling2::Inkling2VisionConfig;
pub use minimax_m3::{EffectiveMaxPixels, MiniMaxM3VisionConfig};
pub use qwen_vl::QwenVLVisionConfig;

use serde_json::{Map, Value};

/// Post-EXIF image dimensions passed to [`VisionProfile::compute_image_tokens`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSize {
    pub width: u32,
    pub height: u32,
}

/// Why visual-token computation fell back from exact calculation to a heuristic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    UnsupportedModel,
    MissingImageDimensions,
    MissingProcessorConfig,
    UnknownPreprocessingRules,
}

/// Visual-token computation result for a single media item.
///
/// Priority order:
/// 1. [`Self::Exact`] when model rules, image dimensions, and effective config are known.
/// 2. [`Self::Heuristic`] as a last resort with an explicit [`FallbackReason`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenComputation {
    Exact(usize),
    Heuristic {
        estimated: usize,
        reason: FallbackReason,
    },
}

impl TokenComputation {
    pub const fn estimated(self) -> usize {
        match self {
            Self::Exact(n) | Self::Heuristic { estimated: n, .. } => n,
        }
    }

    pub const fn is_exact(self) -> bool {
        matches!(self, Self::Exact(_))
    }

    pub const fn fallback_reason(self) -> Option<FallbackReason> {
        match self {
            Self::Heuristic { reason, .. } => Some(reason),
            Self::Exact(_) => None,
        }
    }
}

/// Model vision token computation profile owned by `sglang-processor`.
///
/// Resolved once at model load time via [`Self::from_configs`] so `sgl-router`
/// never inspects model types or model-specific image options.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum VisionProfile {
    MiniMaxM3(MiniMaxM3VisionConfig),
    GlmV(GlmVisionConfig),
    DeepSeekV41(DeepSeekV41VisionConfig),
    QwenVL(QwenVLVisionConfig),
    Inkling2(Inkling2VisionConfig),
    HYV4VL(HYV4VLVisionConfig),
    #[default]
    Generic,
}

impl VisionProfile {
    /// Resolve the best available vision profile from checkpoint `config.json`,
    /// `preprocessor_config.json`, and optional effective runtime
    /// `mm_process_config`.
    pub fn from_configs(
        model_config: Option<&Value>,
        preprocessor_config: Option<&Value>,
        mm_process_config: Option<&Value>,
    ) -> Self {
        if let Some(m3) = MiniMaxM3VisionConfig::from_configs(
            model_config,
            preprocessor_config,
            mm_process_config,
        ) {
            return Self::MiniMaxM3(m3);
        }
        if let Some(glm) =
            GlmVisionConfig::from_configs(model_config, preprocessor_config, mm_process_config)
        {
            return Self::GlmV(glm);
        }
        if let Some(dsv41) = DeepSeekV41VisionConfig::from_configs(model_config) {
            return Self::DeepSeekV41(dsv41);
        }
        if let Some(qwen) =
            QwenVLVisionConfig::from_configs(model_config, preprocessor_config, mm_process_config)
        {
            return Self::QwenVL(qwen);
        }
        if let Some(ink) = Inkling2VisionConfig::from_configs(model_config, preprocessor_config) {
            return Self::Inkling2(ink);
        }
        if let Some(hy) =
            HYV4VLVisionConfig::from_configs(model_config, preprocessor_config, mm_process_config)
        {
            return Self::HYV4VL(hy);
        }
        Self::Generic
    }

    /// Whether this profile implements exact model-specific visual token
    /// computation (used by callers to decide whether to parse inline image
    /// metadata even when text tokenization is disabled).
    pub const fn supports_exact_computation(&self) -> bool {
        matches!(
            self,
            Self::MiniMaxM3(_)
                | Self::GlmV(_)
                | Self::DeepSeekV41(_)
                | Self::QwenVL(_)
                | Self::Inkling2(_)
                | Self::HYV4VL(_)
        )
    }

    /// Apply effective runtime `mm_process_config` introspected from the
    /// Engine's `/server_info`.
    pub fn with_mm_process_config(&self, mm_process_config: Option<&Value>) -> Self {
        match self {
            Self::MiniMaxM3(config) => {
                Self::MiniMaxM3(config.with_mm_process_config(mm_process_config))
            }
            Self::GlmV(config) => Self::GlmV(config.with_mm_process_config(mm_process_config)),
            Self::DeepSeekV41(config) => Self::DeepSeekV41(config.clone()),
            Self::QwenVL(config) => Self::QwenVL(config.with_mm_process_config(mm_process_config)),
            Self::Inkling2(config) => Self::Inkling2(config.clone()),
            Self::HYV4VL(config) => Self::HYV4VL(config.with_mm_process_config(mm_process_config)),
            Self::Generic => Self::Generic,
        }
    }

    /// Compute visual tokens for a single image from its post-EXIF
    /// [`ImageSize`] and per-image request `options` (extra fields on the
    /// `image_url` JSON object).
    pub fn compute_image_tokens(
        &self,
        size: Option<ImageSize>,
        options: Option<&Map<String, Value>>,
    ) -> TokenComputation {
        match self {
            Self::MiniMaxM3(config) => minimax_m3::compute(size, options, config),
            Self::GlmV(config) => glm_v::compute(size, options, config),
            Self::DeepSeekV41(config) => deepseek_v41::compute(size, options, config),
            Self::QwenVL(config) => qwen_vl::compute(size, options, config),
            Self::Inkling2(config) => inkling2::compute(size, options, config),
            Self::HYV4VL(config) => hy_v4_vl::compute(size, options, config),
            Self::Generic => generic::compute(size, FallbackReason::UnsupportedModel),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn generic_profile_reports_unsupported_or_missing_dimensions() {
        let profile = VisionProfile::Generic;
        assert_eq!(
            profile.compute_image_tokens(
                Some(ImageSize {
                    width: 560,
                    height: 280,
                }),
                None,
            ),
            TokenComputation::Heuristic {
                estimated: 200,
                reason: FallbackReason::UnsupportedModel,
            }
        );
        assert_eq!(
            profile.compute_image_tokens(None, None),
            TokenComputation::Heuristic {
                estimated: UNKNOWN_IMAGE_TOKENS,
                reason: FallbackReason::MissingImageDimensions,
            }
        );
    }

    #[test]
    fn from_configs_selects_minimax_m3_exact_path() {
        let model_cfg = json!({"model_type": "minimax_m3_vl"});
        let official_preproc = json!({
            "patch_size": 14,
            "img_token_compression_config": {
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            }
        });
        let profile = VisionProfile::from_configs(
            Some(&model_cfg),
            Some(&official_preproc),
            Some(&json!({})),
        );
        assert!(profile.supports_exact_computation());
        assert!(matches!(profile, VisionProfile::MiniMaxM3(_)));
        assert_eq!(
            profile.compute_image_tokens(
                Some(ImageSize {
                    width: 3840,
                    height: 1080,
                }),
                None,
            ),
            TokenComputation::Exact(1442)
        );
    }
}
