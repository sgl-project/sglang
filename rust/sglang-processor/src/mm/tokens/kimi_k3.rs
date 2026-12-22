// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Exact visual-token computation for Kimi K3 / Kimi K3.1 VLMs.
//!
//! Mirrors the official Hugging Face processor (`moonshotai/Kimi-K3.1-Pro`):
//! - `media_utils.py::navit_resize_image`
//! - `kimi_k3_vision_processing.py::KimiK3VisionProcessor::make_image_prompt`
//! - `tokenization_kimi.py::TikTokenTokenizer` (`\p{N}{1,3}` digit chunking)

use serde_json::{Map, Value};

use super::{FallbackReason, ImageSize, TokenComputation, generic};

/// Validated Kimi K3 / K3.1 vision preprocessing configuration, parsed from
/// `preprocessor_config.json` (`media_proc_cfg`) and `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KimiK3VisionConfig {
    pub patch_size: u32,
    pub merge_kernel_size: u32,
    pub in_patch_limit: u64,
    pub patch_limit_on_one_side: u32,
    pub fixed_output_tokens: Option<usize>,
}

impl KimiK3VisionConfig {
    /// Resolve from checkpoint `config.json` and `preprocessor_config.json`.
    ///
    /// Returns `None` when the checkpoint is not a Kimi K3 / K3.1 model or when
    /// `preprocessor_config.json` does not supply the required NaViT parameters.
    pub fn from_configs(
        model_config: Option<&Value>,
        preprocessor_config: Option<&Value>,
    ) -> Option<Self> {
        if !is_kimi_k3_model_config(model_config?) {
            return None;
        }
        let preproc = preprocessor_config?;
        let media_cfg = preproc.get("media_proc_cfg").unwrap_or(preproc);
        let vision_cfg = model_config.and_then(|c| c.get("vision_config"));

        let patch_size = parse_positive_u32(
            media_cfg
                .get("patch_size")
                .or_else(|| vision_cfg.and_then(|v| v.get("patch_size")))?,
        )?;
        let merge_kernel_size = parse_merge_kernel_size(
            media_cfg
                .get("merge_kernel_size")
                .or_else(|| vision_cfg.and_then(|v| v.get("merge_kernel_size")))?,
        )?;
        let in_patch_limit = media_cfg
            .get("in_patch_limit")
            .and_then(Value::as_u64)
            .filter(|&v| v > 0)?;
        let patch_limit_on_one_side =
            parse_positive_u32(media_cfg.get("patch_limit_on_one_side")?)?;
        let fixed_output_tokens = match media_cfg.get("fixed_output_tokens") {
            None | Some(Value::Null) => None,
            Some(v) => Some(usize::try_from(v.as_u64()?).ok()?),
        };

        Some(Self {
            patch_size,
            merge_kernel_size,
            in_patch_limit,
            patch_limit_on_one_side,
            fixed_output_tokens,
        })
    }
}

fn is_kimi_k3_model_config(model_config: &Value) -> bool {
    if model_config
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case("kimi_k3") || t.eq_ignore_ascii_case("kimi_k31"))
    {
        return true;
    }
    model_config
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|archs| {
            archs.iter().filter_map(Value::as_str).any(|a| {
                matches!(
                    a,
                    "KimiK3ForConditionalGeneration" | "KimiK31ForConditionalGeneration"
                )
            })
        })
}

fn parse_positive_u32(value: &Value) -> Option<u32> {
    value
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n > 0)
}

fn parse_merge_kernel_size(value: &Value) -> Option<u32> {
    if let Some(n) = parse_positive_u32(value) {
        return Some(n);
    }
    let arr = value.as_array()?;
    if arr.len() == 2 {
        let a = parse_positive_u32(&arr[0])?;
        let b = parse_positive_u32(&arr[1])?;
        if a == b {
            return Some(a);
        }
    }
    None
}

/// Exact NaViT `<|media_pad|>` visual token count (without surrounding framing
/// tokens), matching HF `media_utils.py::navit_resize_image`.
pub fn navit_visual_tokens(width: u32, height: u32, config: &KimiK3VisionConfig) -> Option<usize> {
    if width == 0
        || height == 0
        || config.patch_size == 0
        || config.merge_kernel_size == 0
        || config.in_patch_limit == 0
        || config.patch_limit_on_one_side == 0
    {
        return None;
    }
    let patch_size = config.patch_size;
    let merge_kernel_size = config.merge_kernel_size;
    let side_limit_px = config.patch_limit_on_one_side.checked_mul(patch_size)?;

    let w_patches = (width / patch_size).max(1) as f64;
    let h_patches = (height / patch_size).max(1) as f64;
    let s1 = (config.in_patch_limit as f64 / (w_patches * h_patches)).sqrt();
    let s2 = (side_limit_px as f64) / (width as f64);
    let s3 = (side_limit_px as f64) / (height as f64);
    let scale = 1.0_f64.min(s1).min(s2).min(s3);

    let new_w = ((width as f64 * scale) as u32).max(1).min(side_limit_px);
    let new_h = ((height as f64 * scale) as u32).max(1).min(side_limit_px);

    let factor = merge_kernel_size.checked_mul(patch_size)?;
    let pad_height = (factor - (new_h % factor)) % factor;
    let pad_width = (factor - (new_w % factor)) % factor;

    if let Some(fixed) = config.fixed_output_tokens {
        return Some(fixed);
    }
    let token_height = new_h.checked_add(pad_height)? / factor;
    let token_width = new_w.checked_add(pad_width)? / factor;
    if token_height.checked_mul(merge_kernel_size)? > config.patch_limit_on_one_side
        || token_width.checked_mul(merge_kernel_size)? > config.patch_limit_on_one_side
    {
        return None;
    }
    (token_height as usize).checked_mul(token_width as usize)
}

/// Exact number of non-`<|media_pad|>` framing tokens emitted when expanding
/// one `<|media_pad|>` placeholder into:
/// `<|media_begin|>image {width}x{height}<|media_content|><|media_pad|>*N<|media_end|>`.
///
/// In Kimi K3 / K3.1's `TikTokenTokenizer`:
/// - 3 special tokens: `<|media_begin|>`, `<|media_content|>`, `<|media_end|>`
/// - 3 text tokens: `"image"`, `" "`, `"x"`
/// - Decimal width and height chunked by `\p{N}{1,3}` (every 1–3 digit string
///   is a single token in `tiktoken.model`), yielding `ceil(digits / 3)` each.
pub const fn image_framing_tokens(width: u32, height: u32) -> usize {
    6 + decimal_digit_tokens(width) + decimal_digit_tokens(height)
}

const fn decimal_digit_tokens(mut n: u32) -> usize {
    let mut digits = 1usize;
    while n >= 10 {
        n /= 10;
        digits += 1;
    }
    digits.div_ceil(3)
}

/// Exact Kimi K3 / K3.1 expanded image token count (`navit_visual_tokens` +
/// `image_framing_tokens`), or explicit [`TokenComputation::Heuristic`]
/// fallback when dimensions or valid config are missing.
pub fn compute(
    size: Option<ImageSize>,
    _options: Option<&Map<String, Value>>,
    config: &KimiK3VisionConfig,
) -> TokenComputation {
    let Some(ImageSize { width, height }) = size.filter(|s| s.width > 0 && s.height > 0) else {
        return generic::compute(None, FallbackReason::MissingImageDimensions);
    };
    let Some(visual_tokens) = navit_visual_tokens(width, height, config) else {
        return generic::compute(size, FallbackReason::MissingProcessorConfig);
    };
    TokenComputation::Exact(visual_tokens.saturating_add(image_framing_tokens(width, height)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn official_k31_configs() -> (Value, Value) {
        let model_cfg = json!({
            "architectures": ["KimiK31ForConditionalGeneration"],
            "model_type": "kimi_k31",
            "vision_config": {
                "patch_size": 14,
                "merge_kernel_size": [2, 2]
            }
        });
        let preproc_cfg = json!({
            "media_proc_cfg": {
                "in_patch_limit": 65536,
                "patch_size": 14,
                "merge_kernel_size": 2,
                "fixed_output_tokens": null,
                "patch_limit_on_one_side": 512
            }
        });
        (model_cfg, preproc_cfg)
    }

    #[test]
    fn parses_official_kimi_k31_configs() {
        let (model_cfg, preproc_cfg) = official_k31_configs();
        let cfg = KimiK3VisionConfig::from_configs(Some(&model_cfg), Some(&preproc_cfg))
            .expect("official Kimi-K3.1-Pro configs must parse");
        assert_eq!(cfg.patch_size, 14);
        assert_eq!(cfg.merge_kernel_size, 2);
        assert_eq!(cfg.in_patch_limit, 65536);
        assert_eq!(cfg.patch_limit_on_one_side, 512);
        assert_eq!(cfg.fixed_output_tokens, None);
    }

    #[test]
    fn navit_visual_tokens_matches_hf_media_utils() {
        let (model_cfg, preproc_cfg) = official_k31_configs();
        let cfg = KimiK3VisionConfig::from_configs(Some(&model_cfg), Some(&preproc_cfg)).unwrap();

        // Standard sizes without downscaling (well below 65536 patches & 7168px/side)
        assert_eq!(navit_visual_tokens(560, 280, &cfg), Some(200));
        assert_eq!(navit_visual_tokens(1920, 1080, &cfg), Some(69 * 39));
        assert_eq!(navit_visual_tokens(1, 1, &cfg), Some(1));
        assert_eq!(navit_visual_tokens(28, 28, &cfg), Some(1));
        assert_eq!(navit_visual_tokens(29, 28, &cfg), Some(2));

        // Exceeds one-side limit (512 * 14 = 7168 px): 10000x500 -> scale = 7168/10000 = 0.7168
        // new_w = 7168 (256 tokens), new_h = int(500 * 0.7168) = 358 -> ceil(358/28) = 13 tokens
        assert_eq!(navit_visual_tokens(10000, 500, &cfg), Some(256 * 13));

        // Exceeds in_patch_limit (65536 patches = 16384 merged tokens): 5000x5000
        // w_patches = 357, h_patches = 357, s1 = sqrt(65536 / (357*357)) = 256/357
        // new_w = new_h = int(5000 * 256 / 357) = 3585 -> ceil(3585/28) = 129 -> 129*129 = 16641
        assert_eq!(navit_visual_tokens(5000, 5000, &cfg), Some(129 * 129));
    }

    #[test]
    fn compute_includes_exact_framing_tokens() {
        let (model_cfg, preproc_cfg) = official_k31_configs();
        let cfg = KimiK3VisionConfig::from_configs(Some(&model_cfg), Some(&preproc_cfg)).unwrap();

        // 560x280 -> 200 visual + (6 + 1 + 1) framing = 208
        assert_eq!(
            compute(
                Some(ImageSize {
                    width: 560,
                    height: 280,
                }),
                None,
                &cfg,
            ),
            TokenComputation::Exact(208)
        );

        // 1920x1080 -> 2691 visual + (6 + 2 + 2) framing = 2701
        assert_eq!(
            compute(
                Some(ImageSize {
                    width: 1920,
                    height: 1080,
                }),
                None,
                &cfg,
            ),
            TokenComputation::Exact(2701)
        );

        assert_eq!(
            compute(None, None, &cfg),
            TokenComputation::Heuristic {
                estimated: super::super::UNKNOWN_IMAGE_TOKENS,
                reason: FallbackReason::MissingImageDimensions,
            }
        );
    }

    #[test]
    fn fixed_output_tokens_override_is_respected() {
        let cfg = KimiK3VisionConfig {
            patch_size: 14,
            merge_kernel_size: 2,
            in_patch_limit: 65536,
            patch_limit_on_one_side: 512,
            fixed_output_tokens: Some(64),
        };
        assert_eq!(navit_visual_tokens(1920, 1080, &cfg), Some(64));
        assert_eq!(
            compute(
                Some(ImageSize {
                    width: 1920,
                    height: 1080,
                }),
                None,
                &cfg,
            ),
            TokenComputation::Exact(64 + 10)
        );
    }
}
