// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Lightweight metadata-only multimodal token estimation.
//!
//! Computes visual token counts from image dimensions and per-image request
//! options without decoding pixels or depending on `dynamo-multimodal`.

pub mod generic;

pub use generic::UNKNOWN_IMAGE_TOKENS;

use serde_json::{Map, Value};

/// Post-EXIF image dimensions passed to [`VisionProfile::estimate_image_tokens`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSize {
    pub width: u32,
    pub height: u32,
}

/// Visual-token estimate for a single media item together with its reliability.
///
/// - `Exact`: derived from a verified model-specific processor rule and
///   effective server preprocessing config.
/// - `Heuristic`: model-agnostic approximation that steers routing and load
///   accounting without hard-rejecting valid requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenEstimate {
    Exact(usize),
    Heuristic(usize),
}

impl TokenEstimate {
    pub const fn tokens(self) -> usize {
        match self {
            Self::Exact(n) | Self::Heuristic(n) => n,
        }
    }

    pub const fn is_heuristic(self) -> bool {
        matches!(self, Self::Heuristic(_))
    }
}

impl Default for TokenEstimate {
    fn default() -> Self {
        Self::Exact(0)
    }
}

/// Model vision estimation profile owned by `sglang-processor`.
///
/// Future model-specific variants (e.g. MiniMax-M3, Qwen-VL, GLM) extend this
/// enum inside `sglang-processor` without requiring model-specific logic in
/// `sgl-router`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum VisionProfile {
    #[default]
    Generic,
}

impl VisionProfile {
    /// Estimate visual tokens for a single image from its post-EXIF
    /// [`ImageSize`] and per-image request `options` (e.g. extra fields on the
    /// `image_url` JSON object).
    pub fn estimate_image_tokens(
        &self,
        size: Option<ImageSize>,
        _options: Option<&Map<String, Value>>,
    ) -> TokenEstimate {
        match self {
            Self::Generic => generic::estimate(size),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_profile_estimates_clamps_and_falls_back() {
        let profile = VisionProfile::Generic;
        assert_eq!(
            profile.estimate_image_tokens(
                Some(ImageSize {
                    width: 560,
                    height: 280,
                }),
                None,
            ),
            TokenEstimate::Heuristic(200)
        );
        assert_eq!(
            profile.estimate_image_tokens(
                Some(ImageSize {
                    width: 1120,
                    height: 560,
                }),
                None,
            ),
            TokenEstimate::Heuristic(800)
        );
        assert_eq!(
            profile.estimate_image_tokens(
                Some(ImageSize {
                    width: 10,
                    height: 10,
                }),
                None,
            ),
            TokenEstimate::Heuristic(16)
        );
        assert_eq!(
            profile.estimate_image_tokens(
                Some(ImageSize {
                    width: 4096,
                    height: 4096,
                }),
                None,
            ),
            TokenEstimate::Heuristic(4096)
        );
        assert_eq!(
            profile.estimate_image_tokens(None, None),
            TokenEstimate::Heuristic(UNKNOWN_IMAGE_TOKENS)
        );
    }
}
