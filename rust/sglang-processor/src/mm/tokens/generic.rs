// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Generic heuristic visual-token fallback used only when a model is
//! unsupported or required dimensions/config are unavailable.

use super::{FallbackReason, ImageSize, TokenComputation};

/// Default spatial stride (`patch_size * merge_size`, e.g. `14 * 2 = 28`)
/// shared across mainstream ViT + spatial-merge VLMs.
const DEFAULT_VISION_STRIDE: usize = 28;
const MIN_IMAGE_TOKENS: usize = 16;
const MAX_IMAGE_TOKENS: usize = 4096;

/// Conservative fallback when an image's dimensions are unavailable (e.g. an
/// un-prefetched HTTP URL or an image whose orientation relies on XMP).
pub const UNKNOWN_IMAGE_TOKENS: usize = 1024;

/// Heuristic fallback: `ceil(W / 28) * ceil(H / 28)` clamped to `[16, 4096]`,
/// or [`UNKNOWN_IMAGE_TOKENS`] when dimensions are unknown.
pub fn compute(size: Option<ImageSize>, reason: FallbackReason) -> TokenComputation {
    let (estimated, final_reason) = match size {
        Some(ImageSize { width, height }) if width > 0 && height > 0 => {
            let gw = (width as usize).div_ceil(DEFAULT_VISION_STRIDE);
            let gh = (height as usize).div_ceil(DEFAULT_VISION_STRIDE);
            (
                gw.saturating_mul(gh)
                    .clamp(MIN_IMAGE_TOKENS, MAX_IMAGE_TOKENS),
                reason,
            )
        }
        _ => (UNKNOWN_IMAGE_TOKENS, FallbackReason::MissingImageDimensions),
    };
    TokenComputation::Heuristic {
        estimated,
        reason: final_reason,
    }
}
