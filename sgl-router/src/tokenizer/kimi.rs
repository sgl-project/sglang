// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Kimi-K3's tokenization: `sglang_processor` renders its prompts, and the
//! checkpoint's `tokenization_kimi.py` encodes them in chunks.

use anyhow::Result;
use dynamo_tokenizers::{EncodeSegment, Tokenizer};

/// `tokenization_kimi.py` encodes 400k-char windows, each split after 25k
/// consecutive (non-)whitespace chars, and BPE is not chunk-invariant.
pub(super) fn encode(tokenizer: &Tokenizer, segments: &[EncodeSegment<'_>]) -> Result<Vec<u32>> {
    Ok(tokenizer
        .encode_segments(&sglang_processor::kimi_k3_chunks(segments))?
        .token_ids()
        .to_vec())
}
