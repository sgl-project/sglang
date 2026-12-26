// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Chained page digests shared by KV event lookup and storage hints.

use sha2::{Digest, Sha256};

/// The caller supplies the namespace seed and decides whether to include a
/// partial final page. The next page always inherits the full parent digest.
pub fn page_digests(
    tokens: &[u32],
    page_size: usize,
    mut prior: Option<[u8; 32]>,
) -> impl ExactSizeIterator<Item = [u8; 32]> + '_ {
    tokens.chunks(page_size).map(move |page| {
        let mut hasher = Sha256::new();
        if let Some(parent) = prior {
            hasher.update(parent);
        }
        for token in page {
            hasher.update(token.to_le_bytes());
        }
        let digest = hasher.finalize().into();
        prior = Some(digest);
        digest
    })
}

/// Convert a full 32-byte SHA256 digest to the signed i64 truncation that
/// SGLang publishes on the wire (top 64 bits, big-endian, reinterpreted as
/// signed).
///
/// Mirrors Python's `hash_str_to_int64`:
/// ```text
/// uint64_val = int(hash_str[:16], 16)
/// return uint64_val - 2**64 if uint64_val >= 2**63 else uint64_val
/// ```
/// which is equivalent to `i64::from_be_bytes(digest[..8])`.
#[inline]
pub fn sha256_to_i64(digest: &[u8; 32]) -> i64 {
    let mut top = [0u8; 8];
    top.copy_from_slice(&digest[..8]);
    i64::from_be_bytes(top)
}
