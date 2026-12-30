// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Immutable prefix snapshots. Only the wire format uses hexadecimal page keys.

use crate::{protocol::*, ControlError};
use data_encoding::HEXLOWER;
use serde::{Deserialize, Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub(crate) struct SessionIdentity {
    pub caller_id: String,
    pub session_id: String,
    pub incarnation: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Compatibility {
    pub namespace: String,
    pub cache_salt: Option<String>,
    pub layout_id: String,
    pub page_size: u64,
    pub components: Vec<String>,
    pub hash_scheme: HashScheme,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(try_from = "String")]
pub(crate) struct PageHash([u8; 32]);

impl TryFrom<String> for PageHash {
    type Error = &'static str;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        let mut bytes = [0; 32];
        if text.len() != HEXLOWER.encode_len(bytes.len()) {
            return Err("invalid page hash length");
        }
        HEXLOWER
            .decode_mut(text.as_bytes(), &mut bytes)
            .map_err(|_| "invalid lowercase page hash")?;
        Ok(Self(bytes))
    }
}

impl Serialize for PageHash {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&HEXLOWER.encode(&self.0))
    }
}

/// Mirror RadixKey and storage_namespace_seed(None, salt) in the Engine.
pub(crate) fn storage_pages(
    tokens: &[u32],
    page: usize,
    cache_salt: Option<&str>,
) -> Arc<[PageHash]> {
    let prior = cache_salt.filter(|value| !value.is_empty()).map(|salt| {
        Sha256::new()
            .chain_update(b"sglang-cache-namespace-v1\x00\x01")
            .chain_update((salt.len() as u64).to_le_bytes())
            .chain_update(salt.as_bytes())
            .finalize()
            .into()
    });
    sgl_kv_indexer::hash::page_digests(tokens, page, prior)
        .take(tokens.len() / page)
        .map(PageHash)
        .collect()
}

#[derive(Debug, PartialEq, Eq)]
enum Material {
    Tokens(Box<[u32]>),
    Pages(Arc<[PageHash]>),
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "PrefixFields")]
pub(crate) struct Prefix {
    pub branch: Option<String>,
    pub original_end: u64,
    pub layout: Compatibility,
    domain: Option<Domain>,
    material: Material,
}

impl Prefix {
    pub fn observed(
        branch: String,
        domain: &Domain,
        layout: Compatibility,
        tokens: &[u32],
        original_end: u64,
    ) -> Result<Self, ControlError> {
        let page = layout.page_size as usize;
        let end = tokens.len().min(MAX_SCOPE_TOKENS) / page * page;
        if end == 0 || original_end < tokens.len() as u64 {
            return Err("InvalidPrefix".into());
        }
        let material = if page * size_of::<u32>() < size_of::<PageHash>() {
            Material::Tokens(tokens[..end].into())
        } else {
            Material::Pages(storage_pages(
                &tokens[..end],
                page,
                layout.cache_salt.as_deref(),
            ))
        };
        Ok(Self {
            branch: Some(branch),
            domain: Some(domain.clone()),
            layout,
            original_end,
            material,
        })
    }

    pub fn explicit_hashes(&self) -> bool {
        self.domain.is_none() && self.layout.hash_scheme == HashScheme::StoragePages
    }

    pub fn compatible(&self, domain: &Domain) -> bool {
        // Frozen requests remain bound to the original tenant and component windows.
        if let Some(origin) = &self.domain {
            return origin == domain;
        }
        self.layout.namespace == domain.namespace
            && self.layout.layout_id == domain.layout_id
            && self.layout.page_size == domain.page_size
            && self.layout.components.iter().eq(domain.windows.keys())
    }

    pub fn bytes(&self) -> usize {
        match &self.material {
            Material::Tokens(tokens) => size_of_val(&**tokens),
            Material::Pages(pages) => size_of_val(&**pages),
        }
    }

    /// Return the backing allocation and the number of pages in this hint.
    /// A shorter prefetch can share its address buffer with the branch.
    pub fn pages(&self, limit: Option<usize>) -> (Arc<[PageHash]>, usize) {
        let page = self.layout.page_size as usize;
        let count = limit.unwrap_or(MAX_SCOPE_TOKENS) / page;
        let pages = match &self.material {
            Material::Tokens(tokens) => storage_pages(
                &tokens[..tokens.len().min(count * page)],
                page,
                self.layout.cache_salt.as_deref(),
            ),
            Material::Pages(pages) => pages.clone(),
        };
        let selected = pages.len().min(count);
        (pages, selected)
    }
}

impl TryFrom<PrefixFields> for Prefix {
    type Error = &'static str;

    fn try_from(fields: PrefixFields) -> Result<Self, Self::Error> {
        let mut layout = fields.compatibility;
        validate_compatibility(&layout).map_err(|_| "invalid layout")?;
        layout.components.sort();
        let end = fields.end_token;
        let page = layout.page_size;
        if fields.start_token != 0
            || end == 0
            || end > MAX_SCOPE_TOKENS as u64
            || !end.is_multiple_of(page)
        {
            return Err("invalid prefix");
        }
        let material = match (layout.hash_scheme, fields.token_ids, fields.page_hashes) {
            (HashScheme::Tokens, Some(tokens), None) if tokens.len() as u64 == end => {
                storage_pages(&tokens, page as usize, layout.cache_salt.as_deref())
            }
            (HashScheme::StoragePages, None, Some(pages)) if pages.len() as u64 == end / page => {
                pages.into()
            }
            _ => return Err("invalid prefix"),
        };
        Ok(Self {
            branch: None,
            domain: None,
            layout,
            original_end: end,
            material: Material::Pages(material),
        })
    }
}
