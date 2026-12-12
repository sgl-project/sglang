// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Projection of Mooncake Store object events onto logical KV-indexer pages.

use std::collections::HashMap;
use std::io::Cursor;

use rmpv::decode::value::read_value;
use rmpv::Value;

use super::{
    env_nonempty, expect_array, map_field, Action, BridgeConfig, BridgeError, EventActions,
};
use crate::pb::TierType;
use crate::service::{COMPONENT_FULL, COMPONENT_MAMBA};

/// Configuration for projecting Mooncake Store object events onto logical
/// KV-indexer pages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MooncakeEventConfig {
    pub namespace: String,
    pub tenant: String,
    pub block_size: u32,
    pub full_suffixes: Vec<String>,
    pub mamba_suffixes: Vec<String>,
}

impl MooncakeEventConfig {
    pub fn from_env() -> Result<Option<Self>, BridgeError> {
        let Some(full) = env_nonempty("KV_INDEXER_MOONCAKE_FULL_SUFFIXES") else {
            return Ok(None);
        };
        let invalid = || BridgeError::Config("invalid Mooncake event projection settings".into());
        let block_size = env_nonempty("KV_INDEXER_MOONCAKE_BLOCK_SIZE")
            .and_then(|value| value.parse::<u32>().ok())
            .filter(|size| *size > 0)
            .ok_or_else(invalid)?;
        let split_suffixes = |raw: &str| {
            raw.split(',')
                .map(|suffix| suffix.trim().to_owned())
                .collect::<Vec<_>>()
        };
        let full_suffixes = split_suffixes(&full);
        let mamba_suffixes = env_nonempty("KV_INDEXER_MOONCAKE_MAMBA_SUFFIXES")
            .map(|raw| split_suffixes(&raw))
            .unwrap_or_default();
        Ok(Some(Self {
            namespace: std::env::var("KV_INDEXER_MOONCAKE_NAMESPACE").unwrap_or_default(),
            tenant: std::env::var("KV_INDEXER_MOONCAKE_TENANT")
                .unwrap_or_else(|_| "default".into()),
            block_size,
            full_suffixes,
            mamba_suffixes,
        }))
    }
}

/// Project Store objects onto logical pages using the direct linker's exact
/// object suffixes. The bridge is configured per Store namespace and layout.
pub(super) struct MooncakeEvents {
    namespace: String,
    tenant: String,
    block_size: u32,
    suffixes: HashMap<String, u64>,
    full: u64,
    mamba: u64,
    resident: HashMap<i64, u64>,
}

impl MooncakeEvents {
    pub(super) fn from_config(config: &BridgeConfig) -> Result<Option<Self>, BridgeError> {
        let Some(mooncake) = config.mooncake.as_ref() else {
            return Ok(None);
        };
        let invalid = || BridgeError::Config("invalid Mooncake event projection settings".into());
        if mooncake.block_size == 0
            || mooncake.full_suffixes.is_empty()
            || config.clear_tiers != [TierType::TierDram as i32]
        {
            return Err(invalid());
        }
        let mut suffixes = HashMap::new();
        let mut required = [0u64; 2];
        for (component, list) in [&mooncake.full_suffixes, &mooncake.mamba_suffixes]
            .into_iter()
            .enumerate()
        {
            for suffix in list {
                let suffix = suffix.trim();
                let Some(bit) = 1u64.checked_shl(suffixes.len() as u32) else {
                    return Err(invalid());
                };
                if !suffix.starts_with('_') || suffixes.insert(suffix.to_owned(), bit).is_some() {
                    return Err(invalid());
                }
                required[component] |= bit;
            }
        }
        Ok(Some(Self {
            namespace: mooncake.namespace.clone(),
            tenant: mooncake.tenant.clone(),
            block_size: mooncake.block_size,
            suffixes,
            full: required[0],
            mamba: required[1],
            resident: HashMap::new(),
        }))
    }

    fn ready(&self, bits: u64) -> u32 {
        if bits & self.full != self.full {
            return 0;
        }
        COMPONENT_FULL
            | if self.mamba != 0 && bits & self.mamba == self.mamba {
                COMPONENT_MAMBA
            } else {
                0
            }
    }

    pub(super) fn decode(
        &mut self,
        payload: &[u8],
        reset: bool,
    ) -> Result<EventActions, BridgeError> {
        let value = read_value(&mut Cursor::new(payload))
            .map_err(|error| BridgeError::Decode(error.to_string()))?;
        let batch = expect_array(&value, "Mooncake KVEventBatch")?;
        let events = batch
            .get(1)
            .and_then(Value::as_array)
            .ok_or_else(|| BridgeError::Decode("missing Mooncake KV events".into()))?;
        let tier = TierType::TierDram as i32;
        let mut actions = EventActions::default();
        if reset {
            self.resident.clear();
            actions.actions.push(Action::ClearAll);
        }
        for event in events {
            let Value::Map(fields) = event else {
                continue;
            };
            let field = |name| map_field(fields, name).and_then(Value::as_str);
            if field("tenant_id") != Some(self.tenant.as_str()) {
                continue;
            }
            if field("type") == Some("AllBlocksCleared") {
                self.resident.clear();
                actions.actions.push(Action::ClearAll);
                continue;
            }
            if field("medium") != Some("cpu") {
                continue;
            }
            let Some(key) = field("object_key").and_then(|key| key.strip_prefix(&self.namespace))
            else {
                continue;
            };
            let Some((hash, suffix)) = key.split_at_checked(64) else {
                continue;
            };
            let Some(&bit) = self.suffixes.get(suffix) else {
                continue;
            };
            if !hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                continue;
            }
            let Ok(hash) = u64::from_str_radix(&hash[..16], 16) else {
                continue;
            };
            let hash = hash as i64;
            let before = self.resident.get(&hash).copied().unwrap_or(0);
            let after = match field("type") {
                Some("BlockStored") => before | bit,
                Some("BlockRemoved") => before & !bit,
                _ => continue,
            };
            if after == 0 {
                self.resident.remove(&hash);
            } else {
                self.resident.insert(hash, after);
            }
            let (old, new) = (self.ready(before), self.ready(after));
            if old != new {
                if new == 0 {
                    actions.revoke(tier, vec![hash]);
                } else {
                    actions.record_report(
                        tier,
                        None,
                        vec![hash],
                        Some(new),
                        Some(self.block_size),
                        true,
                    );
                }
            }
        }
        Ok(actions)
    }
}
