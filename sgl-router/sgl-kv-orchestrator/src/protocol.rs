// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Validation for the Engine public action wire contract.

use crate::models::{Compatibility, PrefixTarget};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;

pub const PROTOCOL_VERSION: &str = "0.1";
pub const ACTION_VERSION: &str = "1.0";
pub const PAGE_HASH_SCHEME: &str = "sglang.storage.sha256.u32le.v1";
pub const HASH_SCHEME: &str = "sglang.sha256.u32le.i64.v1";
pub const MAX_INTEGER: u64 = (1 << 53) - 1;
pub(crate) const MAX_TIME_MS: u64 = 86_400_000;
pub(crate) const MAX_TTL_SECONDS: f64 = 31_536_000.0;
pub(crate) const MAX_SCOPE_TOKENS: usize = 65_536;

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlKind {
    Capabilities,
    Feedback,
    Query,
    Cancel,
    Submit,
    SessionEvent,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SessionEvent {
    TaskStarted,
    TaskFinished,
    TaskCancelled,
    RequestObserved,
    RequestFinished,
    Prepare,
    Resume,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Action {
    #[serde(rename = "sglang.prefetch")]
    Prefetch,
    #[serde(rename = "sglang.pin")]
    Pin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PinMode {
    Acquire,
    Renew,
    Release,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum OperationStatus {
    Received,
    Queued,
    Accepted,
    Running,
    Cancelling,
    Completed,
    Partial,
    Deferred,
    Missing,
    Unsupported,
    Rejected,
    Failed,
    Cancelled,
    Unconsumed,
}

impl OperationStatus {
    pub fn is_terminal(self) -> bool {
        use OperationStatus::*;
        match self {
            Received | Queued | Accepted | Running | Cancelling => false,
            Completed | Partial | Deferred | Missing | Unsupported | Rejected | Failed
            | Cancelled | Unconsumed => true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ClaimState {
    Active,
    Released,
    Expired,
    Invalidated,
    Unknown,
}

// Decode only string tags, without cloning the surrounding payload.
pub(crate) fn tag<'a, T: Deserialize<'a>>(value: &'a Value) -> Option<T> {
    value.as_str()?;
    T::deserialize(value).ok()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Location {
    pub tier: String,
    pub engine_id: Option<String>,
    pub backend: Option<String>,
    pub backend_namespace: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Transfer {
    // The Engine accepts concrete prefixes; the Router resolves session selectors.
    pub target: Value,
    pub source: Location,
    pub destination: Location,
    #[serde(default, rename = "allow_partial")]
    _allow_partial: bool,
    pub timeout_ms: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pin {
    pub mode: PinMode,
    #[serde(default)]
    pub target: Value,
    pub location: Location,
    pub claim_id: String,
    pub revision: u64,
    pub ttl_seconds: Option<f64>,
    pub priority: Option<i32>,
    pub required_protection: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidPayload,
    Unsupported,
}

pub(crate) fn validate_input(value: &Value) -> Result<(), String> {
    if value
        .get("ttl_ms")
        .is_some_and(|v| v.as_u64().is_none_or(|n| n > MAX_TIME_MS))
    {
        return Err(format!("ttl_ms requires an integer in 0..{MAX_TIME_MS}"));
    }
    if value.get("delay_ms").is_some() {
        return Err("send prepare when the prefetch should start".into());
    }
    for key in ["revision", "branch_revision"] {
        if value
            .get(key)
            .is_some_and(|n| n.as_u64().is_none_or(|n| n > MAX_INTEGER))
        {
            return Err(format!("{key} exceeds the safe integer domain"));
        }
    }
    // Leave a representable successor for closing a session or releasing a PIN.
    if value["revision"].as_u64() == Some(MAX_INTEGER) {
        let needs_finish = tag(&value["kind"]) == Some(ControlKind::SessionEvent)
            && !matches!(
                tag(&value["event"]),
                Some(SessionEvent::TaskFinished | SessionEvent::TaskCancelled)
            );
        let needs_release = tag(&value["action"]) == Some(Action::Pin)
            && tag(&value["mode"]) != Some(PinMode::Release);
        if needs_finish || needs_release {
            return Err("revision leaves no room for cleanup".into());
        }
    }
    let ttl = &value["ttl_seconds"];
    if !ttl.is_null()
        && ttl
            .as_f64()
            .is_none_or(|n| !(n > 0.0 && n <= MAX_TTL_SECONDS))
    {
        return Err("invalid ttl_seconds".into());
    }
    let priority = &value["priority"];
    if !priority.is_null() && i32::deserialize(priority).is_err() {
        return Err("invalid priority".into());
    }
    for tokens in [
        value.get("input_ids"),
        value.get("target").and_then(|v| v.get("token_ids")),
    ]
    .into_iter()
    .flatten()
    .filter(|v| !v.is_null())
    {
        let tokens = tokens.as_array().ok_or("tokens must be a flat array")?;
        if tokens.len() > MAX_SCOPE_TOKENS
            || tokens
                .iter()
                .any(|token| token.as_u64().is_none_or(|n| n > u32::MAX as u64))
        {
            return Err("token capacity/type violation".into());
        }
    }
    Ok(())
}

pub(crate) fn validate_action_payload(action: Action, payload: &Value) -> Result<(), Error> {
    use Error::InvalidPayload;
    let decode_error = |_| InvalidPayload;
    if action == Action::Pin {
        let pin = Pin::deserialize(payload).map_err(decode_error)?;
        if pin.mode == PinMode::Acquire || !pin.target.is_null() {
            let prefix = validate_prefix(&pin.target)?;
            if prefix.page_hashes.is_some_and(|h| h.len() != 1) {
                return Err(InvalidPayload);
            }
        }
        validate_location(&pin.location)?;
        if !valid_text(&pin.claim_id)
            || pin.revision > MAX_INTEGER
            || pin
                .ttl_seconds
                .is_some_and(|ttl| ttl <= 0.0 || ttl > MAX_TTL_SECONDS)
            || pin
                .required_protection
                .as_deref()
                .is_some_and(|p| !matches!(p, "eviction_exclusion" | "eviction_priority"))
        {
            return Err(InvalidPayload);
        }
        if (pin.mode == PinMode::Release) != (pin.ttl_seconds.is_none() && pin.priority.is_none()) {
            return Err(InvalidPayload);
        }
        return Ok(());
    }
    let transfer = Transfer::deserialize(payload).map_err(decode_error)?;
    let prefix = validate_prefix(&transfer.target)?;
    if prefix
        .page_hashes
        .is_some_and(|h| h.len() as u64 != prefix.end_token / prefix.compatibility.page_size)
    {
        return Err(InvalidPayload);
    }
    validate_location(&transfer.source)?;
    validate_location(&transfer.destination)?;
    if transfer
        .timeout_ms
        .is_some_and(|ms| !(1..=MAX_TIME_MS).contains(&ms))
    {
        return Err(InvalidPayload);
    }
    Ok(())
}

fn valid_text(text: &str) -> bool {
    (1..=256).contains(&text.chars().count())
}

pub(crate) fn is_storage_tier(tier: &str) -> bool {
    tier == "storage" || tier.starts_with("storage_")
}

pub(crate) fn valid_tier(tier: &str) -> bool {
    tier.len() <= 256
        && tier.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
        && tier
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
}

fn validate_location(location: &Location) -> Result<(), Error> {
    let storage = is_storage_tier(&location.tier);
    if !valid_tier(&location.tier)
        || (storage && location.engine_id.is_some())
        || (!storage && (location.backend.is_some() || location.backend_namespace.is_some()))
        || [
            &location.engine_id,
            &location.backend,
            &location.backend_namespace,
        ]
        .into_iter()
        .flatten()
        .any(|s| !valid_text(s))
    {
        return Err(Error::InvalidPayload);
    }
    Ok(())
}

pub(crate) fn validate_compatibility(c: &Compatibility) -> Result<(), Error> {
    if ![&c.namespace, &c.layout_id]
        .into_iter()
        .all(|s| valid_text(s))
        || !matches!(c.hash_scheme.as_str(), HASH_SCHEME | PAGE_HASH_SCHEME)
        || c.cache_salt
            .as_ref()
            .is_some_and(|s| s.chars().count() > 256)
        || !(1..=256).contains(&c.page_size)
        || !(1..=64).contains(&c.components.len())
        || c.components.iter().any(|s| !valid_text(s))
        || c.components.iter().collect::<HashSet<_>>().len() != c.components.len()
    {
        return Err(Error::InvalidPayload);
    }
    Ok(())
}

pub(crate) fn validate_prefix(target: &Value) -> Result<PrefixTarget, Error> {
    let prefix = PrefixTarget::deserialize(target).map_err(|_| Error::InvalidPayload)?;
    validate_compatibility(&prefix.compatibility)?;
    let page = prefix.compatibility.page_size;
    if prefix.kind != "prefix"
        || target["compatibility"].get("cache_salt").is_none()
        || prefix.start_token != 0
        || prefix.token_ids.is_some() == prefix.page_hashes.is_some()
        || prefix.page_hashes.is_some() != (prefix.compatibility.hash_scheme == PAGE_HASH_SCHEME)
        || prefix.page_hashes.as_ref().is_some_and(|h| {
            h.is_empty()
                || h.iter().any(|v| {
                    v.len() != 64
                        || !v
                            .bytes()
                            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
                })
        })
        || prefix.start_token >= prefix.end_token
        || prefix.end_token > MAX_SCOPE_TOKENS as u64
        || prefix.end_token % page != 0
        || prefix
            .token_ids
            .as_ref()
            .is_some_and(|ids| ids.len() as u64 != prefix.end_token)
    {
        return Err(Error::InvalidPayload);
    }
    Ok(prefix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn prefetch_and_pin_tier_fields() {
        let target = json!({
            "kind": "prefix",
            "start_token": 0,
            "end_token": 1,
            "token_ids": [1],
            "compatibility": {
                "namespace": "w",
                "cache_salt": null,
                "layout_id": "full",
                "page_size": 1,
                "components": ["full"],
                "hash_scheme": HASH_SCHEME,
            },
        });
        let mut transfer = json!({
            "target": target,
            "destination": {"tier": "gpu", "engine_id": "a"},
            "source": {"tier": "storage_dram", "backend": "store", "backend_namespace": "pool"},
        });
        let check = validate_action_payload;
        let invalid = Err(Error::InvalidPayload);
        assert_eq!(check(Action::Prefetch, &transfer), Ok(()));
        transfer["source"]["engine_id"] = json!("a");
        assert_eq!(check(Action::Prefetch, &transfer), invalid);
        for location in [
            json!({"tier": "gpu", "engine_id": "a"}),
            json!({"tier": "gpu", "backend": "s"}),
            json!({"tier": "gpu", "backend_namespace": "s"}),
            json!({"tier": "bad tier"}),
        ] {
            let pin = json!({
                "target": target,
                "location": location,
                "mode": "acquire",
                "claim_id": "c",
                "revision": 1,
                "ttl_seconds": 5,
            });
            assert_eq!(
                check(Action::Pin, &pin).is_ok(),
                location["engine_id"] == "a"
            );
        }
    }
}
