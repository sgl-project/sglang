//! Validation for the Engine public action wire contract.
use crate::models::{Compatibility, PrefixTarget};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;

pub const PROTOCOL_VERSION: &str = "0.1";
pub const ACTION_VERSION: &str = "1.0";
pub const HASH_SCHEME: &str = "sglang.sha256.u32le.i64.v1";
pub const MAX_INTEGER: u64 = (1 << 53) - 1;
pub(crate) const MAX_SCOPE_TOKENS: usize = 65_536;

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
    pub mode: String,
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

pub(crate) fn validate_action_payload(kind: &str, payload: &Value) -> Result<(), Error> {
    use Error::{InvalidPayload, Unsupported};
    if !matches!(kind, "sglang.pin" | "sglang.prefetch" | "sglang.demote") {
        return Err(Unsupported);
    }
    let decode_error = |_| InvalidPayload;
    if kind == "sglang.pin" {
        let pin = Pin::deserialize(payload).map_err(decode_error)?;
        validate_prefix(&pin.target)?;
        validate_location(&pin.location)?;
        if !matches!(pin.mode.as_str(), "acquire" | "renew" | "release")
            || !valid_text(&pin.claim_id)
            || pin.revision > MAX_INTEGER
            || pin
                .ttl_seconds
                .is_some_and(|ttl| ttl <= 0.0 || ttl > 31_536_000.0)
            || pin
                .required_protection
                .as_deref()
                .is_some_and(|p| !matches!(p, "eviction_exclusion" | "eviction_priority"))
        {
            return Err(InvalidPayload);
        }
        if pin.location.tier != "host" {
            return Err(Unsupported);
        }
        if (pin.mode == "release") != (pin.ttl_seconds.is_none() && pin.priority.is_none()) {
            return Err(InvalidPayload);
        }
        return Ok(());
    }
    let transfer = Transfer::deserialize(payload).map_err(decode_error)?;
    validate_prefix(&transfer.target)?;
    validate_location(&transfer.source)?;
    validate_location(&transfer.destination)?;
    if transfer
        .timeout_ms
        .is_some_and(|ms| !(1..=86_400_000).contains(&ms))
    {
        return Err(InvalidPayload);
    }
    match (
        kind,
        transfer.source.tier.as_str(),
        transfer.destination.tier.as_str(),
    ) {
        ("sglang.prefetch", "storage", "host") => Ok(()),
        ("sglang.demote", "host", "storage") => Ok(()),
        (_, "gpu", _) | (_, _, "gpu") => Err(Unsupported),
        _ => Err(InvalidPayload),
    }
}

fn valid_text(text: &str) -> bool {
    (1..=256).contains(&text.chars().count())
}

fn validate_location(location: &Location) -> Result<(), Error> {
    let storage = location.tier == "storage";
    if !matches!(location.tier.as_str(), "gpu" | "host" | "storage")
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
        || c.hash_scheme != HASH_SCHEME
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
        || prefix.start_token >= prefix.end_token
        || prefix.end_token > MAX_SCOPE_TOKENS as u64
        || prefix.start_token % page != 0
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
