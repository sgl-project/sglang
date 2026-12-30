// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Router API and storage hint protocol.

use crate::{
    models::{Compatibility, PageHash, Prefix},
    ControlError,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

pub const MAX_INTEGER: u64 = (1 << 53) - 1;
pub(crate) const MAX_TIME_MS: u64 = 86_400_000;
pub(crate) const MAX_TTL_SECONDS: f64 = 31_536_000.0;
pub(crate) const MAX_SCOPE_TOKENS: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub(crate) enum HashScheme {
    #[serde(rename = "sglang.sha256.u32le.i64.v1")]
    Tokens,
    #[serde(rename = "sglang.storage.sha256.u32le.v1")]
    StoragePages,
}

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
    #[serde(alias = "session_finished")]
    TaskFinished,
    TaskCancelled,
    RequestObserved,
    RequestFinished,
    Prepare,
    Resume,
    ToolWait,
    RequestStarted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Action {
    #[serde(rename = "sglang.prefetch", alias = "prefetch")]
    Prefetch,
    #[serde(rename = "sglang.pin", alias = "pin")]
    Pin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PinMode {
    Acquire,
    Renew,
    Release,
}

fn valid_text(text: &str) -> bool {
    (1..=256).contains(&text.chars().count())
}

pub(crate) fn validate_compatibility(layout: &Compatibility) -> Result<(), ControlError> {
    let components = &layout.components;
    if !valid_text(&layout.namespace)
        || !valid_text(&layout.layout_id)
        || layout
            .cache_salt
            .as_ref()
            .is_some_and(|salt| salt.chars().count() > 256)
        || !(1..=256).contains(&layout.page_size)
        || !(1..=64).contains(&components.len())
        || components.iter().any(|name| !valid_text(name))
        || components.iter().collect::<HashSet<_>>().len() != components.len()
    {
        return Err("InvalidPrefix".into());
    }
    Ok(())
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Task {
    pub session_id: String,
    pub incarnation: String,
}

#[derive(Default, Deserialize)]
pub(crate) struct Request {
    pub kind: Option<ControlKind>,
    pub task: Option<Task>,
    pub parent: Option<Task>,
    pub session_id: Option<String>,
    pub incarnation: Option<String>,
    pub message_id: Option<String>,
    pub event_id: Option<String>,
    pub event: Option<SessionEvent>,
    pub revision: Option<u64>,
    pub branch_revision: Option<u64>,
    pub branch_id: Option<String>,
    pub request_id: Option<String>,
    pub request_incarnation: Option<String>,
    pub cache_salt: Option<String>,
    pub input_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub cascade: bool,
    pub action: Option<Action>,
    pub mode: Option<PinMode>,
    pub claim_id: Option<String>,
    pub ttl_seconds: Option<f64>,
    pub ttl_ms: Option<u64>,
    pub timeout_ms: Option<u64>,
    pub delay_ms: Option<u64>,
    pub worker_url: Option<String>,
    #[serde(default, deserialize_with = "optional_target")]
    pub target: Option<Selector>,
    #[serde(flatten)]
    pub requirements: Requirements,
}

#[derive(Clone, Default, Deserialize)]
pub(crate) struct Requirements {
    pub priority: Option<i32>,
    pub required_protection: Option<String>,
    pub location: Option<Location>,
    pub source: Option<Location>,
    pub destination: Option<Location>,
}

#[derive(Clone, Deserialize)]
pub(crate) struct Location {
    pub tier: String,
    pub backend: Option<String>,
    pub backend_namespace: Option<String>,
    pub engine_id: Option<String>,
}

fn optional_target<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Selector>, D::Error> {
    let target = Option::<serde_json::Value>::deserialize(deserializer)?;
    target
        .filter(|value| !value.as_object().is_some_and(|fields| fields.is_empty()))
        .map(serde_json::from_value)
        .transpose()
        .map_err(serde::de::Error::custom)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub(crate) struct RequestIdentity {
    pub request_id: String,
    #[serde(rename = "request_incarnation")]
    pub incarnation: String,
}

#[derive(Default, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum Selector {
    #[default]
    Session,
    StoredSession,
    Branch {
        branch_id: String,
        revision: Option<u64>,
    },
    Request(RequestIdentity),
    Prefix(Box<Prefix>),
}

#[derive(Deserialize)]
pub(crate) struct PrefixFields {
    pub compatibility: Compatibility,
    pub start_token: u64,
    pub end_token: u64,
    pub token_ids: Option<Vec<u32>>,
    pub page_hashes: Option<Vec<PageHash>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Hint {
    Prefetch,
    Pin,
    Attach,
    SessionPrefetch,
    SessionPin,
    Unpin,
    Close,
    Inspect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Status {
    Queued,
    Running,
    Submitted,
    Completed,
    Partial,
    Missing,
    Deferred,
    Unsupported,
    Failed,
    Cancelled,
    Unknown,
}

impl Status {
    pub fn pending(self) -> bool {
        matches!(self, Self::Queued | Self::Running)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) struct Domain {
    pub pool: String,
    pub tenant: String,
    pub namespace: String,
    pub layout_id: String,
    pub page_size: u64,
    /// Logical component -> number of trailing pages (zero means all pages).
    pub windows: BTreeMap<String, usize>,
}

impl Domain {
    pub fn compatibility(&self, salt: Option<String>) -> Compatibility {
        Compatibility {
            namespace: self.namespace.clone(),
            layout_id: self.layout_id.clone(),
            page_size: self.page_size,
            components: self.windows.keys().cloned().collect(),
            cache_salt: salt,
            hash_scheme: HashScheme::Tokens,
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ReceiverRole {
    Store,
    #[default]
    Linker,
}

#[derive(Clone, Default, Deserialize, Serialize)]
pub(crate) struct Tiers {
    pub source: Option<String>,
    pub destination: Option<String>,
    pub location: Option<String>,
    pub protection: Option<String>,
}

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct Registration {
    pub backend: String,
    #[serde(default)]
    pub role: ReceiverRole,
    #[serde(default)]
    pub tiers: Tiers,
    pub workers: Vec<String>,
    pub domain: Domain,
    pub actions: Vec<Hint>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Update {
    pub status: Status,
    pub code: Option<String>,
    #[serde(default)]
    pub submitted: u64,
    #[serde(default)]
    pub missing: u64,
    pub pinned: Option<bool>,
}

impl Update {
    pub fn new(status: Status) -> Self {
        Self {
            status,
            code: None,
            submitted: 0,
            missing: 0,
            pinned: None,
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum Incoming {
    Register(Box<Registration>),
    Reply { id: String, update: Update },
}

#[derive(Serialize)]
pub(crate) struct Delivery<'a> {
    pub id: &'a str,
    pub domain: &'a Domain,
    pub session_id: &'a str,
    pub action: Hint,
    pub deadline_ms: u64,
    pub max_objects: usize,
    pub pages: &'a [PageHash],
    /// Per-component deadlines aligned with the component's page range.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub deadlines: BTreeMap<String, Vec<u64>>,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ClaimState {
    Active,
    Released,
    Expired,
    Unknown,
}
