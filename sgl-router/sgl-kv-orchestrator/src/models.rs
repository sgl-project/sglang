//! Immutable logical identities and version fences, independent of operations.
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Compatibility {
    pub namespace: String,
    pub cache_salt: Option<String>,
    pub layout_id: String,
    pub page_size: u64,
    pub components: Vec<String>,
    pub hash_scheme: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefixTarget {
    pub kind: String,
    pub compatibility: Compatibility,
    pub start_token: u64,
    pub end_token: u64,
    pub token_ids: Option<Vec<u32>>,
}

/// Identity survives worker changes; a worker epoch is deliberately absent.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SessionIdentity {
    pub caller_id: String,
    pub session_id: String,
    pub incarnation: String,
}
