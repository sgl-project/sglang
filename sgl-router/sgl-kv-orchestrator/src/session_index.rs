// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Latest page-aligned prefixes for active tasks.

use crate::{
    models::{Compatibility, PrefixTarget, SessionIdentity},
    protocol::{validate_compatibility, validate_prefix, Selector, MAX_INTEGER, MAX_SCOPE_TOKENS},
};
use serde_json::Value;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IndexError {
    InvalidIdentity,
    InvalidPrefix,
    Conflict,
    StaleRevision,
    UnknownSession,
    UnknownParent,
    UnknownBranch,
    UnknownRequest,
    UnsupportedSelector,
    Capacity(&'static str),
}

impl std::fmt::Display for IndexError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownSession => formatter.write_str("task_started required"),
            Self::UnknownBranch => formatter.write_str("unknown branch"),
            Self::UnknownRequest => formatter.write_str("unknown request"),
            Self::Capacity(scope) => write!(formatter, "{scope} capacity"),
            other => write!(formatter, "{other:?}"),
        }
    }
}

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionLimits {
    pub max_sessions: usize,
    pub max_branches: usize,
    pub max_requests: usize,
    pub max_token_material_bytes: usize,
    pub max_claims: usize,
    pub max_intents: usize,
    pub max_identifier_bytes: usize,
    pub max_components: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RequestIdentity {
    pub request_id: String,
    pub incarnation: String,
}

#[derive(Clone, PartialEq, Eq)]
struct Material {
    branch: String,
    prefix: Arc<PrefixTarget>,
    original_end: u64,
}

impl Material {
    fn bytes(&self) -> usize {
        self.prefix.bytes()
    }

    fn freed_bytes(self) -> usize {
        // A branch and its request can share the same token allocation.
        if Arc::strong_count(&self.prefix) == 1 {
            self.bytes()
        } else {
            0
        }
    }
}

struct Branch {
    material: Material,
    revision: u64,
}

pub struct Association {
    pub session: SessionIdentity,
    pub session_revision: u64,
    pub branch_id: String,
    pub branch_revision: u64,
    pub request: Option<RequestIdentity>,
    pub compatibility: Compatibility,
    pub tokens: Vec<u32>,
    pub original_end: u64,
}

pub struct ResolvedPrefix {
    pub target: PrefixTarget,
    pub branch: Option<String>,
    pub original_end: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct IndexUsage {
    pub sessions: usize,
    pub branches: usize,
    pub requests: usize,
    pub token_material_bytes: usize,
}

struct Session {
    revision: u64,
    start_revision: u64,
    parent: Option<SessionIdentity>,
    branches: BTreeMap<String, Branch>,
    requests: BTreeMap<RequestIdentity, Material>,
}

pub struct SessionIndex {
    limits: SessionLimits,
    sessions: BTreeMap<SessionIdentity, Session>,
    usage: IndexUsage,
}

/// Mirror storage_namespace_seed(None, salt) and get_storage_hash_str.
/// Each page inherits all 32 digest bytes, never the truncated KV event ID.
pub(crate) fn storage_pages(tokens: &[u32], page: usize, salt: Option<&str>) -> Vec<String> {
    use sha2::{Digest, Sha256};
    let prior = salt.filter(|value| !value.is_empty()).map(|salt| {
        Sha256::new()
            .chain_update(b"sglang-cache-namespace-v1\x00\x01")
            .chain_update((salt.len() as u64).to_le_bytes())
            .chain_update(salt.as_bytes())
            .finalize()
            .into()
    });
    sgl_kv_indexer::hash::page_digests(tokens, page, prior)
        .take(tokens.len() / page)
        .map(|hash| format!("{:x}", sha2::digest::Output::<Sha256>::from(hash)))
        .collect()
}

impl SessionIndex {
    pub fn new(limits: SessionLimits) -> Self {
        Self {
            limits,
            sessions: BTreeMap::new(),
            usage: IndexUsage::default(),
        }
    }

    pub fn usage(&self) -> IndexUsage {
        self.usage
    }

    fn check_id(&self, id: &str) -> Result<(), IndexError> {
        if id.is_empty() || id.len() > self.limits.max_identifier_bytes {
            return Err(IndexError::InvalidIdentity);
        }
        Ok(())
    }

    fn check_compatibility(&self, compatibility: &Compatibility) -> Result<(), IndexError> {
        validate_compatibility(compatibility).map_err(|_| IndexError::InvalidPrefix)?;
        for id in [
            &compatibility.namespace,
            &compatibility.layout_id,
            &compatibility.hash_scheme,
        ]
        .into_iter()
        .chain(&compatibility.components)
        {
            self.check_id(id)?;
        }
        if compatibility
            .cache_salt
            .as_ref()
            .is_some_and(|salt| salt.len() > self.limits.max_identifier_bytes)
        {
            return Err(IndexError::InvalidIdentity);
        }
        if compatibility.components.len() > self.limits.max_components {
            return Err(IndexError::Capacity("components"));
        }
        Ok(())
    }

    pub fn start_session(
        &mut self,
        id: SessionIdentity,
        parent: Option<SessionIdentity>,
        revision: u64,
    ) -> Result<(), IndexError> {
        for field in [&id.caller_id, &id.session_id, &id.incarnation] {
            self.check_id(field)?;
        }
        if let Some(session) = self.sessions.get(&id) {
            return if session.parent == parent && session.start_revision == revision {
                Ok(())
            } else {
                Err(IndexError::Conflict)
            };
        }
        if revision >= MAX_INTEGER {
            return Err(IndexError::StaleRevision);
        }
        if self
            .sessions
            .keys()
            .any(|session| session.caller_id == id.caller_id && session.session_id == id.session_id)
        {
            return Err(IndexError::Conflict);
        }
        if parent.as_ref().is_some_and(|parent| {
            parent.caller_id != id.caller_id || !self.sessions.contains_key(parent)
        }) {
            return Err(IndexError::UnknownParent);
        }
        if self.usage.sessions >= self.limits.max_sessions {
            return Err(IndexError::Capacity("sessions"));
        }
        self.sessions.insert(
            id,
            Session {
                revision,
                start_revision: revision,
                parent,
                branches: BTreeMap::new(),
                requests: BTreeMap::new(),
            },
        );
        self.usage.sessions += 1;
        Ok(())
    }

    pub fn session_revision(&self, task: &SessionIdentity) -> Option<u64> {
        self.sessions.get(task).map(|session| session.revision)
    }

    pub fn advance_revision(
        &mut self,
        task: &SessionIdentity,
        revision: u64,
    ) -> Result<(), IndexError> {
        let session = self
            .sessions
            .get_mut(task)
            .ok_or(IndexError::UnknownSession)?;
        if revision <= session.revision || revision >= MAX_INTEGER {
            return Err(IndexError::StaleRevision);
        }
        session.revision = revision;
        Ok(())
    }

    pub fn associate(&mut self, association: Association) -> Result<(), IndexError> {
        self.associate_for_worker(association, None)
    }

    pub(crate) fn associate_for_worker(
        &mut self,
        mut association: Association,
        namespace: Option<&str>,
    ) -> Result<(), IndexError> {
        self.check_id(&association.branch_id)?;
        if let Some(request) = &association.request {
            self.check_id(&request.request_id)?;
            self.check_id(&request.incarnation)?;
        }
        self.check_compatibility(&association.compatibility)?;
        let page = association.compatibility.page_size as usize;
        let end = association.tokens.len().min(MAX_SCOPE_TOKENS) / page * page;
        if end == 0 || association.original_end < association.tokens.len() as u64 {
            return Err(IndexError::InvalidPrefix);
        }
        association.tokens.truncate(end);
        association.compatibility.components.sort();
        let session = self
            .sessions
            .get_mut(&association.session)
            .ok_or(IndexError::UnknownSession)?;
        let branch = session.branches.get(&association.branch_id);
        let request = association
            .request
            .as_ref()
            .and_then(|id| session.requests.get(id));
        let mut prefix = PrefixTarget {
            kind: "prefix".into(),
            compatibility: association.compatibility,
            start_token: 0,
            end_token: end as u64,
            token_ids: None,
            page_hashes: None,
            key_namespace: None,
        };
        // Very small pages can make a digest list larger than the original input.
        if namespace.is_some() && page >= 16 {
            let salt = prefix.compatibility.cache_salt.as_deref();
            prefix.compatibility.hash_scheme = crate::protocol::PAGE_HASH_SCHEME.into();
            prefix.page_hashes = Some(storage_pages(&association.tokens, page, salt));
        } else {
            prefix.token_ids = Some(association.tokens.into_boxed_slice().into_vec());
        }
        prefix.key_namespace = namespace.map(str::to_owned);
        let material = Material {
            branch: association.branch_id.clone(),
            prefix: Arc::new(prefix),
            original_end: association.original_end,
        };
        if association.session_revision == session.revision
            && branch.is_some_and(|branch| {
                branch.revision == association.branch_revision && branch.material == material
            })
            && (association.request.is_none() || request == Some(&material))
        {
            return Ok(());
        }
        if association.session_revision <= session.revision
            || association.session_revision >= MAX_INTEGER
            || association.branch_revision > MAX_INTEGER
            || branch.is_some_and(|branch| association.branch_revision <= branch.revision)
        {
            return Err(IndexError::StaleRevision);
        }
        let new_branch = usize::from(branch.is_none());
        let new_request = usize::from(association.request.is_some() && request.is_none());
        if self.usage.branches + new_branch > self.limits.max_branches {
            return Err(IndexError::Capacity("branches"));
        }
        if self.usage.requests + new_request > self.limits.max_requests {
            return Err(IndexError::Capacity("requests"));
        }
        let branch_material = branch.map(|branch| &branch.material);
        let reclaimed = match (branch_material, request) {
            (Some(branch), Some(request)) if Arc::ptr_eq(&branch.prefix, &request.prefix) => {
                if Arc::strong_count(&branch.prefix) == 2 {
                    branch.bytes()
                } else {
                    0
                }
            }
            (branch, request) => branch
                .into_iter()
                .chain(request)
                .filter(|material| Arc::strong_count(&material.prefix) == 1)
                .map(Material::bytes)
                .sum(),
        };
        let bytes = (self.usage.token_material_bytes - reclaimed)
            .checked_add(material.bytes())
            .filter(|bytes| *bytes <= self.limits.max_token_material_bytes)
            .ok_or(IndexError::Capacity("token material"))?;

        session.revision = association.session_revision;
        session.branches.insert(
            association.branch_id,
            Branch {
                material: material.clone(),
                revision: association.branch_revision,
            },
        );
        if let Some(id) = association.request {
            session.requests.insert(id, material);
        }
        self.usage.branches += new_branch;
        self.usage.requests += new_request;
        self.usage.token_material_bytes = bytes;
        Ok(())
    }

    pub fn forget_request(
        &mut self,
        task: &SessionIdentity,
        request: &RequestIdentity,
        revision: u64,
    ) -> Result<(), IndexError> {
        self.check_id(&request.request_id)?;
        self.check_id(&request.incarnation)?;
        self.advance_revision(task, revision)?;
        if let Some(material) = self
            .sessions
            .get_mut(task)
            .expect("active task")
            .requests
            .remove(request)
        {
            self.usage.requests -= 1;
            self.usage.token_material_bytes -= material.freed_bytes();
        }
        Ok(())
    }

    pub fn finish(
        &mut self,
        task: &SessionIdentity,
        revision: u64,
        cascade: bool,
    ) -> Result<Vec<SessionIdentity>, IndexError> {
        let current = self
            .session_revision(task)
            .ok_or(IndexError::UnknownSession)?;
        if revision <= current || revision > MAX_INTEGER {
            return Err(IndexError::StaleRevision);
        }
        let mut ended = vec![task.clone()];
        let mut next = 0;
        while let Some(id) = ended.get(next) {
            let session = self.sessions.remove(id).expect("active task");
            self.usage.sessions -= 1;
            self.usage.branches -= session.branches.len();
            self.usage.requests -= session.requests.len();
            for material in session
                .branches
                .into_values()
                .map(|branch| branch.material)
                .chain(session.requests.into_values())
            {
                self.usage.token_material_bytes -= material.freed_bytes();
            }
            let children = self
                .sessions
                .iter_mut()
                .filter_map(|(child, session)| {
                    if session.parent.as_ref() == Some(id) {
                        session.parent = None;
                        return cascade.then(|| child.clone());
                    }
                    None
                })
                .collect::<Vec<_>>();
            ended.extend(children);
            next += 1;
        }
        Ok(ended)
    }

    pub fn resolve(
        &self,
        task: &SessionIdentity,
        selector: &Value,
    ) -> Result<Vec<ResolvedPrefix>, IndexError> {
        let decoded = if selector.is_null()
            || selector.as_object().is_some_and(|fields| fields.is_empty())
        {
            Selector::Session
        } else {
            serde_json::from_value(selector.clone()).map_err(|_| IndexError::UnsupportedSelector)?
        };
        self.select(task, &decoded)
    }

    pub(crate) fn select(
        &self,
        task: &SessionIdentity,
        selector: &Selector,
    ) -> Result<Vec<ResolvedPrefix>, IndexError> {
        let session = self.sessions.get(task).ok_or(IndexError::UnknownSession)?;
        let scope = |material: &Material, branch| ResolvedPrefix {
            target: material.prefix.as_ref().clone(),
            branch,
            original_end: material.original_end,
        };
        match selector {
            Selector::Session => Ok(session
                .branches
                .iter()
                .map(|(id, branch)| scope(&branch.material, Some(id.clone())))
                .collect()),
            Selector::Branch {
                branch_id,
                revision,
            } => {
                let branch = session
                    .branches
                    .get(branch_id)
                    .ok_or(IndexError::UnknownBranch)?;
                if revision.is_some_and(|rev| rev != branch.revision) {
                    return Err(IndexError::StaleRevision);
                }
                Ok(vec![scope(&branch.material, Some(branch_id.clone()))])
            }
            Selector::Request {
                request_id,
                request_incarnation,
            } => {
                let request = RequestIdentity {
                    request_id: request_id.clone(),
                    incarnation: request_incarnation.clone(),
                };
                let material = session
                    .requests
                    .get(&request)
                    .ok_or(IndexError::UnknownRequest)?;
                Ok(vec![scope(material, Some(material.branch.clone()))])
            }
            Selector::Prefix { fields } => {
                let mut target = PrefixTarget {
                    kind: "prefix".into(),
                    compatibility: fields.compatibility.clone(),
                    start_token: fields.start_token,
                    end_token: fields.end_token,
                    page_hashes: fields.page_hashes.clone(),
                    token_ids: fields.token_ids.clone(),
                    key_namespace: None,
                };
                validate_prefix(&target).map_err(|_| IndexError::InvalidPrefix)?;
                self.check_compatibility(&target.compatibility)?;
                target.compatibility.components.sort();
                Ok(vec![ResolvedPrefix {
                    original_end: target.end_token,
                    target,
                    branch: None,
                }])
            }
            Selector::StoredSession => Err(IndexError::UnsupportedSelector),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_pages_match_engine_namespace_and_skip_partial_pages() {
        let tokens: Vec<_> = (0..33).collect();
        let pages = storage_pages(&tokens, 16, Some("demo"));
        assert_eq!(
            serde_json::to_value(pages).unwrap(),
            serde_json::json!([
                "9a819ca6708eb9259833a3d634221cd1499249c9ef74705853fbedff92687ce0",
                "0853ce975b6eecab9efb4604a2c014a5e2a38f3c953dc933549159bcf6fa2b64"
            ])
        );
        assert_eq!(
            storage_pages(&tokens, 16, Some("")),
            storage_pages(&tokens, 16, None)
        );
    }
}
