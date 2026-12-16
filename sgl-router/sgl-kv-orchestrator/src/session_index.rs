//! Latest page-aligned prefixes for active tasks.
use crate::{
    models::{Compatibility, PrefixTarget, SessionIdentity},
    protocol::{validate_compatibility, validate_prefix, MAX_INTEGER, MAX_SCOPE_TOKENS},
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
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownSession => f.write_str("task_started required"),
            Self::UnknownBranch => f.write_str("unknown branch"),
            Self::UnknownRequest => f.write_str("unknown request"),
            Self::Capacity(scope) => write!(f, "{scope} capacity"),
            other => write!(f, "{other:?}"),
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
fn storage_pages(tokens: &[u32], page: usize, salt: &str) -> Vec<String> {
    use sha2::{Digest, Sha256};
    let mut prior = Sha256::new()
        .chain_update(b"sglang-cache-namespace-v1\x00\x01")
        .chain_update((salt.len() as u64).to_le_bytes())
        .chain_update(salt.as_bytes())
        .finalize();
    tokens
        .chunks_exact(page)
        .map(|chunk| {
            let mut h = Sha256::new().chain_update(prior);
            for token in chunk {
                h.update(token.to_le_bytes());
            }
            prior = h.finalize();
            format!("{prior:x}")
        })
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

    fn check_compatibility(&self, c: &Compatibility) -> Result<(), IndexError> {
        validate_compatibility(c).map_err(|_| IndexError::InvalidPrefix)?;
        for id in [&c.namespace, &c.layout_id, &c.hash_scheme]
            .into_iter()
            .chain(&c.components)
        {
            self.check_id(id)?;
        }
        if c.cache_salt
            .as_ref()
            .is_some_and(|salt| salt.len() > self.limits.max_identifier_bytes)
        {
            return Err(IndexError::InvalidIdentity);
        }
        if c.components.len() > self.limits.max_components {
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
            .any(|s| s.caller_id == id.caller_id && s.session_id == id.session_id)
        {
            return Err(IndexError::Conflict);
        }
        if parent
            .as_ref()
            .is_some_and(|p| p.caller_id != id.caller_id || !self.sessions.contains_key(p))
        {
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

    pub fn associate(&mut self, a: Association) -> Result<(), IndexError> {
        self.associate_for_worker(a, None)
    }

    pub(crate) fn associate_for_worker(
        &mut self,
        mut a: Association,
        namespace: Option<&str>,
    ) -> Result<(), IndexError> {
        self.check_id(&a.branch_id)?;
        if let Some(request) = &a.request {
            self.check_id(&request.request_id)?;
            self.check_id(&request.incarnation)?;
        }
        self.check_compatibility(&a.compatibility)?;
        let page = a.compatibility.page_size as usize;
        let end = a.tokens.len().min(MAX_SCOPE_TOKENS) / page * page;
        if end == 0 || a.original_end < a.tokens.len() as u64 {
            return Err(IndexError::InvalidPrefix);
        }
        a.tokens.truncate(end);
        a.compatibility.components.sort();
        a.compatibility.cache_salt = a.compatibility.cache_salt.filter(|salt| !salt.is_empty());

        let session = self
            .sessions
            .get_mut(&a.session)
            .ok_or(IndexError::UnknownSession)?;
        let branch = session.branches.get(&a.branch_id);
        let request = a.request.as_ref().and_then(|id| session.requests.get(id));
        let mut prefix = PrefixTarget {
            kind: "prefix".into(),
            compatibility: a.compatibility,
            start_token: 0,
            end_token: end as u64,
            token_ids: None,
            page_hashes: None,
            key_namespace: None,
        };
        // Very small pages can make a digest list larger than the original input.
        if let Some(ns) = namespace.filter(|_| page >= 16) {
            let salt = crate::client::encode_salt(ns, prefix.compatibility.cache_salt.as_deref());
            prefix.compatibility.hash_scheme = crate::protocol::PAGE_HASH_SCHEME.into();
            prefix.page_hashes = Some(storage_pages(&a.tokens, page, &salt));
            prefix.key_namespace = Some(ns.to_string());
        } else {
            prefix.token_ids = Some(a.tokens.into_boxed_slice().into_vec());
        }
        let material = Material {
            branch: a.branch_id.clone(),
            prefix: Arc::new(prefix),
            original_end: a.original_end,
        };
        if a.session_revision == session.revision
            && branch.is_some_and(|b| b.revision == a.branch_revision && b.material == material)
            && (a.request.is_none() || request == Some(&material))
        {
            return Ok(());
        }
        if a.session_revision <= session.revision
            || a.session_revision >= MAX_INTEGER
            || a.branch_revision > MAX_INTEGER
            || branch.is_some_and(|b| a.branch_revision <= b.revision)
        {
            return Err(IndexError::StaleRevision);
        }
        let new_branch = usize::from(branch.is_none());
        let new_request = usize::from(a.request.is_some() && request.is_none());
        if self.usage.branches + new_branch > self.limits.max_branches {
            return Err(IndexError::Capacity("branches"));
        }
        if self.usage.requests + new_request > self.limits.max_requests {
            return Err(IndexError::Capacity("requests"));
        }
        let branch_material = branch.map(|b| &b.material);
        let reclaimed = match (branch_material, request) {
            (Some(b), Some(r)) if Arc::ptr_eq(&b.prefix, &r.prefix) => {
                if Arc::strong_count(&b.prefix) == 2 {
                    b.bytes()
                } else {
                    0
                }
            }
            (b, r) => b
                .into_iter()
                .chain(r)
                .filter(|m| Arc::strong_count(&m.prefix) == 1)
                .map(Material::bytes)
                .sum(),
        };
        let bytes = (self.usage.token_material_bytes - reclaimed)
            .checked_add(material.bytes())
            .filter(|n| *n <= self.limits.max_token_material_bytes)
            .ok_or(IndexError::Capacity("token material"))?;

        session.revision = a.session_revision;
        session.branches.insert(
            a.branch_id,
            Branch {
                material: material.clone(),
                revision: a.branch_revision,
            },
        );
        if let Some(id) = a.request {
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
                .map(|b| b.material)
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
        let s = self.sessions.get(task).ok_or(IndexError::UnknownSession)?;
        let scope = |material: &Material, branch| ResolvedPrefix {
            target: material.prefix.as_ref().clone(),
            branch,
            original_end: material.original_end,
        };
        let kind = match selector {
            Value::Null => "session",
            Value::Object(fields) if fields.is_empty() => "session",
            _ => selector["kind"]
                .as_str()
                .ok_or(IndexError::UnsupportedSelector)?,
        };
        match kind {
            "session" => Ok(s
                .branches
                .iter()
                .map(|(id, b)| scope(&b.material, Some(id.clone())))
                .collect()),
            "branch" => {
                let id = selector["branch_id"]
                    .as_str()
                    .ok_or(IndexError::InvalidIdentity)?;
                let b = s.branches.get(id).ok_or(IndexError::UnknownBranch)?;
                if selector.get("revision").is_some()
                    && selector["revision"].as_u64() != Some(b.revision)
                {
                    return Err(IndexError::StaleRevision);
                }
                Ok(vec![scope(&b.material, Some(id.into()))])
            }
            "request" => {
                let request = RequestIdentity {
                    request_id: selector["request_id"]
                        .as_str()
                        .ok_or(IndexError::InvalidIdentity)?
                        .into(),
                    incarnation: selector["request_incarnation"]
                        .as_str()
                        .ok_or(IndexError::InvalidIdentity)?
                        .into(),
                };
                let material = s.requests.get(&request).ok_or(IndexError::UnknownRequest)?;
                Ok(vec![scope(material, Some(material.branch.clone()))])
            }
            "prefix" => {
                let mut target =
                    validate_prefix(selector).map_err(|_| IndexError::InvalidPrefix)?;
                self.check_compatibility(&target.compatibility)?;
                target.compatibility.components.sort();
                target.compatibility.cache_salt = target
                    .compatibility
                    .cache_salt
                    .filter(|salt| !salt.is_empty());
                Ok(vec![ResolvedPrefix {
                    original_end: target.end_token,
                    target,
                    branch: None,
                }])
            }
            _ => Err(IndexError::UnsupportedSelector),
        }
    }
}
