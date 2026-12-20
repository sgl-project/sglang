// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Latest page-aligned prefixes for active tasks.

#[cfg(test)]
mod tests;

use crate::{
    models::{Compatibility, Prefix, SessionIdentity},
    protocol::{validate_compatibility, Selector, MAX_INTEGER},
    ControlError,
};
use std::{collections::BTreeMap, sync::Arc};

type Result<T> = std::result::Result<T, ControlError>;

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

struct Branch {
    prefix: Arc<Prefix>,
    revision: u64,
}

pub struct Association {
    pub session: SessionIdentity,
    pub session_revision: u64,
    pub branch_id: String,
    pub branch_revision: u64,
    pub request: RequestIdentity,
    pub compatibility: Compatibility,
    pub tokens: Vec<u32>,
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
    requests: BTreeMap<RequestIdentity, Arc<Prefix>>,
}

pub struct SessionIndex {
    limits: SessionLimits,
    sessions: BTreeMap<SessionIdentity, Session>,
    usage: IndexUsage,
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

    fn check_id(&self, id: &str) -> Result<()> {
        if id.is_empty() || id.len() > self.limits.max_identifier_bytes {
            return Err("InvalidIdentity".into());
        }
        Ok(())
    }

    fn check_compatibility(&self, compatibility: &Compatibility) -> Result<()> {
        validate_compatibility(compatibility)?;
        for id in [&compatibility.namespace, &compatibility.layout_id]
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
            return Err("InvalidIdentity".into());
        }
        if compatibility.components.len() > self.limits.max_components {
            return Err(ControlError::Capacity("components capacity".into()));
        }
        Ok(())
    }

    pub fn start_session(
        &mut self,
        id: SessionIdentity,
        parent: Option<SessionIdentity>,
        revision: u64,
    ) -> Result<()> {
        for field in [&id.caller_id, &id.session_id, &id.incarnation] {
            self.check_id(field)?;
        }
        if let Some(session) = self.sessions.get(&id) {
            return if session.parent == parent && session.start_revision == revision {
                Ok(())
            } else {
                Err(ControlError::Conflict("Conflict".into()))
            };
        }
        if revision >= MAX_INTEGER {
            return Err("StaleRevision".into());
        }
        if self
            .sessions
            .keys()
            .any(|session| session.caller_id == id.caller_id && session.session_id == id.session_id)
        {
            return Err(ControlError::Conflict("Conflict".into()));
        }
        if parent.as_ref().is_some_and(|parent| {
            parent.caller_id != id.caller_id || !self.sessions.contains_key(parent)
        }) {
            return Err("UnknownParent".into());
        }
        if self.usage.sessions >= self.limits.max_sessions {
            return Err(ControlError::Capacity("sessions capacity".into()));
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

    fn advance(&mut self, task: &SessionIdentity, revision: u64) -> Result<&mut Session> {
        let session = self.sessions.get_mut(task).ok_or("task_started required")?;
        if revision <= session.revision || revision >= MAX_INTEGER {
            return Err("StaleRevision".into());
        }
        session.revision = revision;
        Ok(session)
    }

    pub fn advance_revision(&mut self, task: &SessionIdentity, revision: u64) -> Result<()> {
        self.advance(task, revision).map(drop)
    }

    pub fn associate(&mut self, association: Association, pool: &str) -> Result<()> {
        let Association {
            session: task,
            session_revision,
            branch_id,
            branch_revision,
            request,
            compatibility,
            tokens,
            original_end,
        } = association;
        self.check_id(&branch_id)?;
        self.check_id(&request.request_id)?;
        self.check_id(&request.incarnation)?;
        self.check_compatibility(&compatibility)?;
        let session = self
            .sessions
            .get_mut(&task)
            .ok_or("task_started required")?;
        let branch = session.branches.get(&branch_id);
        let previous = session.requests.get(&request);
        let prefix = Arc::new(Prefix::observed(
            branch_id.clone(),
            pool,
            compatibility,
            &tokens,
            original_end,
        )?);
        if session_revision == session.revision
            && branch.is_some_and(|current| {
                current.revision == branch_revision && current.prefix == prefix
            })
            && previous == Some(&prefix)
        {
            return Ok(());
        }
        if session_revision <= session.revision
            || session_revision >= MAX_INTEGER
            || branch_revision > MAX_INTEGER
            || branch.is_some_and(|current| branch_revision <= current.revision)
        {
            return Err("StaleRevision".into());
        }
        if branch.is_none() && self.usage.branches >= self.limits.max_branches {
            return Err(ControlError::Capacity("branches capacity".into()));
        }
        if previous.is_none() && self.usage.requests >= self.limits.max_requests {
            return Err(ControlError::Capacity("requests capacity".into()));
        }
        // Only a branch and its request own a snapshot. Jobs keep the inner
        // page array, so admission never depends on outstanding deliveries.
        let reclaimed = match (branch.map(|current| &current.prefix), previous) {
            (Some(latest), Some(frozen)) if Arc::ptr_eq(latest, frozen) => latest.bytes(),
            (latest, frozen) => latest
                .into_iter()
                .chain(frozen)
                .filter(|entry| Arc::strong_count(entry) == 1)
                .map(|entry| entry.bytes())
                .sum(),
        };
        self.usage.token_material_bytes = (self.usage.token_material_bytes - reclaimed)
            .checked_add(prefix.bytes())
            .filter(|bytes| *bytes <= self.limits.max_token_material_bytes)
            .ok_or_else(|| ControlError::Capacity("token material capacity".into()))?;
        self.usage.branches += usize::from(branch.is_none());
        self.usage.requests += usize::from(previous.is_none());
        session.revision = session_revision;
        session.branches.insert(
            branch_id,
            Branch {
                prefix: prefix.clone(),
                revision: branch_revision,
            },
        );
        session.requests.insert(request, prefix);
        Ok(())
    }

    pub fn forget_request(
        &mut self,
        task: &SessionIdentity,
        request: &RequestIdentity,
        revision: u64,
    ) -> Result<()> {
        self.check_id(&request.request_id)?;
        self.check_id(&request.incarnation)?;
        if let Some(prefix) = self.advance(task, revision)?.requests.remove(request) {
            self.usage.requests -= 1;
            if let Some(released) = Arc::into_inner(prefix) {
                self.usage.token_material_bytes -= released.bytes();
            }
        }
        Ok(())
    }

    pub fn finish(
        &mut self,
        task: &SessionIdentity,
        revision: u64,
        cascade: bool,
    ) -> Result<Vec<SessionIdentity>> {
        let current = self.session_revision(task).ok_or("task_started required")?;
        if revision <= current || revision > MAX_INTEGER {
            return Err("StaleRevision".into());
        }
        let mut ended = Vec::new();
        let mut pending = vec![task.clone()];
        while let Some(id) = pending.pop() {
            let session = self.sessions.remove(&id).ok_or("task_started required")?;
            self.usage.sessions -= 1;
            self.usage.branches -= session.branches.len();
            self.usage.requests -= session.requests.len();
            let latest = session.branches.into_values().map(|branch| branch.prefix);
            for prefix in latest
                .chain(session.requests.into_values())
                .filter_map(Arc::into_inner)
            {
                self.usage.token_material_bytes -= prefix.bytes();
            }
            for (child, active) in &mut self.sessions {
                if active.parent.as_ref() == Some(&id) {
                    active.parent = None;
                    if cascade {
                        pending.push(child.clone());
                    }
                }
            }
            ended.push(id);
        }
        Ok(ended)
    }

    pub fn select<'a>(
        &'a self,
        task: &SessionIdentity,
        selector: &'a Selector,
    ) -> Result<Vec<Option<&'a Prefix>>> {
        let session = self.sessions.get(task).ok_or("task_started required")?;
        let prefix = match selector {
            Selector::StoredSession => return Ok(vec![None]),
            Selector::Session => {
                return Ok(session
                    .branches
                    .values()
                    .map(|branch| Some(branch.prefix.as_ref()))
                    .collect())
            }
            Selector::Branch {
                branch_id,
                revision,
            } => {
                let branch = session.branches.get(branch_id).ok_or("unknown branch")?;
                if revision.is_some_and(|expected| expected != branch.revision) {
                    return Err("StaleRevision".into());
                }
                &branch.prefix
            }
            Selector::Request {
                request_id,
                request_incarnation,
            } => {
                let request = RequestIdentity {
                    request_id: request_id.clone(),
                    incarnation: request_incarnation.clone(),
                };
                session.requests.get(&request).ok_or("unknown request")?
            }
            Selector::Prefix(prefix) => {
                self.check_compatibility(&prefix.layout)?;
                prefix
            }
        };
        Ok(vec![Some(prefix)])
    }
}
