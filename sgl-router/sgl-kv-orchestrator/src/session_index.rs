// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Latest page-aligned prefixes for active tasks.

#[cfg(test)]
mod tests;

use crate::{
    ingress::Route,
    models::{Compatibility, Prefix, SessionIdentity},
    protocol::{Domain, RequestIdentity, Selector, MAX_INTEGER},
    ControlError,
};
use std::{collections::BTreeMap, sync::Arc, time::Instant};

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

pub(crate) struct Branch {
    pub prefix: Arc<Prefix>,
    revision: u64,
    pub worker: String,
    pub at: Instant,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct IndexUsage {
    pub sessions: usize,
    pub branches: usize,
    pub requests: usize,
    pub token_material_bytes: usize,
}

pub(crate) type Memberships = BTreeMap<Domain, String>;

pub(crate) struct Session {
    pub last_seen: Instant,
    pub memberships: Memberships,
    pub revision: u64,
    start_revision: u64,
    parent: Option<SessionIdentity>,
    branches: BTreeMap<String, Branch>,
    requests: BTreeMap<RequestIdentity, Arc<Prefix>>,
}

impl Session {
    pub fn route(&self, branch: Option<&str>) -> Option<&Branch> {
        match branch {
            Some(id) => self.branches.get(id),
            None => self.branches.values().max_by_key(|candidate| candidate.at),
        }
    }
}

pub(crate) struct SessionIndex {
    limits: SessionLimits,
    pub active: BTreeMap<SessionIdentity, Session>,
    pub usage: IndexUsage,
}

impl SessionIndex {
    pub fn new(limits: SessionLimits) -> Self {
        Self {
            limits,
            active: BTreeMap::new(),
            usage: IndexUsage::default(),
        }
    }

    fn check_id(&self, id: &str) -> Result<()> {
        if id.is_empty() || id.len() > self.limits.max_identifier_bytes {
            return Err("InvalidIdentity".into());
        }
        Ok(())
    }

    fn check_compatibility(&self, compatibility: &Compatibility) -> Result<()> {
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
        if let Some(session) = self.active.get_mut(&id) {
            return if session.parent == parent && session.start_revision == revision {
                session.last_seen = Instant::now();
                Ok(())
            } else {
                Err(ControlError::Conflict("Conflict".into()))
            };
        }
        if revision >= MAX_INTEGER {
            return Err("StaleRevision".into());
        }
        if self
            .active
            .keys()
            .any(|session| session.caller_id == id.caller_id && session.session_id == id.session_id)
        {
            return Err(ControlError::Conflict("Conflict".into()));
        }
        if parent.as_ref().is_some_and(|owner| {
            owner.caller_id != id.caller_id || !self.active.contains_key(owner)
        }) {
            return Err("UnknownParent".into());
        }
        if self.active.len() >= self.limits.max_sessions {
            return Err(ControlError::Capacity("sessions capacity".into()));
        }
        self.active.insert(
            id,
            Session {
                last_seen: Instant::now(),
                memberships: BTreeMap::new(),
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
        self.active.get(task).map(|session| session.revision)
    }

    pub fn advance(&mut self, task: &SessionIdentity, revision: u64) -> Result<&mut Session> {
        let session = self.active.get_mut(task).ok_or("task_started required")?;
        if revision <= session.revision || revision >= MAX_INTEGER {
            return Err("StaleRevision".into());
        }
        session.revision = revision;
        session.last_seen = Instant::now();
        Ok(session)
    }

    /// A route and its prefix become visible together after successful admission.
    pub fn associate(
        &mut self,
        task: &SessionIdentity,
        route: &Route,
        domain: &Domain,
        supports_close: bool,
    ) -> Result<bool> {
        let context = &route.context;
        let request = context.request();
        self.check_id(&context.branch_id)?;
        self.check_id(&request.request_id)?;
        self.check_id(&request.incarnation)?;
        // Domain fields were validated when the receiver registered.
        let layout = domain.compatibility(route.salt.clone());
        self.check_compatibility(&layout)?;
        let session = self.active.get_mut(task).ok_or("task_started required")?;
        let branch = session.branches.get(&context.branch_id);
        if branch.is_some_and(|current| current.at > route.observed_at) {
            return Err("stale route".into());
        }
        let changed = branch.is_some_and(|current| {
            current.worker != route.worker || !current.prefix.compatible(domain)
        });
        let previous = session.requests.get(&request);
        let observed = Prefix::observed(
            context.branch_id.clone(),
            domain,
            layout,
            &route.tokens,
            route.original_end as u64,
        )?;
        let replay = context.revision == session.revision
            && branch.is_some_and(|current| {
                current.revision == context.branch_revision && *current.prefix == observed
            })
            && previous.map(Arc::as_ref) == Some(&observed);
        if !replay
            && (context.revision <= session.revision
                || context.revision >= MAX_INTEGER
                || context.branch_revision > MAX_INTEGER
                || branch.is_some_and(|current| context.branch_revision <= current.revision))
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
            .checked_add(observed.bytes())
            .filter(|bytes| *bytes <= self.limits.max_token_material_bytes)
            .ok_or_else(|| ControlError::Capacity("token material capacity".into()))?;
        self.usage.branches += usize::from(branch.is_none());
        self.usage.requests += usize::from(previous.is_none());
        if supports_close {
            session
                .memberships
                .insert(domain.clone(), route.worker.clone());
        }
        session.revision = context.revision;
        session.last_seen = session.last_seen.max(route.observed_at);
        let prefix = match previous {
            Some(frozen) if replay => frozen.clone(),
            _ => Arc::new(observed),
        };
        session.branches.insert(
            context.branch_id.clone(),
            Branch {
                prefix: prefix.clone(),
                revision: context.branch_revision,
                worker: route.worker.clone(),
                at: route.observed_at,
            },
        );
        session.requests.insert(request, prefix);
        Ok(changed)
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
    ) -> Result<Vec<(SessionIdentity, Memberships)>> {
        let current = self.session_revision(task).ok_or("task_started required")?;
        if revision <= current || revision > MAX_INTEGER {
            return Err("StaleRevision".into());
        }
        let mut ended = Vec::new();
        let mut pending = std::collections::VecDeque::from([task.clone()]);
        while let Some(id) = pending.pop_front() {
            let session = self.active.remove(&id).ok_or("task_started required")?;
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
            for (child, active) in &mut self.active {
                if active.parent.as_ref() == Some(&id) {
                    active.parent = None;
                    if cascade {
                        pending.push_back(child.clone());
                    }
                }
            }
            ended.push((id, session.memberships));
        }
        Ok(ended)
    }

    pub fn select<'a>(
        &'a self,
        task: &SessionIdentity,
        selector: &'a Selector,
    ) -> Result<Vec<Option<&'a Prefix>>> {
        let session = self.active.get(task).ok_or("task_started required")?;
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
            Selector::Request(request) => session.requests.get(request).ok_or("unknown request")?,
            Selector::Prefix(prefix) => {
                self.check_compatibility(&prefix.layout)?;
                prefix.as_ref()
            }
        };
        Ok(vec![Some(prefix)])
    }
}
