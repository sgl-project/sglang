//! Policy state coordination for active and tool-waiting branches.
mod reconcile;
mod settle;

use crate::{
    client::CapacitySnapshot,
    config::PolicyConfig,
    models::{PrefixTarget, SessionIdentity},
    runtime::{Actor, IntentId, Poll},
    telemetry::{ToolDurationTracker, WorkerRateTracker},
};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::{Duration, Instant},
};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct BranchKey {
    pub task: SessionIdentity,
    pub branch_id: String,
}

enum Lifecycle {
    ActiveRequest,
    ToolWaiting {
        started_at: Instant,
        expected_wait_ms: Option<u64>,
    },
    Idle,
}

struct DeferredPrefetch {
    due_at: Instant,
    prefix: PrefixTarget,
    worker_url: String,
    branch_revision: u64,
    engine_epoch: String,
}

#[derive(Clone)]
struct PinHandle {
    intent_id: IntentId,
    claim_id: String,
    revision: u64,
    priority: i32,
    had_ttl: bool,
    releasing: bool,
    checked_before_resume: bool,
}

struct TransferHandle {
    intent_id: IntentId,
    action: String,
    started_at: Instant,
    requested_tokens: u64,
    missing_tokens: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HostAccess {
    Normal,
    /// Prefix is still GPU-L1-only / mid-backup in `write_back`; retry after deadline.
    GpuUnpublished(Instant),
    /// Host reclamation is blocked by GPU residency or structural dependency.
    DemoteBlocked,
    /// Engine rejected/unsupported PIN during the current wait.
    PinSuppressed,
}

struct TrackedBranch {
    worker_url: String,
    engine_epoch: String,
    branch_revision: u64,
    tool_name: Option<String>,
    lifecycle: Lifecycle,
    host_tokens: u64,
    storage_ready_tokens: u64,
    access: HostAccess,
    jit_prefetched: bool,
    pin: Option<PinHandle>,
    transfer: Option<TransferHandle>,
    deferred_prefetch: Option<DeferredPrefetch>,
}

impl TrackedBranch {
    fn new(
        worker_url: String,
        engine_epoch: String,
        branch_revision: u64,
        tool_name: Option<String>,
        lifecycle: Lifecycle,
        total_tokens: u64,
    ) -> Self {
        Self {
            worker_url,
            engine_epoch,
            branch_revision,
            tool_name,
            lifecycle,
            host_tokens: total_tokens,
            storage_ready_tokens: total_tokens,
            access: HostAccess::Normal,
            jit_prefetched: false,
            pin: None,
            transfer: None,
            deferred_prefetch: None,
        }
    }

    fn record_wait_done(&self, tools: &mut ToolDurationTracker, now: Instant) {
        if let Lifecycle::ToolWaiting { started_at, .. } = self.lifecycle {
            tools.record(
                self.tool_name.as_deref(),
                now.saturating_duration_since(started_at).as_millis() as u64,
            );
        }
    }

    fn gpu_unpublished(&self, now: Instant) -> bool {
        matches!(self.access, HostAccess::GpuUnpublished(t) if t > now)
    }

    fn demote_blocked(&self, now: Instant) -> bool {
        matches!(self.access, HostAccess::DemoteBlocked) || self.gpu_unpublished(now)
    }

    fn pin_blocked(&self, now: Instant) -> bool {
        matches!(self.access, HostAccess::PinSuppressed) || self.gpu_unpublished(now)
    }
}

const HOST_UNPUBLISHED_BACKOFF: Duration = Duration::from_millis(400);
const CLAIM_REFRESH_LEAD_MS: u64 = 250;
const PIN_PRIORITY_DEADBAND: i32 = 500;
const HARD_PIN_RELEASE_GRACE_MS: u64 = 500;

/// Fallback classifier for Engine `status == "missing"` receipts where the prefix
/// is still GPU-L1 resident / mid-backup rather than evicted to L3 storage.
/// TODO: Replace with a structured Engine error code once PR #54180 exposes one.
fn is_host_unpublished(reason: &str) -> bool {
    reason.contains("not fully published")
        || reason.contains("must be host resident")
        || reason.contains("publication fence")
}

pub(crate) struct Policy {
    started_at: Instant,
    cfg: PolicyConfig,
    tools: ToolDurationTracker,
    rates: WorkerRateTracker,
    branches: BTreeMap<BranchKey, TrackedBranch>,
    capacity_in_flight: BTreeSet<String>,
    last_capacity_poll: BTreeMap<String, Instant>,
    reclaimed_credit: BTreeMap<String, u64>,
    hard_pin_claims: BTreeMap<(String, String), (String, u64, Instant)>,
    intent_seq: u64,
}

impl Policy {
    pub fn new(cfg: PolicyConfig) -> Self {
        Self {
            started_at: Instant::now(),
            tools: ToolDurationTracker::new(&cfg),
            rates: WorkerRateTracker::new(&cfg),
            cfg,
            branches: BTreeMap::new(),
            capacity_in_flight: BTreeSet::new(),
            last_capacity_poll: BTreeMap::new(),
            reclaimed_credit: BTreeMap::new(),
            hard_pin_claims: BTreeMap::new(),
            intent_seq: 0,
        }
    }

    pub fn next_deadline(&self) -> Option<Instant> {
        self.branches
            .values()
            .filter_map(|b| b.deferred_prefetch.as_ref().map(|d| d.due_at))
            .min()
    }
}

impl Actor {
    pub(crate) fn next_policy_deadline(&self) -> Option<Instant> {
        self.policy.as_ref()?.next_deadline()
    }

    pub(crate) fn maybe_poll_capacity(&mut self, worker: &str) {
        let Some(caps) = self.caps(worker).cloned() else {
            return;
        };
        let Some(ctl) = self.policy.as_mut() else {
            return;
        };
        let min_gap = Duration::from_millis((self.config.poll_ms * 5).max(250));
        if ctl.capacity_in_flight.contains(worker)
            || ctl
                .last_capacity_poll
                .get(worker)
                .is_some_and(|last| last.elapsed() < min_gap)
        {
            return;
        }
        ctl.capacity_in_flight.insert(worker.into());
        ctl.last_capacity_poll.insert(worker.into(), Instant::now());
        let client = self.client.clone();
        let url = worker.to_owned();
        let epoch = caps.epoch.clone();
        let context = caps.context(&self.config.caller_id);
        self.polls.push(Box::pin(async move {
            Poll::Capacity(url.clone(), epoch, client.capacity(&url, &context).await)
        }));
    }

    pub(crate) fn policy_on_capacity(
        &mut self,
        url: String,
        epoch: String,
        result: Result<CapacitySnapshot, String>,
    ) {
        let Some(ctl) = self.policy.as_mut() else {
            return;
        };
        ctl.capacity_in_flight.remove(&url);
        if let Ok(snapshot) = result {
            ctl.reclaimed_credit.remove(&url);
            ctl.rates.observe_capacity(&url, &epoch, snapshot);
            if ctl.branches.values().any(|b| {
                b.worker_url == url && matches!(b.lifecycle, Lifecycle::ToolWaiting { .. })
            }) {
                self.reconcile_worker_policy(&url);
            }
        }
    }

    pub(crate) fn policy_on_associated(
        &mut self,
        task: &SessionIdentity,
        branch_id: &str,
        worker: &str,
        observed_at: Instant,
    ) {
        if self.policy.is_none() {
            return;
        }
        let Some(caps) = self.caps(worker).cloned() else {
            return;
        };
        let Some((branch_revision, total_tokens)) = self
            .index
            .branch_snapshot(task, branch_id)
            .map(|b| (b.branch_revision, b.tokens.len() as u64))
        else {
            return;
        };
        let key = BranchKey {
            task: task.clone(),
            branch_id: branch_id.into(),
        };

        let mut cancel_ids = Vec::new();
        let mut old_worker = None;
        if let Some(ctl) = self.policy.as_mut() {
            if let Some(b) = ctl.branches.get_mut(&key) {
                b.record_wait_done(&mut ctl.tools, observed_at);
                b.deferred_prefetch = None;
                if let Some(xfer) = b.transfer.take() {
                    if xfer.action == "sglang.demote" || b.worker_url != worker {
                        cancel_ids.push(xfer.intent_id);
                    } else {
                        b.transfer = Some(xfer);
                    }
                }
                if b.worker_url != worker {
                    old_worker = Some(b.worker_url.clone());
                }
                if let Some(pin) = b.pin.take() {
                    cancel_ids.push(pin.intent_id);
                }
                b.worker_url = worker.into();
                b.engine_epoch = caps.epoch;
                b.branch_revision = branch_revision;
                b.lifecycle = Lifecycle::ActiveRequest;
                b.host_tokens = total_tokens;
                b.storage_ready_tokens = b.storage_ready_tokens.max(total_tokens);
                b.access = HostAccess::Normal;
                b.jit_prefetched = false;
            } else {
                ctl.branches.insert(
                    key,
                    TrackedBranch::new(
                        worker.into(),
                        caps.epoch,
                        branch_revision,
                        None,
                        Lifecycle::ActiveRequest,
                        total_tokens,
                    ),
                );
            }
        }
        self.cancel_intents(&cancel_ids);
        if let Some(w) = old_worker {
            self.reconcile_worker_policy(&w);
        }
    }

    pub(crate) fn policy_on_request_finished(&mut self, task: &SessionIdentity) {
        let Some(ctl) = self.policy.as_mut() else {
            return;
        };
        for (k, b) in &mut ctl.branches {
            if &k.task == task && matches!(b.lifecycle, Lifecycle::ActiveRequest) {
                b.lifecycle = Lifecycle::Idle;
            }
        }
    }

    pub(crate) fn policy_on_explicit_signal(
        &mut self,
        task: &SessionIdentity,
        selector: &Value,
        event: &str,
    ) {
        if self.policy.is_none() {
            return;
        }
        let Ok(scopes) = self.index.resolve(task, selector) else {
            return;
        };
        let now = Instant::now();
        let mut cancel_ids = Vec::new();
        if let Some(ctl) = self.policy.as_mut() {
            for scope in scopes {
                let Some(branch_id) = scope.branch else {
                    continue;
                };
                let key = BranchKey {
                    task: task.clone(),
                    branch_id,
                };
                if let Some(b) = ctl.branches.get_mut(&key) {
                    if event == "resume" {
                        b.record_wait_done(&mut ctl.tools, now);
                        b.lifecycle = Lifecycle::ActiveRequest;
                    }
                    b.deferred_prefetch = None;
                    if let Some(xfer) = b.transfer.take() {
                        cancel_ids.push(xfer.intent_id);
                    }
                    if event == "tool_wait_pressure" {
                        if let Some(pin) = b.pin.take() {
                            cancel_ids.push(pin.intent_id);
                        }
                    }
                }
            }
        }
        self.cancel_intents(&cancel_ids);
    }

    pub(crate) fn policy_on_tasks_ended(&mut self, ended: &[SessionIdentity]) {
        let Some(ctl) = self.policy.as_mut() else {
            return;
        };
        let ended_set: BTreeSet<&SessionIdentity> = ended.iter().collect();
        let keys: Vec<BranchKey> = ctl
            .branches
            .keys()
            .filter(|k| ended_set.contains(&k.task))
            .cloned()
            .collect();
        let mut workers = BTreeSet::new();
        let mut cancel_ids = Vec::new();
        for k in keys {
            if let Some(b) = ctl.branches.remove(&k) {
                workers.insert(b.worker_url);
                if let Some(pin) = b.pin {
                    cancel_ids.push(pin.intent_id);
                }
                if let Some(xfer) = b.transfer {
                    cancel_ids.push(xfer.intent_id);
                }
            }
        }
        self.cancel_intents(&cancel_ids);
        for w in workers {
            self.reconcile_worker_policy(&w);
        }
    }

    pub(crate) fn policy_handle_tool_wait(
        &mut self,
        value: &Value,
        task: &SessionIdentity,
    ) -> Result<Value, String> {
        let scopes = self
            .index
            .resolve(task, &value["target"])
            .map_err(|e| e.to_string())?;
        let requested_worker = value["worker_url"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| self.last_route.get(task).map(|(w, _)| w.clone()));
        let mut candidates = self.candidates(requested_worker.as_deref());
        if let Some((preferred, _)) = self.last_route.get(task) {
            candidates.sort_by_key(|url| url != preferred);
        }

        let tool_name = value["tool_name"].as_str().map(str::to_owned);
        let expected_wait_ms = value["expected_wait_ms"].as_u64();
        let now = Instant::now();
        let mut workers = BTreeSet::new();
        let mut branch_ids = Vec::new();

        for scope in scopes {
            let Some(branch_id) = scope.branch else {
                continue;
            };
            let Some(snap) = self.index.branch_snapshot(task, &branch_id) else {
                continue;
            };
            let branch_rev = snap.branch_revision;
            let total_tokens = snap.tokens.len() as u64;
            let Some((worker_url, caps)) = candidates
                .iter()
                .filter_map(|url| self.caps(url).map(|c| (url.clone(), c.clone())))
                .find(|(_, caps)| caps.compatible(&scope.target))
            else {
                continue;
            };
            workers.insert(worker_url.clone());
            let key = BranchKey {
                task: task.clone(),
                branch_id: branch_id.clone(),
            };
            if let Some(ctl) = self.policy.as_mut() {
                let b = ctl.branches.entry(key).or_insert_with(|| {
                    TrackedBranch::new(
                        worker_url.clone(),
                        caps.epoch.clone(),
                        branch_rev,
                        tool_name.clone(),
                        Lifecycle::Idle,
                        total_tokens,
                    )
                });
                b.worker_url = worker_url;
                b.engine_epoch = caps.epoch;
                b.branch_revision = branch_rev;
                if tool_name.is_some() {
                    b.tool_name = tool_name.clone();
                }
                b.deferred_prefetch = None;
                b.access = HostAccess::Normal;
                b.jit_prefetched = false;
                b.lifecycle = Lifecycle::ToolWaiting {
                    started_at: now,
                    expected_wait_ms,
                };
            }
            branch_ids.push(branch_id);
        }

        for w in &workers {
            self.maybe_poll_capacity(w);
            self.reconcile_worker_policy(w);
        }

        let branches: Vec<Value> = self
            .policy
            .as_ref()
            .map(|ctl| {
                branch_ids
                    .into_iter()
                    .filter_map(|branch_id| {
                        let b = ctl.branches.get(&BranchKey {
                            task: task.clone(),
                            branch_id: branch_id.clone(),
                        })?;
                        let decision = if let Some(xfer) = &b.transfer {
                            xfer.action.as_str()
                        } else if b.deferred_prefetch.is_some() {
                            "deferred_prefetch"
                        } else if b.pin.is_some() {
                            "pinned"
                        } else {
                            "tracked"
                        };
                        Some(json!({
                            "branch_id": branch_id,
                            "worker_url": b.worker_url,
                            "decision": decision,
                            "host_tokens": b.host_tokens,
                        }))
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(json!({"state": "scheduled", "branches": branches}))
    }
}
