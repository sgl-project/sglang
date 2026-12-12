//! Timer dispatch, per-worker policy reconciliation, and directive execution.
use super::{
    BranchKey, DeferredPrefetch, Lifecycle, PinHandle, TransferHandle, CLAIM_REFRESH_LEAD_MS,
    HARD_PIN_RELEASE_GRACE_MS, PIN_PRIORITY_DEADBAND,
};
use crate::{
    models::{PrefixTarget, SessionIdentity},
    protocol::ACTION_VERSION,
    runtime::{Actor, IntentId},
    scheduler::{
        compute_shared_prefix_accounting, plan_marginal_retention, BranchPrefixView,
        BranchResidency, InflightOp, PoolSnapshot, SchedTask, TaskDirective,
    },
};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    hash::{Hash, Hasher},
    time::{Duration, Instant},
};

impl Actor {
    pub(crate) fn fire_due_policy_timers(&mut self) {
        let Some(ctl) = self.policy.as_mut() else {
            return;
        };
        let now = Instant::now();
        let mut due = Vec::new();
        for (key, b) in &mut ctl.branches {
            if b.deferred_prefetch
                .as_ref()
                .is_some_and(|d| d.due_at <= now)
            {
                due.push((key.clone(), b.deferred_prefetch.take().unwrap()));
            }
        }
        let mut workers = BTreeSet::new();
        for (key, frozen) in due {
            let valid_branch = self
                .policy
                .as_ref()
                .and_then(|ctl| ctl.branches.get(&key))
                .is_some_and(|b| {
                    matches!(b.lifecycle, Lifecycle::ToolWaiting { .. })
                        && b.transfer.is_none()
                        && b.worker_url == frozen.worker_url
                });
            let valid_rev = self
                .index
                .branch_snapshot(&key.task, &key.branch_id)
                .is_some_and(|s| s.branch_revision == frozen.branch_revision);
            let valid_epoch = self
                .caps(&frozen.worker_url)
                .is_some_and(|c| c.epoch == frozen.engine_epoch);
            if !valid_branch || !valid_rev || !valid_epoch {
                continue;
            }
            workers.insert(frozen.worker_url.clone());
            let missing = self
                .policy
                .as_ref()
                .and_then(|c| c.branches.get(&key))
                .map_or(frozen.prefix.end_token, |b| {
                    frozen.prefix.end_token.saturating_sub(b.host_tokens)
                });
            let _ = self.submit_policy_transfer(
                &key,
                &frozen.worker_url,
                "sglang.prefetch",
                &frozen.prefix,
                missing,
            );
        }
        for w in workers {
            self.reconcile_worker_policy(&w);
        }
    }

    pub(crate) fn reconcile_all_policy_workers(&mut self) {
        let Some(ctl) = self.policy.as_ref() else {
            return;
        };
        let workers: BTreeSet<String> = ctl
            .branches
            .values()
            .filter(|b| matches!(b.lifecycle, Lifecycle::ToolWaiting { .. }))
            .map(|b| b.worker_url.clone())
            .collect();
        for w in workers {
            self.maybe_poll_capacity(&w);
            self.reconcile_worker_policy(&w);
        }
    }

    pub(crate) fn reconcile_worker_policy(&mut self, worker: &str) {
        let Some(caps) = self.caps(worker).cloned() else {
            return;
        };
        let now = Instant::now();
        if let Some(ctl) = self.policy.as_mut() {
            ctl.branches.retain(|k, b| {
                b.worker_url != worker
                    || (b.engine_epoch == caps.epoch
                        && self.index.branch_snapshot(&k.task, &k.branch_id).is_some())
            });
            ctl.hard_pin_claims
                .retain(|(w, _), (ep, _, exp)| w != worker || (ep == &caps.epoch && *exp > now));
        }

        let (snapshot, targets, worker_hard_cap, mut active_hard_tokens, mut demotes_in_flight) = {
            let Some(ctl) = self.policy.as_ref() else {
                return;
            };
            let mut snaps = Vec::new();
            for (key, b) in &ctl.branches {
                if b.worker_url == worker {
                    if let Some(s) = self.index.branch_snapshot(&key.task, &key.branch_id) {
                        snaps.push((key, b, s));
                    }
                }
            }
            if snaps.is_empty() {
                return;
            }

            let views: Vec<BranchPrefixView<'_, BranchKey>> = snaps
                .iter()
                .map(|(key, b, s)| {
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    s.compatibility.hash(&mut h);
                    BranchPrefixView {
                        key: (*key).clone(),
                        compatibility_hash: h.finish(),
                        page_size: s.compatibility.page_size as usize,
                        tokens: s.tokens,
                        in_host: b.host_tokens > 0,
                        locked_or_gpu: matches!(b.lifecycle, Lifecycle::ActiveRequest)
                            || b.demote_blocked(now),
                    }
                })
                .collect();
            let page_acc = compute_shared_prefix_accounting(&views);

            let live_cap = ctl.rates.latest_capacity(worker, &caps.epoch);
            let total_cap = live_cap
                .and_then(|c| c.host_capacity_tokens)
                .or(caps.host_capacity_tokens)
                .or(ctl.cfg.fallback_host_capacity_tokens);
            let live_unique_host: u64 = snaps
                .iter()
                .filter(|(_, b, _)| {
                    b.host_tokens > 0
                        && !b.gpu_unpublished(now)
                        && !matches!(b.lifecycle, Lifecycle::Idle)
                })
                .map(|(k, b, _)| page_acc[*k].unique_host_tokens.min(b.host_tokens))
                .sum();
            let cold_missing: u64 = snaps
                .iter()
                .filter(|(_, b, _)| {
                    b.host_tokens == 0 && matches!(b.lifecycle, Lifecycle::ToolWaiting { .. })
                })
                .map(|(k, _, _)| page_acc[*k].missing_from_host_tokens)
                .sum();
            let pressure = total_cap
                .filter(|&c| c > 0)
                .map(|cap| live_unique_host.saturating_add(cold_missing) as f64 / cap as f64);

            let now_ms = ctl.started_at.elapsed().as_millis() as u64;
            let margin_ms = ctl.cfg.lead_margin_ms + self.config.poll_ms;
            let mut sched_tasks = Vec::new();
            let mut targets = BTreeMap::new();
            let mut total_reclaimable = 0u64;
            let mut total_tracked_host = 0u64;
            let mut demotes_in_flight = 0usize;

            for (key, b, s) in &snaps {
                let acc = page_acc[*key];
                let blocked = b.demote_blocked(now);
                if b.host_tokens > 0
                    && !b.gpu_unpublished(now)
                    && !matches!(b.lifecycle, Lifecycle::ActiveRequest)
                {
                    total_tracked_host += acc.unique_host_tokens.min(b.host_tokens);
                }
                let Lifecycle::ToolWaiting {
                    started_at,
                    expected_wait_ms,
                } = b.lifecycle
                else {
                    continue;
                };
                let elapsed_ms = now.saturating_duration_since(started_at).as_millis() as u64;
                let wait_ms = ctl.tools.predict_remaining_ms(
                    b.tool_name.as_deref(),
                    expected_wait_ms,
                    elapsed_ms,
                    pressure,
                );
                let demoting = b
                    .transfer
                    .as_ref()
                    .is_some_and(|x| x.action == "sglang.demote");
                if demoting {
                    demotes_in_flight += 1;
                }
                let excl_potential = acc.exclusive_reclaimable_host_tokens.min(b.host_tokens);
                let excl_reclaim = if b.host_tokens > 0 && !blocked && b.transfer.is_none() {
                    excl_potential
                } else {
                    0
                };
                if b.host_tokens > 0 && !blocked && (b.transfer.is_none() || demoting) {
                    total_reclaimable += excl_potential;
                }
                let missing = if b.host_tokens > 0 {
                    excl_reclaim
                        .max(acc.missing_from_host_tokens)
                        .max(acc.total_tokens.saturating_sub(b.host_tokens))
                } else {
                    acc.missing_from_host_tokens
                };
                let prefetch_ms = ctl.rates.estimate_prefetch_ms(worker, missing);
                let use_ms = ctl.rates.estimate_use_ms(acc.total_tokens);
                let demote_ms = ctl.rates.estimate_demote_ms(
                    worker,
                    excl_reclaim,
                    b.storage_ready_tokens >= acc.total_tokens,
                );
                let inflight = match &b.transfer {
                    Some(x) if x.action == "sglang.prefetch" => InflightOp::Prefetching {
                        remaining_ms: prefetch_ms
                            .saturating_sub(
                                now.saturating_duration_since(x.started_at).as_millis() as u64
                            )
                            .max(10),
                        staging_tokens: x.missing_tokens.max(1),
                    },
                    Some(x) if x.action == "sglang.demote" => InflightOp::Demoting {
                        remaining_ms: demote_ms
                            .saturating_sub(
                                now.saturating_duration_since(x.started_at).as_millis() as u64
                            )
                            .max(10),
                        reclaiming_tokens: excl_potential.max(1),
                    },
                    _ => InflightOp::None,
                };

                targets.insert(
                    (*key).clone(),
                    (
                        s.tokens.len() as u64,
                        missing,
                        wait_ms <= prefetch_ms + margin_ms + CLAIM_REFRESH_LEAD_MS,
                    ),
                );
                sched_tasks.push(SchedTask {
                    key: (*key).clone(),
                    total_tokens: acc.total_tokens,
                    missing_tokens_if_storage: missing,
                    residency: BranchResidency {
                        gpu_resident_or_blocked: blocked,
                        host_tokens: b.host_tokens,
                        exclusive_reclaimable_tokens: excl_reclaim,
                        storage_ready_tokens: b.storage_ready_tokens,
                    },
                    inflight,
                    wait_ms,
                    prefetch_ms,
                    use_ms,
                    demote_ms,
                });
            }
            if sched_tasks.is_empty() {
                return;
            }

            let non_reclaimable = total_tracked_host.saturating_sub(total_reclaimable);
            let credit = ctl.reclaimed_credit.get(worker).copied().unwrap_or(0);
            let avail_headroom = live_cap
                .and_then(|c| c.host_available_tokens)
                .map(|free| free.saturating_add(credit));
            let lazy_eviction = avail_headroom.is_some_and(|avail| avail > ctl.cfg.reserve_tokens);
            let schedulable_tokens = if let Some(avail) = avail_headroom {
                let raw = avail + total_reclaimable;
                let bounded = match total_cap {
                    Some(cap) if avail <= ctl.cfg.reserve_tokens => {
                        raw.min(cap.saturating_sub(non_reclaimable))
                    }
                    _ => raw,
                };
                Some(bounded.saturating_sub(ctl.cfg.reserve_tokens))
            } else {
                total_cap.map(|cap| {
                    cap.saturating_sub(non_reclaimable)
                        .saturating_sub(ctl.cfg.reserve_tokens)
                })
            };

            let max_hard_pin_tokens = total_cap.map_or(ctl.cfg.max_hard_pin_tokens, |cap| {
                ctl.cfg.max_hard_pin_tokens.min(cap / 4)
            });
            let reserved_hard: u64 = ctl
                .hard_pin_claims
                .iter()
                .filter(|((w, _), _)| w == worker)
                .map(|(_, (_, tok, _))| *tok)
                .sum();
            let active_hard = reserved_hard.max(live_cap.map_or(0, |c| c.protected_tokens));

            (
                PoolSnapshot {
                    now_ms,
                    schedulable_tokens,
                    max_hard_pin_tokens,
                    storage_read_concurrency: ctl.cfg.storage_read_concurrency,
                    lead_margin_ms: margin_ms,
                    lazy_eviction,
                    tasks: sched_tasks,
                },
                targets,
                max_hard_pin_tokens,
                active_hard,
                demotes_in_flight,
            )
        };

        let plan = plan_marginal_retention(&snapshot);
        for (key, directive) in plan.directives {
            let Some((total_tokens, missing, near_resume)) = targets.get(&key).copied() else {
                continue;
            };
            match directive {
                TaskDirective::KeepInflight => {}
                TaskDirective::Pin {
                    mut ttl_ms,
                    priority,
                    ..
                } => {
                    let mut refresh_pin = None;
                    let mut already_hard = false;
                    if let Some(ctl) = self.policy.as_mut() {
                        if let Some(b) = ctl.branches.get_mut(&key) {
                            b.deferred_prefetch = None;
                            if let Some(pin) = b.pin.as_mut() {
                                already_hard = pin.had_ttl
                                    && ctl
                                        .hard_pin_claims
                                        .contains_key(&(worker.into(), pin.claim_id.clone()));
                                if near_resume
                                    && !pin.had_ttl
                                    && !pin.releasing
                                    && !pin.checked_before_resume
                                {
                                    pin.checked_before_resume = true;
                                    refresh_pin = Some(pin.intent_id.clone());
                                }
                            }
                        }
                    }
                    if ttl_ms.is_some() && !already_hard {
                        if active_hard_tokens.saturating_add(total_tokens) <= worker_hard_cap {
                            active_hard_tokens += total_tokens;
                        } else {
                            ttl_ms = None;
                        }
                    }
                    if let Some(pin_id) = refresh_pin {
                        if let Some(intent) = self.intents.get_mut(&pin_id) {
                            for job in &mut intent.jobs {
                                job.request_claim_refresh();
                            }
                        }
                    }
                    self.apply_policy_pin(
                        &key,
                        worker,
                        &caps.epoch,
                        total_tokens,
                        ttl_ms,
                        priority,
                    );
                }
                TaskDirective::Demote { .. } => {
                    let wait_release = self.release_branch_pin(&key);
                    if !wait_release && demotes_in_flight == 0 {
                        if let Some((prefix, _)) = self.branch_prefix(&key) {
                            if self
                                .submit_policy_transfer(&key, worker, "sglang.demote", &prefix, 0)
                                .is_ok()
                            {
                                demotes_in_flight += 1;
                            }
                        }
                    }
                }
                TaskDirective::UnpinAndPrefetch { delay_ms, .. } => {
                    self.release_branch_pin(&key);
                    let needs_jit = self
                        .policy
                        .as_ref()
                        .and_then(|c| c.branches.get(&key))
                        .is_some_and(|b| !b.jit_prefetched && b.transfer.is_none());
                    if needs_jit {
                        if let Some((prefix, branch_rev)) = self.branch_prefix(&key) {
                            if delay_ms == 0 {
                                let _ = self.submit_policy_transfer(
                                    &key,
                                    worker,
                                    "sglang.prefetch",
                                    &prefix,
                                    missing,
                                );
                            } else {
                                self.arm_deferred_prefetch(
                                    &key,
                                    delay_ms,
                                    prefix,
                                    worker,
                                    branch_rev,
                                    &caps.epoch,
                                );
                            }
                        }
                    }
                }
                TaskDirective::PrefetchNow { .. } => {
                    if let Some(b) = self.policy.as_mut().and_then(|c| c.branches.get_mut(&key)) {
                        b.deferred_prefetch = None;
                    }
                    if let Some((prefix, _)) = self.branch_prefix(&key) {
                        let _ = self.submit_policy_transfer(
                            &key,
                            worker,
                            "sglang.prefetch",
                            &prefix,
                            missing,
                        );
                    }
                }
                TaskDirective::PrefetchAfter { delay_ms, .. } => {
                    if let Some((prefix, branch_rev)) = self.branch_prefix(&key) {
                        self.arm_deferred_prefetch(
                            &key,
                            delay_ms,
                            prefix,
                            worker,
                            branch_rev,
                            &caps.epoch,
                        );
                    }
                }
            }
        }
    }

    fn branch_prefix(&self, key: &BranchKey) -> Option<(PrefixTarget, u64)> {
        let s = self.index.branch_snapshot(&key.task, &key.branch_id)?;
        Some((
            PrefixTarget {
                kind: "prefix".into(),
                compatibility: s.compatibility.clone(),
                start_token: 0,
                end_token: s.tokens.len() as u64,
                token_ids: Some(s.tokens.to_vec()),
            },
            s.branch_revision,
        ))
    }

    fn release_branch_pin(&mut self, key: &BranchKey) -> bool {
        let mut wait_release = false;
        let mut cancel_id = None;
        if let Some(b) = self.policy.as_mut().and_then(|c| c.branches.get_mut(key)) {
            b.deferred_prefetch = None;
            if let Some(pin) = &mut b.pin {
                cancel_id = Some(pin.intent_id.clone());
                if pin.had_ttl {
                    pin.releasing = true;
                    wait_release = true;
                } else {
                    b.pin = None;
                }
            }
        }
        if let Some(id) = cancel_id {
            self.cancel_intents(&[id]);
        }
        wait_release
    }

    fn arm_deferred_prefetch(
        &mut self,
        key: &BranchKey,
        delay_ms: u64,
        prefix: PrefixTarget,
        worker: &str,
        branch_revision: u64,
        engine_epoch: &str,
    ) {
        if let Some(b) = self.policy.as_mut().and_then(|c| c.branches.get_mut(key)) {
            b.deferred_prefetch = Some(DeferredPrefetch {
                due_at: Instant::now() + Duration::from_millis(delay_ms),
                prefix,
                worker_url: worker.into(),
                branch_revision,
                engine_epoch: engine_epoch.into(),
            });
        }
    }

    fn apply_policy_pin(
        &mut self,
        key: &BranchKey,
        worker: &str,
        epoch: &str,
        total_tokens: u64,
        ttl_ms: Option<u64>,
        priority: i32,
    ) {
        let Some(caps) = self.caps(worker) else {
            return;
        };
        let supports_pin = caps.public["actions"]["sglang.pin"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == ACTION_VERSION));
        let supports_prio = caps.public["pin_protections"].as_array().is_some_and(|ps| {
            ps.iter()
                .any(|p| p["tier"] == "host" && p["condition"] == "eviction_priority")
        });
        if !supports_pin || (ttl_ms.is_none() && !supports_prio) {
            return;
        }

        let want_ttl = ttl_ms.is_some();
        let Some(branch) = self.policy.as_ref().and_then(|c| c.branches.get(key)) else {
            return;
        };
        if branch.pin_blocked(Instant::now()) {
            return;
        }
        let existing = branch.pin.clone();

        let (mode, claim_id, revision) = if let Some(pin) = existing {
            let upgrading_ttl = !pin.had_ttl && want_ttl;
            if pin.releasing
                || (!upgrading_ttl && (pin.priority - priority).abs() < PIN_PRIORITY_DEADBAND)
            {
                return;
            }
            let quiescent = self
                .intents
                .get(&pin.intent_id)
                .is_some_and(|i| i.jobs.iter().all(|j| j.quiescent() && !j.done()));
            if !quiescent {
                return;
            }
            ("renew", pin.claim_id, pin.revision + 1)
        } else {
            let ctl = self.policy.as_mut().unwrap();
            ctl.intent_seq += 1;
            ("acquire", format!("pkeep-{}", ctl.intent_seq), 1)
        };

        let intent_id = self.next_policy_id(&key.task, "pin");
        let mut cmd = json!({
            "action": "sglang.pin",
            "worker_url": worker,
            "location": {"tier": "host"},
            "mode": mode,
            "claim_id": claim_id,
            "revision": revision,
            "target": {"kind": "branch", "branch_id": key.branch_id},
        });
        if supports_prio {
            cmd["priority"] = json!(priority);
        }
        if let Some(ms) = ttl_ms {
            cmd["ttl_seconds"] = json!((ms as f64 / 1000.0).max(0.05));
        }
        if self.submit_internal(&cmd, &intent_id, None, true).is_ok() {
            if let Some(ctl) = self.policy.as_mut() {
                if let Some(ms) = ttl_ms {
                    let hold = Duration::from_millis(ms.max(50) + HARD_PIN_RELEASE_GRACE_MS);
                    ctl.hard_pin_claims.insert(
                        (worker.into(), claim_id.clone()),
                        (epoch.into(), total_tokens, Instant::now() + hold),
                    );
                }
                if let Some(b) = ctl.branches.get_mut(key) {
                    if b.engine_epoch == epoch {
                        b.pin = Some(PinHandle {
                            intent_id,
                            claim_id,
                            revision,
                            priority,
                            had_ttl: want_ttl,
                            releasing: false,
                            checked_before_resume: false,
                        });
                    }
                }
            }
        }
    }

    fn submit_policy_transfer(
        &mut self,
        key: &BranchKey,
        worker: &str,
        action: &str,
        prefix: &PrefixTarget,
        missing_tokens: u64,
    ) -> Result<(), String> {
        let (source, destination) = if action == "sglang.demote" {
            ("host", "storage")
        } else {
            ("storage", "host")
        };
        let intent_id = self.next_policy_id(&key.task, action);
        let cmd = json!({
            "action": action,
            "worker_url": worker,
            "source": {"tier": source},
            "destination": {"tier": destination},
            "allow_partial": action == "sglang.prefetch",
            "target": prefix,
        });
        self.submit_internal(&cmd, &intent_id, None, true)?;
        if let Some(b) = self.policy.as_mut().and_then(|c| c.branches.get_mut(key)) {
            b.transfer = Some(TransferHandle {
                intent_id,
                action: action.into(),
                started_at: Instant::now(),
                requested_tokens: prefix.end_token,
                missing_tokens,
            });
        }
        Ok(())
    }

    pub(super) fn cancel_intents(&mut self, ids: &[IntentId]) {
        for id in ids {
            if let Some(intent) = self.intents.get_mut(id) {
                Self::cancel(intent);
            }
        }
    }

    fn next_policy_id(&mut self, task: &SessionIdentity, tag: &str) -> IntentId {
        let ctl = self.policy.as_mut().unwrap();
        ctl.intent_seq += 1;
        IntentId {
            task: task.clone(),
            id: format!("policy-{tag}-{}", ctl.intent_seq),
        }
    }
}
