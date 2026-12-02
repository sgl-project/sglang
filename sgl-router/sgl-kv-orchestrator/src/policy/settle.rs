//! Receipt settlement for policy-managed PIN, DEMOTE, and PREFETCH jobs.
use super::{is_host_unpublished, HostAccess, HOST_UNPUBLISHED_BACKOFF};
use crate::runtime::{Actor, IntentId};
use serde_json::Value;
use std::time::Instant;

fn sum_scope_tokens(arr: &[Value]) -> u64 {
    let mut spans: Vec<(u64, u64)> = arr
        .iter()
        .filter_map(|item| {
            let cov = item.get("coverage").unwrap_or(item);
            let s = cov["start_token"].as_u64()?;
            let e = cov["end_token"].as_u64()?;
            (e > s).then_some((s, e))
        })
        .collect();
    spans.sort_unstable();
    let mut iter = spans.into_iter();
    let Some((mut cur_s, mut cur_e)) = iter.next() else {
        return 0;
    };
    let mut total = 0u64;
    for (s, e) in iter {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            total += cur_e - cur_s;
            cur_s = s;
            cur_e = e;
        }
    }
    total + (cur_e - cur_s)
}

fn scope_tokens_or(pub_res: &Value, field: &str, fallback: bool, requested: u64) -> u64 {
    if let Some(arr) = pub_res[field].as_array() {
        sum_scope_tokens(arr)
    } else if fallback {
        requested
    } else {
        0
    }
}

impl Actor {
    pub(crate) fn policy_on_job_updated(&mut self, intent_id: &IntentId) {
        if self.policy.is_none() {
            return;
        }
        let Some(job) = self.intents.get(intent_id).and_then(|i| i.jobs.first()) else {
            return;
        };
        // Wait for Engine quiescence before mutating tracked residency.
        if !job.done() && !job.quiescent() {
            return;
        }
        let is_done = job.done();
        let is_quiescent = job.quiescent();
        let owner_lost = job.owner_lost;
        let url = job.url.clone();
        let epoch = job.caps.epoch.clone();
        let claim_id = job.claim_id().map(str::to_owned);
        let receipt = job.receipt().clone();
        let claim = job.claim.as_ref().clone();

        let mut reconcile = false;
        let mut poll_cap = false;
        let mut drop_dead_pins = Vec::new();
        if let Some(ctl) = self.policy.as_mut() {
            let status = receipt["update"]["status"].as_str().unwrap_or("");
            let reason = receipt["update"]["reason"].as_str().unwrap_or("");
            let claim_state = claim["state"].as_str().unwrap_or("");
            let claim_inactive = claim.get("active").and_then(Value::as_bool) == Some(false);
            let pin_dead = status == "missing"
                || matches!(status, "rejected" | "failed" | "deferred" | "unsupported")
                || matches!(claim_state, "invalidated" | "expired" | "released")
                || claim_inactive;
            if let Some(cid) = claim_id {
                if is_done || owner_lost || (is_quiescent && pin_dead) {
                    ctl.hard_pin_claims.remove(&(url.clone(), cid));
                }
            }
            let pub_res = &receipt["public_result"];
            let host_unpublished = status == "missing" && is_host_unpublished(reason);

            for b in ctl.branches.values_mut() {
                if b.pin.as_ref().is_some_and(|p| &p.intent_id == intent_id) {
                    let releasing = b.pin.as_ref().is_some_and(|p| p.releasing);
                    if is_done || owner_lost {
                        b.pin = None;
                        reconcile |= releasing;
                    } else if is_quiescent && !releasing {
                        if host_unpublished
                            && !matches!(claim_state, "invalidated" | "expired")
                            && !claim_inactive
                        {
                            if let Some(pin) = b.pin.take() {
                                drop_dead_pins.push(pin.intent_id);
                            }
                            b.access = HostAccess::GpuUnpublished(
                                Instant::now() + HOST_UNPUBLISHED_BACKOFF,
                            );
                        } else if status == "missing"
                            || matches!(claim_state, "invalidated" | "expired")
                            || claim_inactive
                        {
                            if let Some(pin) = b.pin.take() {
                                drop_dead_pins.push(pin.intent_id);
                            }
                            b.host_tokens = 0;
                            b.access = HostAccess::Normal;
                            reconcile = true;
                            poll_cap = true;
                        } else if matches!(
                            status,
                            "rejected" | "failed" | "deferred" | "unsupported"
                        ) {
                            if let Some(pin) = b.pin.take() {
                                drop_dead_pins.push(pin.intent_id);
                            }
                            b.access = HostAccess::PinSuppressed;
                        }
                    }
                }
                if !is_done && !owner_lost {
                    continue;
                }
                if b.transfer
                    .as_ref()
                    .is_none_or(|x| &x.intent_id != intent_id)
                {
                    continue;
                }
                let xfer = b.transfer.take().unwrap();
                reconcile = true;
                poll_cap = true;
                if owner_lost {
                    b.host_tokens = 0;
                    continue;
                }

                if xfer.action == "sglang.demote" {
                    if host_unpublished {
                        b.access =
                            HostAccess::GpuUnpublished(Instant::now() + HOST_UNPUBLISHED_BACKOFF);
                        continue;
                    }
                    let explicit = pub_res.get("reclaimed_scope").is_some()
                        || pub_res.get("blocked_scope").is_some()
                        || pub_res.get("missing_scope").is_some();
                    let reclaimed = scope_tokens_or(
                        pub_res,
                        "reclaimed_scope",
                        !explicit && status == "completed",
                        xfer.requested_tokens,
                    );
                    let missing = scope_tokens_or(
                        pub_res,
                        "missing_scope",
                        status == "missing",
                        xfer.requested_tokens,
                    );
                    let preserved = scope_tokens_or(
                        pub_res,
                        "preserved_scope",
                        matches!(status, "completed" | "partial"),
                        xfer.requested_tokens,
                    );
                    b.storage_ready_tokens = b.storage_ready_tokens.max(preserved);
                    b.host_tokens = b
                        .host_tokens
                        .saturating_sub(reclaimed.saturating_add(missing));
                    if reclaimed > 0 {
                        *ctl.reclaimed_credit.entry(url.clone()).or_insert(0) += reclaimed;
                    }
                    let blocked = pub_res["blocked_scope"]
                        .as_array()
                        .is_some_and(|a| !a.is_empty());
                    if reclaimed.saturating_add(missing) < xfer.requested_tokens
                        || blocked
                        || matches!(status, "deferred" | "partial" | "failed" | "rejected")
                    {
                        b.access = HostAccess::DemoteBlocked;
                    }
                } else if xfer.action == "sglang.prefetch" {
                    b.jit_prefetched = true;
                    let ready = scope_tokens_or(
                        pub_res,
                        "ready_scope",
                        status == "completed",
                        xfer.requested_tokens,
                    );
                    if ready > 0 {
                        let newly_loaded =
                            ready.saturating_sub(b.host_tokens).min(xfer.missing_tokens);
                        ctl.rates.observe_job_load(
                            &url,
                            &epoch,
                            newly_loaded,
                            xfer.started_at.elapsed().as_millis() as u64,
                        );
                        b.host_tokens = b.host_tokens.max(ready);
                        b.storage_ready_tokens = b.storage_ready_tokens.max(ready);
                        b.access = HostAccess::Normal;
                    }
                }
            }
        }
        for id in drop_dead_pins {
            if self.intents.get(&id).is_some_and(|i| i.policy_managed) {
                self.intents.remove(&id);
            }
        }
        if poll_cap {
            self.maybe_poll_capacity(&url);
        }
        if reconcile {
            self.reconcile_worker_policy(&url);
        }
    }
}
