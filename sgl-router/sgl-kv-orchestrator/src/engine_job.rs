// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! One Engine action and, for a cancelled PIN, its release action.

use crate::{
    client::{Capabilities, Command, EngineClient},
    protocol::{
        tag, Action, ClaimState, OperationStatus, PinMode, ACTION_VERSION, MAX_INTEGER,
        PROTOCOL_VERSION,
    },
};
use serde_json::{json, Value};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Clone)]
pub(crate) struct Job {
    pub id: String,
    pub branch: Option<String>,
    pub url: String,
    pub caps: Capabilities,
    pub action: Action,
    pub payload: Arc<Value>,
    pub deadline: Instant,
    pub last_polled: Option<Instant>,
    pub cancel_requested: bool,
    pub owner_lost: bool,
    pub last_error: Option<String>,
    pub claim: Arc<Value>,
    pub released_revision: Option<u64>,
    pub(super) receipt: Arc<Value>,
    pub(super) status: Option<OperationStatus>,
    attempted: bool,
    cancel_sent: bool,
    observed_claim: Option<ClaimState>,
    refresh_at: Option<Instant>,
    stopped: bool,
    release: Option<(String, Arc<Value>)>,
    release_attempt: u64,
}

impl Job {
    pub fn new(
        id: String,
        url: String,
        caps: Capabilities,
        action: Action,
        payload: Value,
        deadline: Instant,
    ) -> Self {
        Self {
            id,
            branch: None,
            url,
            caps,
            action,
            payload: Arc::new(payload),
            deadline,
            last_polled: None,
            cancel_requested: false,
            owner_lost: false,
            last_error: None,
            claim: Arc::default(),
            released_revision: None,
            receipt: Arc::default(),
            status: None,
            attempted: false,
            cancel_sent: false,
            observed_claim: None,
            refresh_at: None,
            stopped: false,
            release: None,
            release_attempt: 0,
        }
    }

    pub fn claim_id(&self) -> Option<&str> {
        self.payload["claim_id"].as_str()
    }

    pub fn claim_revision(&self) -> u64 {
        self.payload["revision"].as_u64().unwrap_or(0)
    }

    pub fn matches_claim(&self, other: &Self) -> bool {
        self.claim_id().is_some()
            && self.claim_id() == other.claim_id()
            && self.url == other.url
            && self.caps.epoch == other.caps.epoch
    }

    fn message(&self) -> (&str, &Value) {
        self.release
            .as_ref()
            .map_or((&self.id, &self.payload), |(id, p)| (id, p))
    }

    fn submitted(&self) -> bool {
        self.receipt["ref"]["message_id"] == self.message().0
    }

    // Keep the raw receipt for the caller, but decode the status only on updates.
    pub(super) fn set_receipt(&mut self, receipt: Value) {
        self.status = tag(&receipt["update"]["status"]);
        self.receipt = Arc::new(receipt);
    }

    fn terminal(&self) -> bool {
        self.submitted()
            && self.receipt["update"]["quiescent"] == true
            && self.status.is_some_and(OperationStatus::is_terminal)
    }

    pub fn done(&self) -> bool {
        self.owner_lost
            || self.stopped
            || self.released_revision.is_some()
            || (self.claim_id().is_none() && self.terminal())
            || (self.observed_claim.is_some() && self.claim["active"] == false)
            || (tag(&self.payload["mode"]) == Some(PinMode::Release)
                && self.terminal()
                && self.observed_claim.is_some()
                && !self.cancel_requested)
    }

    pub fn needs_poll(&self) -> bool {
        !self.done()
            && (self.cancel_requested
                || !self.terminal()
                || self.observed_claim.is_none()
                || self.refresh_at.is_some_and(|at| Instant::now() >= at))
    }

    // The Engine fences release by revision. Recheck after a conflict,
    // an explicit refresh request, or expiry of the observed lease.
    fn can_release_observed_claim(&self) -> bool {
        self.cancel_requested
            && self.release_attempt == 0
            && self.observed_claim == Some(ClaimState::Active)
            && self.terminal()
            && self.claim["owner_epoch"] == self.caps.epoch
            && self.claim["claim_id"].as_str() == self.claim_id()
            && self.claim["revision"].as_u64() == Some(self.claim_revision())
            && self.refresh_at.is_some_and(|at| at > Instant::now())
    }

    pub fn request_claim_refresh(&mut self) {
        if self.claim_id().is_some() && !self.done() {
            self.observed_claim = None;
        }
    }

    pub fn mark_owner_lost(&mut self) {
        self.owner_lost = true;
        self.last_error = Some("owner_lost".into());
        self.claim = Arc::default();
    }

    pub fn view(&self) -> Value {
        json!({
            "child_id": self.id,
            "worker_url": self.url,
            "engine_id": self.caps.engine_id,
            "owner_epoch": self.caps.epoch,
            "action": self.action,
            "result": self.receipt.as_ref(),
            "claim": self.claim.as_ref(),
            "owner_lost": self.owner_lost,
            "error": self.last_error,
            "quiescent": self.quiescent(),
            "cancel_requested": self.cancel_requested,
        })
    }

    pub fn quiescent(&self) -> bool {
        self.done() || (!self.cancel_requested && self.receipt["update"]["quiescent"] == true)
    }

    pub async fn advance(&mut self, client: &EngineClient, caller: &str) -> Result<(), String> {
        let context = self.caps.context(caller);
        if !self.attempted {
            if self.cancel_requested || Instant::now() >= self.deadline {
                self.stopped = true;
                return Ok(());
            }
            return self.submit(client, &context).await;
        }
        // A lost response must not create another operation after replay expiry.
        if self.submitted()
            && self.cancel_requested
            && self.release.is_none()
            && !self.cancel_sent
            && !self.terminal()
        {
            self.cancel_transfer(client, &context).await?;
            if self.stopped || self.claim_id().is_none() || !self.terminal() {
                return Ok(());
            }
        }

        if !self.terminal() {
            let query = Command::Query {
                context: &context,
                message_id: self.message().0,
            };
            let reply = client.command(&self.url, &query).await?;
            if !reply.is_null() {
                return self.update(&context, &reply);
            }
            if self.claim_id().is_none() {
                self.stopped = true;
                return Err("operation expired".into());
            }
        }
        self.reconcile_claim(client, &context).await
    }

    async fn cancel_transfer(
        &mut self,
        client: &EngineClient,
        context: &Value,
    ) -> Result<(), String> {
        let command = Command::Cancel {
            r#ref: &self.receipt["ref"],
        };
        let reply = client.command(&self.url, &command).await?;
        self.cancel_sent = true;
        if reply.get("results").is_some() {
            self.update(context, &reply)?;
        } else if reply.get("update").is_some() {
            self.update(context, &json!({"results": [reply]}))?;
        }
        Ok(())
    }

    async fn reconcile_claim(
        &mut self,
        client: &EngineClient,
        context: &Value,
    ) -> Result<(), String> {
        let Some(claim_id) = self.claim_id() else {
            return Ok(());
        };
        if !self.can_release_observed_claim() {
            let command = Command::Claim { context, claim_id };
            let claim = client.command(&self.url, &command).await?;
            self.observe_claim(claim)?;
        }
        if self.done() || !self.cancel_requested {
            return Ok(());
        }
        if self.claim["revision"]
            .as_u64()
            .is_some_and(|v| v > self.claim_revision())
        {
            self.stopped = true;
            return Ok(());
        }

        let revision = self.claim["revision"]
            .as_u64()
            .filter(|r| *r < MAX_INTEGER)
            .ok_or("claim revision leaves no room for release")?
            + 1;
        let mut payload = json!({
            "mode": PinMode::Release,
            "revision": revision,
            "claim_id": self.claim_id(),
            "location": self.payload["location"],
        });
        if self.caps.public["hash_only_execution"] != true {
            payload["target"] = self.payload["target"].clone();
        }
        self.release_attempt += 1;
        self.release = Some((
            format!("{}-release-{}", self.id, self.release_attempt),
            Arc::new(payload),
        ));
        self.submit(client, context).await
    }

    fn observe_claim(&mut self, claim: Value) -> Result<(), String> {
        if claim
            .get("owner_epoch")
            .is_some_and(|epoch| epoch != &self.caps.epoch)
            || claim
                .get("claim_id")
                .is_some_and(|id| id.as_str() != self.claim_id())
        {
            return Err("claim identity mismatch".into());
        }
        let state = tag(&claim["state"]).unwrap_or(ClaimState::Unknown);
        self.observed_claim = Some(state);
        self.refresh_at = claim["remaining_ttl"]
            .as_f64()
            .and_then(|ttl| Duration::try_from_secs_f64(ttl).ok())
            .and_then(|delay| Instant::now().checked_add(delay));
        if claim.is_null()
            || claim["active"] == false
            || matches!(
                state,
                ClaimState::Released | ClaimState::Expired | ClaimState::Invalidated
            )
        {
            self.released_revision =
                Some(claim["revision"].as_u64().unwrap_or(self.claim_revision()));
        }
        self.claim = Arc::new(claim);
        Ok(())
    }

    async fn submit(&mut self, client: &EngineClient, context: &Value) -> Result<(), String> {
        self.attempted = true;
        let (id, payload) = self.message();
        let command = Command::Submit {
            context,
            envelope: json!({
                "protocol_version": PROTOCOL_VERSION,
                "message_id": id,
                "actions": [{
                    "action_id": "transfer",
                    "action_type": self.action,
                    "action_version": ACTION_VERSION,
                    "payload": payload,
                }],
            }),
        };
        let reply = client.command(&self.url, &command).await?;
        self.update(context, &reply)
    }

    fn update(&mut self, context: &Value, reply: &Value) -> Result<(), String> {
        let result = &reply["results"][0];
        let reference = &result["ref"];
        if reference["message_id"] != self.message().0
            || reference["action_id"] != "transfer"
            || reference["operation_id"].as_str().is_none()
            || [
                "engine_id",
                "engine_epoch",
                "namespace",
                "caller_id",
                "binding_id",
            ]
            .iter()
            .any(|key| reference["context"][*key] != context[*key])
        {
            return Err("operation identity mismatch".into());
        }
        let sequence = result["sequence"]
            .as_u64()
            .ok_or("operation sequence absent")?;
        if self.submitted() && sequence < self.receipt["sequence"].as_u64().unwrap_or(0) {
            return Err("stale operation result".into());
        }
        self.set_receipt(result.clone());
        if self.claim_id().is_none() || !self.terminal() {
            return Ok(());
        }
        if self.status != Some(OperationStatus::Completed) {
            // A failed renewal does not release the original lease.
            self.stopped = self.release.is_none();
            if !self.stopped {
                self.release = None;
            }
            return Ok(());
        }
        let claim = &result["public_result"]["claim"];
        if !claim.is_null() {
            self.observe_claim(claim.clone())?;
        } else if tag(&self.message().1["mode"]) == Some(PinMode::Release) {
            self.released_revision = self.message().1["revision"].as_u64();
        } else if reply["claim"].is_object() {
            self.observe_claim(reply["claim"].clone())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expire_and_release_older_engine_receipts() {
        let caps = crate::client::tests::caps(json!({}));
        let ctx = caps.context("router");
        let mut job = Job::new(
            "pin".into(),
            "a".into(),
            caps,
            Action::Pin,
            json!({"mode": "release", "revision": 2, "claim_id": "c"}),
            Instant::now(),
        );
        let reply = json!({
            "results": [{
                "ref": {
                    "context": ctx,
                    "action_id": "transfer",
                    "message_id": "pin",
                    "operation_id": "op",
                },
                "sequence": 1,
                "update": {"status": "completed", "quiescent": true, "completed_steps": []},
                "public_result": {"claim": {"state": "released", "claim_id": "c", "revision": 2}},
            }],
        });
        job.update(&ctx, &reply).unwrap();
        assert_eq!(job.released_revision, Some(2));
        job.released_revision = None;
        job.payload = json!({"mode": "acquire", "claim_id": "c", "revision": 1}).into();
        job.cancel_requested = true;
        let claim = json!({
            "state": "active",
            "owner_epoch": "1",
            "claim_id": "c",
            "revision": 1,
            "remaining_ttl": 10.0,
        });
        job.observe_claim(claim.clone()).unwrap();
        assert!(job.can_release_observed_claim());
        job.request_claim_refresh();
        assert!(!job.can_release_observed_claim());
        job.observe_claim(claim).unwrap();
        job.release_attempt = 1;
        assert!(!job.can_release_observed_claim());
        job.cancel_requested = false;
        job.observe_claim(json!({"active": true, "remaining_ttl": 0.0}))
            .unwrap();
        assert!(job.needs_poll());
        job.observe_claim(json!({"state": "expired", "revision": 1}))
            .unwrap();
        assert!(job.done());
    }

    #[test]
    fn deferred_pin_finishes_without_a_claim_lookup() {
        let caps = crate::client::tests::caps(json!({}));
        let context = caps.context("router");
        let mut job = Job::new(
            "pin".into(),
            "a".into(),
            caps,
            Action::Pin,
            json!({"mode": "acquire", "claim_id": "c", "revision": 1}),
            Instant::now(),
        );
        let reply = json!({
            "results": [{
                "ref": {
                    "context": context,
                    "action_id": "transfer",
                    "message_id": "pin",
                    "operation_id": "op",
                },
                "sequence": 1,
                "update": {"status": "deferred", "code": "queue_pressure", "quiescent": true},
            }],
        });
        job.update(&context, &reply).unwrap();
        assert!(job.done());
        assert!(!job.needs_poll());
    }
}
