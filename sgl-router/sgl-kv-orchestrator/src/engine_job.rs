//! One Engine action and, for a cancelled PIN, its release action.
use crate::{
    client::{Capabilities, EngineClient},
    protocol::{ACTION_VERSION, MAX_INTEGER, PROTOCOL_VERSION},
};
use serde_json::{json, Value};
use std::{sync::Arc, time::Instant};

#[derive(Clone)]
pub(crate) struct Job {
    pub id: String,
    pub url: String,
    pub caps: Capabilities,
    pub action: String,
    pub payload: Arc<Value>,
    pub deadline: Instant,
    pub last_polled: Option<Instant>,
    pub cancel_requested: bool,
    pub owner_lost: bool,
    pub last_error: Option<String>,
    pub claim: Arc<Value>,
    pub released_revision: Option<u64>,
    pub(super) receipt: Arc<Value>,
    attempted: bool,
    cancel_sent: bool,
    claim_observed: bool,
    stopped: bool,
    release: Option<(String, Arc<Value>)>,
    release_attempt: u64,
}

impl Job {
    pub fn new(
        id: String,
        url: String,
        caps: Capabilities,
        action: String,
        payload: Value,
        deadline: Instant,
    ) -> Self {
        Self {
            id,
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
            attempted: false,
            cancel_sent: false,
            claim_observed: false,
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

    fn terminal(&self) -> bool {
        self.submitted()
            && self.receipt["update"]["quiescent"] == true
            && matches!(
                self.receipt["update"]["status"].as_str(),
                Some(
                    "completed"
                        | "partial"
                        | "deferred"
                        | "missing"
                        | "unsupported"
                        | "rejected"
                        | "failed"
                        | "cancelled"
                        | "unconsumed"
                )
            )
    }

    pub fn done(&self) -> bool {
        self.owner_lost
            || self.stopped
            || self.released_revision.is_some()
            || (self.claim_id().is_none() && self.terminal())
            || (self.payload["mode"] == "release"
                && self.terminal()
                && self.claim_observed
                && !self.cancel_requested)
    }

    pub fn needs_poll(&self) -> bool {
        !self.done() && (self.cancel_requested || !self.terminal() || !self.claim_observed)
    }

    pub fn request_claim_refresh(&mut self) {
        if self.claim_id().is_some() && !self.done() {
            self.claim_observed = false;
        }
    }

    pub fn mark_owner_lost(&mut self) {
        self.owner_lost = true;
        self.last_error = Some("owner_lost".into());
        self.claim = Arc::default();
    }

    pub fn view(&self) -> Value {
        json!({
            "child_id": self.id, "worker_url": self.url, "engine_id": self.caps.engine_id,
            "owner_epoch": self.caps.epoch, "action": self.action, "result": self.receipt.as_ref(),
            "claim": self.claim.as_ref(), "owner_lost": self.owner_lost, "error": self.last_error,
            "quiescent": self.quiescent(), "cancel_requested": self.cancel_requested
        })
    }

    pub fn quiescent(&self) -> bool {
        self.done() || (!self.cancel_requested && self.receipt["update"]["quiescent"] == true)
    }

    pub async fn advance(&mut self, client: &EngineClient, caller: &str) -> Result<(), String> {
        let context = self.caps.context(caller);
        if !self.attempted
            && (self.cancel_requested
                || (self.claim_id().is_none() && Instant::now() >= self.deadline))
        {
            self.stopped = true;
            return Ok(());
        }
        if !self.submitted() {
            return self.submit(client, &context).await;
        }
        if self.cancel_requested && self.release.is_none() && !self.cancel_sent && !self.terminal()
        {
            let command = self.caps.cancel(&context, &self.receipt["ref"]);
            let reply = client.command(&self.url, &command).await?;
            self.cancel_sent = true;
            if reply.get("results").is_some() {
                self.update(&context, &reply)?;
            } else if reply.get("update").is_some() {
                self.update(&context, &json!({"results":[reply]}))?;
            }
            if self.stopped || self.claim_id().is_none() || !self.terminal() {
                return Ok(());
            }
        }

        let Some(claim_id) = self.claim_id().map(str::to_owned) else {
            let command = json!({"kind":"query", "context":context, "message_id":self.message().0});
            let reply = client.command(&self.url, &command).await?;
            return self.update(&context, &reply);
        };
        let included = if self.cancel_requested && self.terminal() {
            None
        } else {
            let command = json!({"kind":"query", "context":context, "message_id":self.message().0, "include_claim_id":claim_id});
            let mut reply = client.command(&self.url, &command).await?;
            self.update(&context, &reply)?;
            if self.stopped {
                return Ok(());
            }
            reply.as_object_mut().and_then(|r| r.remove("claim"))
        };
        let claim = match included {
            Some(claim) => claim,
            None => {
                client
                    .command(
                        &self.url,
                        &json!({"kind":"claim", "context":context, "claim_id":claim_id}),
                    )
                    .await?
            }
        };
        if claim
            .get("owner_epoch")
            .is_some_and(|epoch| epoch != &self.caps.epoch)
        {
            return Err("claim owner epoch mismatch".into());
        }
        self.claim_observed = true;
        self.claim = Arc::new(claim);
        if !self.terminal() || self.released_revision.is_some() {
            return Ok(());
        }
        if (self.claim.is_null()
            || self.claim["active"] == false
            || matches!(
                self.claim["state"].as_str(),
                Some("released" | "expired" | "invalidated")
            ))
            && (self.cancel_requested || self.payload["mode"] == "release")
        {
            self.released_revision = Some(
                self.claim["revision"]
                    .as_u64()
                    .unwrap_or(self.claim_revision()),
            );
            return Ok(());
        }

        if !self.cancel_requested {
            return Ok(());
        }

        let revision = self.claim["revision"]
            .as_u64()
            .filter(|r| *r < MAX_INTEGER)
            .ok_or("claim revision leaves no room for release")?
            + 1;
        let mut payload = self.payload.as_ref().clone();
        payload["mode"] = json!("release");
        payload["revision"] = json!(revision);
        let fields = payload.as_object_mut().expect("PIN payload");
        for key in ["ttl_seconds", "priority", "required_protection"] {
            fields.remove(key);
        }
        self.release_attempt += 1;
        self.release = Some((
            format!("{}-release-{}", self.id, self.release_attempt),
            Arc::new(payload),
        ));
        self.submit(client, &context).await
    }

    async fn submit(&mut self, client: &EngineClient, context: &Value) -> Result<(), String> {
        self.attempted = true;
        let (id, payload) = self.message();
        let command = json!({"kind":"submit", "context":context, "envelope":{
            "protocol_version":PROTOCOL_VERSION, "message_id":id, "actions":[{
                "action_id":"transfer", "action_type":self.action,
                "action_version":ACTION_VERSION, "payload":payload
            }]
        }});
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
        let release = (self.message().1["mode"] == "release")
            .then(|| self.message().1["revision"].as_u64())
            .flatten();
        self.receipt = Arc::new(result.clone());
        if let Some(revision) = release.filter(|_| {
            self.terminal()
                && self.receipt["update"]["status"] == "completed"
                && self.receipt["update"]["completed_steps"]
                    .as_array()
                    .is_some_and(|steps| steps.iter().any(|step| step == "protection_released"))
        }) {
            self.released_revision = Some(revision);
            self.claim = Arc::new(self.receipt["public_result"]["claim"].clone());
        } else if self.claim_id().is_some()
            && self.message().1["mode"] != "release"
            && self.claim.is_null()
            && reply["claim"].is_null()
            && self.terminal()
            && matches!(
                (
                    self.receipt["update"]["status"].as_str(),
                    self.receipt["update"]["code"].as_str()
                ),
                (Some("deferred" | "missing" | "unsupported"), _)
                    | (Some("rejected"), Some("capacity" | "queue_pressure"))
            )
        {
            self.stopped = true;
            self.claim_observed = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferred_pin_finishes_without_a_claim_lookup() {
        let caps = crate::client::tests::caps(json!({}));
        let context = caps.context("router");
        let mut job = Job::new(
            "pin".into(),
            "a".into(),
            caps,
            "sglang.pin".into(),
            json!({"mode":"acquire","claim_id":"c","revision":1}),
            Instant::now(),
        );
        let reply = json!({"results":[{"ref":{"context":context,"action_id":"transfer",
            "message_id":"pin","operation_id":"op"},"sequence":1,
            "update":{"status":"deferred","code":"queue_pressure","quiescent":true}}]});
        job.update(&context, &reply).unwrap();
        assert!(job.done());
        assert!(!job.needs_poll());
    }
}
