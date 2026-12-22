//! The scheduler owns the checkpoint and its KV cache. The listener owns
//! the generation pause, including when a caller disconnects mid-transition.

use super::CoreHandle;
use crate::api_server::core::CoreError;
use crate::message::ids::Rid;
use crate::message::io_struct::{CheckpointReqInput, CheckpointReqType, ControlRequest};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum CheckpointState {
    Running,
    Preparing,
    Prepared,
    Restoring,
    Failed,
}

/// Python's CheckpointReqOutput. Only state and message go to the HTTP client.
#[derive(Debug, serde::Deserialize, serde::Serialize)]
pub(crate) struct CheckpointOutcome {
    #[serde(skip_serializing)]
    pub(crate) success: bool,
    pub(crate) message: String,
    pub(crate) state: CheckpointState,
}

impl CheckpointOutcome {
    pub(crate) fn prepare_started(&self) -> bool {
        self.success
            && matches!(
                self.state,
                CheckpointState::Preparing | CheckpointState::Prepared
            )
    }
}

impl CoreHandle {
    pub(crate) async fn checkpoint_state(&self) -> Result<CheckpointOutcome, CoreError> {
        self.checkpoint_call(CheckpointReqType::State).await
    }

    pub(crate) async fn checkpoint_prepare(
        &self,
        mode: &str,
    ) -> Result<CheckpointOutcome, CoreError> {
        if !matches!(mode, "abort" | "retract") {
            return Err(CoreError::InvalidArgument(
                "Checkpoint mode must be abort or retract".into(),
            ));
        }
        let mut active = self.inner.checkpoint_pause.write().await;
        let before = self.checkpoint_state().await?;
        if !before.success || before.state != CheckpointState::Running {
            return Ok(before);
        }
        if self.is_paused() {
            return Ok(CheckpointOutcome {
                success: false,
                message: "Preparing for a checkpoint requires unpaused generation".into(),
                state: before.state,
            });
        }

        // Claim the pause before awaiting the scheduler. If a reply is lost,
        // restore can retry without accidentally clearing a later user pause.
        *active = true;
        self.pause_generation_inner(mode).await?;
        // PREPARE itself rechecks whether this rank can drain after retract.
        let out = self.checkpoint_call(CheckpointReqType::Prepare).await?;
        if !out.success && out.state == CheckpointState::Running {
            self.send_continue_generation(true).await?;
            self.inner.frontend.set_paused(false);
            *active = false;
        }
        Ok(out)
    }

    pub(crate) async fn checkpoint_restore(&self) -> Result<CheckpointOutcome, CoreError> {
        let mut active = self.inner.checkpoint_pause.write().await;
        let out = self.checkpoint_call(CheckpointReqType::Restore).await?;
        if *active && out.success && out.state == CheckpointState::Running {
            self.send_continue_generation(true).await?;
            self.inner.frontend.set_paused(false);
            *active = false;
        }
        Ok(out)
    }

    async fn checkpoint_call(
        &self,
        req_type: CheckpointReqType,
    ) -> Result<CheckpointOutcome, CoreError> {
        // Each DP listener owns a separate pause. A local lock cannot
        // coordinate a prepare and restore arriving on different listeners.
        if self.inner.metadata.deployment_info.dp_size > 1 || !self.inner.peer_endpoints.is_empty()
        {
            return Err(CoreError::InvalidArgument(
                "Process checkpoints require a single DP rank on the Rust server".into(),
            ));
        }
        let reply = self
            .submit_control_req(ControlRequest::CheckpointReqInput(CheckpointReqInput::new(
                Rid::new().to_string(),
                req_type,
            )))
            .await?;
        rmp_serde::from_slice(&reply)
            .map_err(|e| CoreError::InvalidResponse(format!("invalid checkpoint response: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_server::handlers::test_utils::{Harness, accept_intake, answer_local_control};
    use crate::message::request::RequestKind;
    use crate::message::response::ResponseItem;

    async fn reply(h: &Harness, op: u64, success: bool, state: &str) {
        let request = accept_intake(h.intake_rx.recv_async().await.unwrap());
        let RequestKind::Control(control) = &request.kind else {
            panic!("expected checkpoint control request");
        };
        let header = control.encode().unwrap();
        let fields = rmpv::decode::read_value(&mut &header[..]).unwrap();
        assert_eq!(fields[0].as_str(), Some("CheckpointReqInput"));
        assert_eq!(fields[3].as_u64(), Some(op));
        let out = serde_json::json!({"success": success, "state": state, "message": ""});
        request
            .sink
            .try_send(ResponseItem::Control(
                rmp_serde::to_vec_named(&out).unwrap().into(),
            ))
            .unwrap();
    }

    #[tokio::test]
    async fn checkpoint_owns_the_pause_until_restore() {
        let h = Harness::unbounded(8);
        let core = &h.handle;
        let (result, ()) = tokio::join!(core.checkpoint_prepare("abort"), async {
            reply(&h, 1, true, "running").await;
            // Even before PREPARE replies, a continue cannot reopen admission.
            let mut resume = std::pin::pin!(core.continue_generation(true));
            assert!(futures::poll!(&mut resume).is_pending());
            reply(&h, 2, true, "prepared").await;
            assert!(resume.await.is_err());
        });
        assert_eq!(result.unwrap().state, CheckpointState::Prepared);
        assert!(core.is_paused());
        assert!(core.pause_generation("retract").await.is_err());
        assert!(core.resume_memory_occupation(None).await.is_err());

        let (result, ()) = tokio::join!(core.checkpoint_restore(), async {
            reply(&h, 3, true, "running").await;
            answer_local_control(&h.intake_rx, bytes::Bytes::from_static(&[0x80])).await;
        });
        assert!(result.unwrap().success);
        assert!(!core.is_paused());

        // A redelivered restore cannot undo a new user pause.
        core.pause_generation("abort").await.unwrap();
        let (again, ()) = tokio::join!(core.checkpoint_restore(), reply(&h, 3, true, "running"));
        assert!(again.unwrap().success);
        let (refused, ()) = tokio::join!(
            core.checkpoint_prepare("abort"),
            reply(&h, 1, true, "running")
        );
        assert!(!refused.unwrap().success);
        assert!(core.is_paused());
    }

    #[tokio::test]
    async fn refused_prepare_undoes_its_pause() {
        let h = Harness::unbounded(8);
        let (result, ()) = tokio::join!(h.handle.checkpoint_prepare("retract"), async {
            reply(&h, 1, true, "running").await;
            let ack = bytes::Bytes::from_static(&[0x80]);
            answer_local_control(&h.intake_rx, ack.clone()).await;
            reply(&h, 2, false, "running").await;
            answer_local_control(&h.intake_rx, ack).await;
        });
        assert!(!result.unwrap().success);
        assert!(!h.handle.is_paused());
    }
}
