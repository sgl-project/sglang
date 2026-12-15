//! The process checkpoint lifecycle, as Python's `TokenizerControlMixin`
//! runs it: generation pauses before the schedulers release the KV cache, and
//! continues once they bring it back. The schedulers own the state
//! (`scheduler_components/checkpoint_manager.py`); this listener serializes
//! its own prepare and restore calls and merges every DP rank's reply.

use std::sync::atomic::{AtomicBool, Ordering};

use super::handle::CoreHandle;
use crate::api_server::core::CoreError;
use crate::message::ids::Rid;
use crate::message::io_struct::{CheckpointReqInput, CheckpointReqType, ControlRequest};

/// Python's `CheckpointState`. A scheduler serves only while `Running`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum CheckpointState {
    Running,
    Preparing,
    /// Safe to capture.
    Prepared,
    /// Only across ranks, while some restored and others are still prepared.
    Restoring,
    Failed,
}

/// Python's `CheckpointReqOutput`, for one rank or merged over several.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub(crate) struct CheckpointOutcome {
    /// False when the request was refused, with nothing changed.
    pub(crate) success: bool,
    /// Why it was refused, or why preparing or restoring failed.
    #[serde(default)]
    pub(crate) message: String,
    pub(crate) state: CheckpointState,
}

impl CheckpointOutcome {
    /// Python's `CheckpointReqOutput.merge`: failed if any rank failed,
    /// otherwise the state every rank shares or the transition between them.
    fn merge(outcomes: &[Self]) -> Self {
        let has = |state| outcomes.iter().any(|out| out.state == state);
        let state = match outcomes.first() {
            _ if has(CheckpointState::Failed) => CheckpointState::Failed,
            Some(first) if outcomes.iter().all(|out| out.state == first.state) => first.state,
            _ if has(CheckpointState::Preparing) => CheckpointState::Preparing,
            _ => CheckpointState::Restoring,
        };
        let success = outcomes.iter().all(|out| out.success);
        // A refusal's reason over any other rank's message.
        let message = outcomes
            .iter()
            .filter(|out| success || !out.success)
            .map(|out| out.message.as_str())
            .find(|message| !message.is_empty())
            .unwrap_or_default()
            .to_owned();
        Self {
            success,
            message,
            state,
        }
    }
}

/// This listener's side of the lifecycle: Python's `checkpoint_lock` and
/// `checkpoint_active`. A prepare sent through another DP listener is not
/// seen here, as in Python with several tokenizer workers.
#[derive(Default)]
pub(super) struct CheckpointGate {
    lock: tokio::sync::Mutex<()>,
    /// Whether the last reply had a rank outside `Running`, so
    /// `continue_generation` asks the schedulers only after a prepare.
    active: AtomicBool,
}

impl CoreHandle {
    /// The state of every DP rank, and whether a prepare would be refused.
    pub(crate) async fn checkpoint_state(&self) -> Result<CheckpointOutcome, CoreError> {
        self.checkpoint_call(CheckpointReqType::State).await
    }

    /// Pause generation with `mode` (`abort` or `retract`), then have every
    /// rank release its KV cache once it drains. Returns once started: poll
    /// [`CoreHandle::checkpoint_state`] until `Prepared`.
    pub(crate) async fn checkpoint_prepare(
        &self,
        mode: &str,
    ) -> Result<CheckpointOutcome, CoreError> {
        if !matches!(mode, "abort" | "retract") {
            return Err(CoreError::InvalidArgument(format!(
                "mode must be one of abort, retract; got {mode:?}"
            )));
        }
        let _serialized = self.inner.checkpoint.lock.lock().await;
        let out = self.checkpoint_call(CheckpointReqType::State).await?;
        if !out.success || out.state != CheckpointState::Running {
            return Ok(out);
        }
        if self.is_paused() {
            return Ok(CheckpointOutcome {
                success: false,
                message: "Preparing for a checkpoint requires unpaused generation".into(),
                state: out.state,
            });
        }
        self.pause_generation(mode).await?;
        // Check again while every rank is still running: a retract pause may
        // leave a rank unable to drain.
        let mut out = self.checkpoint_call(CheckpointReqType::State).await?;
        if out.success {
            out = self.checkpoint_call(CheckpointReqType::Prepare).await?;
        }
        if !out.success && out.state == CheckpointState::Running {
            self.continue_generation(true).await?;
        }
        Ok(out)
    }

    /// Bring every rank's KV cache back and continue generation. A restore
    /// already done succeeds again, since orchestrators redeliver it.
    pub(crate) async fn checkpoint_restore(&self) -> Result<CheckpointOutcome, CoreError> {
        let _serialized = self.inner.checkpoint.lock.lock().await;
        let before = self.checkpoint_call(CheckpointReqType::State).await?;
        let out = self.checkpoint_call(CheckpointReqType::Restore).await?;
        // Continue only the pause this cycle started, not a later user pause.
        // With ranks restored by an earlier call, `before` is mixed.
        if before.state != CheckpointState::Running && out.state == CheckpointState::Running {
            self.continue_generation(true).await?;
        }
        Ok(out)
    }

    /// Continuing while the KV cache is released would schedule requests
    /// without one.
    pub(super) async fn refuse_continue_during_checkpoint(&self) -> Result<(), CoreError> {
        if !self.inner.checkpoint.active.load(Ordering::Acquire) {
            return Ok(());
        }
        let out = self.checkpoint_call(CheckpointReqType::State).await?;
        if out.state != CheckpointState::Running {
            return Err(CoreError::InvalidArgument(
                "Cannot continue generation during a process checkpoint".into(),
            ));
        }
        Ok(())
    }

    async fn checkpoint_call(
        &self,
        req_type: CheckpointReqType,
    ) -> Result<CheckpointOutcome, CoreError> {
        let outcomes = self
            .control(&|| {
                ControlRequest::CheckpointReqInput(CheckpointReqInput::new(
                    Rid::new().to_string(),
                    req_type,
                ))
            })
            .await
            .decode::<CheckpointOutcome>("checkpoint")?;
        let out = CheckpointOutcome::merge(&outcomes);
        self.inner
            .checkpoint
            .active
            .store(out.state != CheckpointState::Running, Ordering::Release);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::api_server::core::CoreErrorKind;
    use crate::api_server::handlers::test_utils::{Harness, accept_intake};
    use crate::message::request::RequestKind;
    use crate::message::response::ResponseItem;
    use crate::tokenizer_manager::wiring::TmEvent;

    fn outcome(success: bool, message: &str, state: CheckpointState) -> CheckpointOutcome {
        CheckpointOutcome {
            success,
            message: message.into(),
            state,
        }
    }

    /// The local scheduler: each checkpoint request is answered by `answer`
    /// from its `req_type`, every other control message is acked, and each
    /// message is logged as its tag (with the checkpoint `req_type`).
    fn serve_scheduler(
        intake_rx: flume::Receiver<TmEvent>,
        mut answer: impl FnMut(u8) -> CheckpointOutcome + Send + 'static,
    ) -> Arc<Mutex<Vec<String>>> {
        let log = Arc::new(Mutex::new(Vec::new()));
        let seen = log.clone();
        tokio::spawn(async move {
            while let Ok(event) = intake_rx.recv_async().await {
                let request = accept_intake(event);
                let RequestKind::Control(control) = &request.kind else {
                    panic!("only control requests reach the scheduler here");
                };
                let header = control.encode().unwrap();
                let rmpv::Value::Array(fields) =
                    rmpv::decode::read_value(&mut &header[..]).unwrap()
                else {
                    panic!("a control message is a tagged array");
                };
                let tag = fields[0].as_str().unwrap().to_owned();
                let reply = if tag == "CheckpointReqInput" {
                    let req_type = fields[3].as_u64().unwrap() as u8;
                    seen.lock().unwrap().push(format!("{tag}({req_type})"));
                    let out = answer(req_type);
                    serde_json::json!({
                        "success": out.success,
                        "message": out.message,
                        "state": out.state,
                    })
                } else {
                    seen.lock().unwrap().push(tag);
                    serde_json::json!({"success": true})
                };
                let reply = bytes::Bytes::from(rmp_serde::to_vec_named(&reply).unwrap());
                request.sink.try_send(ResponseItem::Control(reply)).unwrap();
            }
        });
        log
    }

    /// A scheduler that prepares and restores at once, as one idle rank does.
    fn idle_scheduler() -> impl FnMut(u8) -> CheckpointOutcome + Send + 'static {
        let mut state = CheckpointState::Running;
        move |req_type| {
            if req_type == CheckpointReqType::Prepare as u8 {
                state = CheckpointState::Prepared;
            } else if req_type == CheckpointReqType::Restore as u8 {
                state = CheckpointState::Running;
            }
            outcome(true, "", state)
        }
    }

    /// Ranks mid-transition report the transition, a failed rank fails the
    /// deployment, and a refusal's reason wins over another rank's message.
    #[test]
    fn merge_reports_the_deployment_state() {
        use CheckpointState::*;
        let merged = |outs: &[CheckpointOutcome]| CheckpointOutcome::merge(outs);
        assert_eq!(
            merged(&[outcome(true, "", Running), outcome(true, "", Prepared)]).state,
            Restoring
        );
        assert_eq!(
            merged(&[outcome(true, "", Prepared), outcome(true, "", Preparing)]).state,
            Preparing
        );
        assert_eq!(
            merged(&[outcome(true, "", Prepared), outcome(true, "", Failed)]).state,
            Failed
        );
        assert_eq!(
            merged(&[
                outcome(true, "other", Running),
                outcome(false, "refused", Running),
            ]),
            outcome(false, "refused", Running)
        );
    }

    /// A prepare the schedulers refuse after the pause continues generation,
    /// so the refusal leaves the server serving.
    #[tokio::test]
    async fn a_refused_prepare_continues_the_pause_it_started() {
        let harness = Harness::unbounded(8);
        let mut states = 0;
        let log = serve_scheduler(harness.intake_rx.clone(), move |_| {
            states += 1;
            // The second check, after the pause, finds a rank that cannot drain.
            outcome(states == 1, "cannot drain", CheckpointState::Running)
        });

        let out = harness.handle.checkpoint_prepare("abort").await.unwrap();

        assert_eq!(
            out,
            outcome(false, "cannot drain", CheckpointState::Running)
        );
        assert!(!harness.handle.is_paused());
        assert_eq!(
            *log.lock().unwrap(),
            [
                "CheckpointReqInput(1)",
                "CheckpointReqInput(1)",
                "ContinueGenerationReqInput"
            ]
        );
    }

    /// Between prepare and restore the server stays paused and a continue is
    /// refused; restore continues the pause the prepare started.
    #[tokio::test]
    async fn generation_stays_paused_from_prepare_to_restore() {
        let harness = Harness::unbounded(8);
        let log = serve_scheduler(harness.intake_rx.clone(), idle_scheduler());

        let prepared = harness.handle.checkpoint_prepare("abort").await.unwrap();
        assert_eq!(prepared, outcome(true, "", CheckpointState::Prepared));
        assert!(harness.handle.is_paused());

        let refused = harness.handle.continue_generation(true).await.unwrap_err();
        assert_eq!(refused.kind(), CoreErrorKind::InvalidArgument);
        assert!(harness.handle.is_paused());

        let restored = harness.handle.checkpoint_restore().await.unwrap();
        assert_eq!(restored, outcome(true, "", CheckpointState::Running));
        assert!(!harness.handle.is_paused());
        // Redelivered: nothing left to continue.
        let again = harness.handle.checkpoint_restore().await.unwrap();
        assert_eq!(again, outcome(true, "", CheckpointState::Running));

        assert_eq!(
            *log.lock().unwrap(),
            [
                "CheckpointReqInput(1)",
                "CheckpointReqInput(1)",
                "CheckpointReqInput(2)",
                "CheckpointReqInput(1)",
                "CheckpointReqInput(1)",
                "CheckpointReqInput(3)",
                "ContinueGenerationReqInput",
                "CheckpointReqInput(1)",
                "CheckpointReqInput(3)",
            ]
        );
    }

    /// A paused server is not prepared: its pause belongs to someone else.
    #[tokio::test]
    async fn prepare_refuses_a_paused_server() {
        let harness = Harness::unbounded(8);
        let log = serve_scheduler(harness.intake_rx.clone(), idle_scheduler());
        harness.handle.pause_generation("abort").await.unwrap();

        let out = harness.handle.checkpoint_prepare("abort").await.unwrap();

        assert!(!out.success);
        assert_eq!(out.state, CheckpointState::Running);
        assert_eq!(*log.lock().unwrap(), ["CheckpointReqInput(1)"]);
        assert_eq!(
            harness
                .handle
                .checkpoint_prepare("in_place")
                .await
                .unwrap_err()
                .kind(),
            CoreErrorKind::InvalidArgument
        );
    }
}
