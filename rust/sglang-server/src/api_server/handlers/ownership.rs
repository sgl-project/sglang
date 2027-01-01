//! Opt-in ownership fencing for one api.v1 listener: a supervisor moves the
//! listener to a new epoch, and only that epoch's grant registers or cancels
//! client generations.
//!
//! The fence mutex orders registration against transfer. A transfer bumps the
//! epoch and cancels every registered generation Intake has not accepted, all
//! under the lock, so nothing the old owner registered can start afterwards.
//! Lock order is fence, then the generations index. An [`crate::AbortHook`]
//! runs under the fence and must not call back into the core.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::handle::CoreHandle;
use crate::api_server::core::CoreError;
use crate::api_server::core::fanout::RankId;
use crate::api_server::http::auth::secret_matches;

#[derive(Default)]
pub(super) struct OwnershipFence(Mutex<Owner>);

#[derive(Default)]
struct Owner {
    epoch: u64,
    /// `None` until the first transfer: no grant is current before it.
    grant: Option<String>,
}

impl Owner {
    fn admits(&self, grant: Option<&str>) -> bool {
        match (&self.grant, grant) {
            (Some(current), Some(presented)) => secret_matches(presented.as_bytes(), current),
            _ => false,
        }
    }
}

/// Keeps transfers out while a fenced change lands; empty when not fenced.
pub(crate) struct OwnerGuard<'a> {
    _owner: Option<MutexGuard<'a, Owner>>,
}

/// A completed transfer: the new epoch and its grant.
pub(crate) struct Transferred {
    pub(crate) dp_rank: RankId,
    pub(crate) epoch: u64,
    pub(crate) grant: String,
}

/// Why a transfer changed nothing.
#[derive(Debug)]
pub(crate) enum TransferError {
    Disabled,
    MissingIdentity,
    MissingRank,
    DifferentInstance,
    DifferentRank,
    StaleEpoch { current: u64 },
}

impl CoreHandle {
    pub(crate) fn ownership_fenced(&self) -> bool {
        self.inner.ownership.is_some()
    }

    /// This handle, acting for the holder of `grant`.
    pub(crate) fn with_owner_grant(&self, grant: &str) -> CoreHandle {
        CoreHandle {
            inner: self.inner.clone(),
            owner_grant: Some(Arc::from(grant)),
        }
    }

    /// Fails unless this handle holds the current grant; always passes when
    /// the listener is not fenced. Hold the guard across the change it fences.
    pub(crate) fn owner_guard(&self) -> Result<OwnerGuard<'_>, CoreError> {
        let Some(fence) = &self.inner.ownership else {
            return Ok(OwnerGuard { _owner: None });
        };
        let owner = fence.0.lock().unwrap_or_else(PoisonError::into_inner);
        if owner.admits(self.owner_grant.as_deref()) {
            Ok(OwnerGuard {
                _owner: Some(owner),
            })
        } else {
            Err(CoreError::NotOwner)
        }
    }

    /// [`Self::owner_guard`] where nothing needs fencing yet, so a refused
    /// request leaves no trace.
    pub(crate) fn check_owner(&self) -> Result<(), CoreError> {
        self.owner_guard().map(drop)
    }

    /// Move this listener to the next epoch with a fresh grant, if the caller
    /// names this engine, this rank and the current epoch.
    pub(crate) fn transfer_ownership(
        &self,
        expected_instance_id: &str,
        dp_rank: Option<u32>,
        expected_epoch: u64,
    ) -> Result<Transferred, TransferError> {
        let Some(fence) = &self.inner.ownership else {
            return Err(TransferError::Disabled);
        };
        if expected_instance_id.is_empty() {
            return Err(TransferError::MissingIdentity);
        }
        let Some(dp_rank) = dp_rank else {
            return Err(TransferError::MissingRank);
        };
        if expected_instance_id != self.inner.instance_id {
            return Err(TransferError::DifferentInstance);
        }
        if dp_rank != self.inner.dp_rank {
            return Err(TransferError::DifferentRank);
        }
        let mut owner = fence.0.lock().unwrap_or_else(PoisonError::into_inner);
        if owner.epoch != expected_epoch {
            return Err(TransferError::StaleEpoch {
                current: owner.epoch,
            });
        }
        owner.epoch += 1;
        let grant = format!("{}.{}", owner.epoch, uuid::Uuid::new_v4().simple());
        owner.grant = Some(grant.clone());
        self.inner.generations.cancel_unstarted();
        Ok(Transferred {
            dp_rank,
            epoch: owner.epoch,
            grant,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_server::core::{CoreError, ReceivedAs};
    use crate::api_server::handlers::{CoreConfig, CoreMetadata};
    use crate::message::ids::Rid;
    use crate::message::request::GenerateRequest;
    use crate::tokenizer_manager::wiring::TmEvent;

    fn fenced(intake_tx: flume::Sender<TmEvent>) -> CoreHandle {
        let (abort_tx, _) = flume::unbounded();
        CoreHandle::new(
            intake_tx,
            abort_tx,
            CoreConfig {
                response_capacity: 4,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Vec::new(),
                multimodal: false,
                metrics: None,
                peer_endpoints: Vec::new(),
                metadata: CoreMetadata {
                    ownership_fencing: true,
                    ..Default::default()
                },
                request_log: None,
                generate_validator: None,
                abort_hook: None,
            },
        )
    }

    fn request(rid: &str) -> GenerateRequest {
        GenerateRequest {
            rid: Rid::from_client(rid),
            ..Default::default()
        }
    }

    /// HTTP generation carries no grant: a fenced listener refuses it before
    /// Intake instead of letting it bypass the owner.
    #[tokio::test]
    async fn a_fenced_core_refuses_generation_without_the_grant() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let core = fenced(intake_tx);
        core.transfer_ownership(core.owning_instance_id(), Some(0), 0)
            .unwrap();
        let error = core
            .generate(request("http"), ReceivedAs::without_headers())
            .await
            .err()
            .unwrap();
        assert!(matches!(error, CoreError::NotOwner), "{error:?}");
        assert_eq!(error.http_status(), http::StatusCode::PRECONDITION_FAILED);
        assert!(intake_rx.is_empty());
    }

    /// The owner check that counts is the one at registration: a request that
    /// passed the entry check and then waited out a pause across a transfer
    /// is refused, not admitted under the old owner.
    #[tokio::test]
    async fn a_generation_held_by_a_pause_across_a_transfer_is_refused() {
        for batch in [false, true] {
            let (intake_tx, intake_rx) = flume::unbounded();
            let core = fenced(intake_tx);
            let old = core
                .transfer_ownership(core.owning_instance_id(), Some(0), 0)
                .unwrap()
                .grant;
            core.inner.frontend.set_paused(true);
            let held = tokio::spawn({
                let core = core.with_owner_grant(&old);
                async move {
                    let received = ReceivedAs::without_headers();
                    if batch {
                        core.generate_batch(vec![request("held")], received)
                            .await
                            .map(drop)
                    } else {
                        core.generate(request("held"), received).await.map(drop)
                    }
                }
            });
            tokio::task::yield_now().await;
            assert!(!held.is_finished());
            core.transfer_ownership(core.owning_instance_id(), Some(0), 1)
                .unwrap();
            core.inner.frontend.set_paused(false);
            let error = held.await.unwrap().unwrap_err();
            assert!(
                matches!(error, CoreError::NotOwner),
                "batch={batch}: {error:?}"
            );
            assert!(intake_rx.is_empty());
        }
    }

    /// HTTP's generate hook registers a hold before the request arrives, so
    /// claiming the hold must still prove the grant; HTTP carries none.
    #[tokio::test]
    async fn a_held_generation_without_the_grant_is_refused_when_claimed() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let core = fenced(intake_tx);
        core.transfer_ownership(core.owning_instance_id(), Some(0), 0)
            .unwrap();
        let mut held = request("held");
        let pending = core.hold_generation("held").claim(&mut held);
        let error = core
            .generate_pending(held, ReceivedAs::without_headers(), pending)
            .await
            .err()
            .unwrap();
        assert!(matches!(error, CoreError::NotOwner), "{error:?}");
        assert!(intake_rx.is_empty());
    }
}
