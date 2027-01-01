//! An administrative shutdown enters exactly the launcher's SIGTERM drain.
//! The existing listener-close -> parent notification -> scheduler teardown
//! chain owns the rest; this operation never claims that teardown completed.

use std::io;

use super::CoreHandle;
use crate::api_server::core::DrainEnd;

pub(super) struct ShutdownOwner {
    force: bool,
    notify_start: Box<dyn Fn() -> io::Result<()> + Send + Sync>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ShutdownError {
    MissingIdentity,
    DifferentInstance,
    NoOwner,
    SupervisorUnavailable,
    AlreadyDraining,
}

impl CoreHandle {
    pub(crate) fn install_shutdown_owner(
        &self,
        force: bool,
        notify_start: impl Fn() -> io::Result<()> + Send + Sync + 'static,
    ) {
        let _ = self.inner.shutdown_owner.set(ShutdownOwner {
            force,
            notify_start: Box::new(notify_start),
        });
    }

    /// Legacy SIGTERM notifications keep their original wire payload. Only
    /// an accepted RPC reports its drain result to the owning launcher.
    pub(crate) fn shutdown_notification(&self) -> &'static [u8] {
        if *self
            .inner
            .rpc_shutdown_accepted
            .lock()
            .expect("native shutdown lock")
        {
            if self.inner.drain.terminal_outcome() == Some(DrainEnd::Drained) {
                b"rpc-drained"
            } else {
                b"rpc-unconfirmed"
            }
        } else {
            b"drained"
        }
    }

    pub(crate) fn owning_instance_id(&self) -> &str {
        &self.inner.instance_id
    }

    /// Synchronous acceptance, independent of the RPC reader's lifetime.
    /// The atomic drain transition makes concurrent retries idempotent.
    pub(crate) fn request_shutdown(&self, expected: &str) -> Result<bool, ShutdownError> {
        if expected.is_empty() {
            return Err(ShutdownError::MissingIdentity);
        }
        if expected != self.owning_instance_id() {
            return Err(ShutdownError::DifferentInstance);
        }
        let owner = self
            .inner
            .shutdown_owner
            .get()
            .ok_or(ShutdownError::NoOwner)?;
        let mut accepted = self
            .inner
            .rpc_shutdown_accepted
            .lock()
            .expect("native shutdown lock");
        if *accepted {
            return Ok(false);
        }
        if self.is_draining() {
            return Err(ShutdownError::AlreadyDraining);
        }
        // The launcher must know to expect a terminal report even if the
        // listener dies or its final datagram cannot be delivered.
        (owner.notify_start)().map_err(|_| ShutdownError::SupervisorUnavailable)?;
        *accepted = true;
        Ok(self.inner.drain.begin(owner.force))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_server::handlers::test_utils::Harness;

    #[tokio::test]
    async fn acceptance_keeps_active_work_alive_until_the_existing_drain_finishes() {
        let core = Harness::unbounded(4).handle;
        core.install_shutdown_owner(false, || Ok(()));
        let in_flight = core.inner.drain.track();
        assert!(core.request_shutdown(core.owning_instance_id()).unwrap());
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(5), core.drain_ended())
                .await
                .is_err()
        );
        // Dropping the RPC/request object cannot roll back acceptance.
        assert!(!core.request_shutdown(core.owning_instance_id()).unwrap());
        drop(in_flight);
        assert_eq!(core.drain_ended().await, DrainEnd::Drained);
        assert_eq!(core.shutdown_notification(), b"rpc-drained");
    }

    #[test]
    fn missing_supervisor_notification_rejects_before_starting_drain() {
        let core = Harness::unbounded(4).handle;
        core.install_shutdown_owner(false, || Err(io::ErrorKind::WouldBlock.into()));
        assert_eq!(
            core.request_shutdown(core.owning_instance_id()),
            Err(ShutdownError::SupervisorUnavailable)
        );
        assert!(!core.is_draining());
        assert_eq!(core.shutdown_notification(), b"drained");
    }

    #[test]
    fn rejected_identity_or_missing_owner_does_not_start_drain() {
        let core = Harness::unbounded(4).handle;
        assert_eq!(
            core.request_shutdown(""),
            Err(ShutdownError::MissingIdentity)
        );
        assert_eq!(
            core.request_shutdown("old-boot"),
            Err(ShutdownError::DifferentInstance)
        );
        assert_eq!(
            core.request_shutdown(core.owning_instance_id()),
            Err(ShutdownError::NoOwner)
        );
        assert!(!core.is_draining());
    }

    #[tokio::test]
    async fn forced_rpc_reports_unconfirmed_but_sigterm_keeps_its_notification() {
        let core = Harness::unbounded(4).handle;
        core.install_shutdown_owner(true, || Ok(()));
        assert!(core.request_shutdown(core.owning_instance_id()).unwrap());
        assert_eq!(core.drain_ended().await, DrainEnd::Forced);
        assert_eq!(core.shutdown_notification(), b"rpc-unconfirmed");
        let legacy = Harness::unbounded(4).handle;
        legacy.begin_drain(true);
        legacy.install_shutdown_owner(false, || Ok(()));
        assert_eq!(
            legacy.request_shutdown(legacy.owning_instance_id()),
            Err(ShutdownError::AlreadyDraining)
        );
        assert_eq!(legacy.shutdown_notification(), b"drained");
    }

    #[test]
    fn signal_racing_rpc_notification_waits_then_can_force_the_drain() {
        use std::sync::{Arc, Barrier, mpsc};
        use std::time::Duration;

        let core = Harness::unbounded(4).handle;
        let entered = Arc::new(Barrier::new(2));
        let resume = Arc::new(Barrier::new(2));
        core.install_shutdown_owner(false, {
            let entered = entered.clone();
            let resume = resume.clone();
            move || {
                entered.wait();
                resume.wait();
                Ok(())
            }
        });
        std::thread::scope(|scope| {
            let rpc = scope.spawn(|| core.request_shutdown(core.owning_instance_id()));
            entered.wait();
            let (done, done_rx) = mpsc::channel();
            let signal_core = &core;
            let signal = scope.spawn(move || {
                signal_core.begin_drain(true);
                done.send(()).unwrap();
            });
            let blocked = done_rx.recv_timeout(Duration::from_millis(100));
            resume.wait();
            assert_eq!(rpc.join().unwrap(), Ok(true));
            signal.join().unwrap();
            assert_eq!(blocked, Err(mpsc::RecvTimeoutError::Timeout));
        });
        assert!(core.is_drain_forced());
        assert_eq!(core.shutdown_notification(), b"rpc-unconfirmed");
    }

    #[test]
    fn concurrent_acceptance_is_once_and_does_not_escalate() {
        let core = Harness::unbounded(4).handle;
        core.install_shutdown_owner(false, || Ok(()));
        let jobs = (0..16)
            .map(|_| {
                let core = core.clone();
                std::thread::spawn(move || {
                    core.request_shutdown(core.owning_instance_id()).unwrap()
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(
            jobs.into_iter()
                .map(|job| job.join().unwrap())
                .filter(|first| *first)
                .count(),
            1
        );
        assert!(core.is_draining());
        assert!(!core.is_drain_forced());
    }
}
