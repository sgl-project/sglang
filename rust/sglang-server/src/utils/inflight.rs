//! Shared RAII in-flight counter. [`DrainState`](crate::api_server::core::DrainState)
//! and the P/D pipeline guard on [`Request`](crate::message::request::Request)
//! both use it so `message` does not depend on `api_server`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use tokio::sync::{Notify, futures::Notified};

/// Count of work a drain waits for. Each [`InFlight`] increments it until drop.
#[derive(Default)]
pub struct InFlightCount {
    count: AtomicUsize,
    notify_on_empty: AtomicBool,
    empty: Notify,
}

impl InFlightCount {
    /// Count one unit of work until the guard drops.
    pub fn track(self: &Arc<Self>) -> InFlight {
        self.count.fetch_add(1, Ordering::SeqCst);
        InFlight(Some(self.clone()))
    }

    fn release(&self, units: usize) {
        if self.count.fetch_sub(units, Ordering::SeqCst) == units
            && self.notify_on_empty.load(Ordering::SeqCst)
        {
            self.empty.notify_waiters();
        }
    }

    /// Release a scheduler poll's guards with one counter update. A guard from
    /// a different owner retains its normal drop behavior.
    pub(crate) fn release_batch(self: &Arc<Self>, guards: impl Iterator<Item = InFlight>) {
        // Keep consumed units owned even if the iterator unwinds.
        struct Batch<'a> {
            owner: &'a InFlightCount,
            units: usize,
        }
        impl Drop for Batch<'_> {
            fn drop(&mut self) {
                if self.units != 0 {
                    self.owner.release(self.units);
                }
            }
        }
        let mut batch = Batch {
            owner: self,
            units: 0,
        };
        for mut guard in guards {
            if guard
                .0
                .as_ref()
                .is_some_and(|owner| Arc::ptr_eq(owner, self))
            {
                guard.0.take();
                batch.units += 1;
            }
        }
    }

    pub fn notify_on_empty(&self) {
        self.notify_on_empty.store(true, Ordering::SeqCst);
    }

    pub(crate) fn emptied(&self) -> Notified<'_> {
        self.empty.notified()
    }

    pub fn get(&self) -> usize {
        self.count.load(Ordering::SeqCst)
    }
}

/// One unit of in-flight work. Dropping the last one wakes the drain waiters
/// after [`InFlightCount::notify_on_empty`] has enabled notifications.
pub struct InFlight(Option<Arc<InFlightCount>>);

impl std::fmt::Debug for InFlight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InFlight")
            .field("count", &self.0.as_ref().map(|owner| owner.get()))
            .finish()
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if let Some(owner) = &self.0 {
            owner.release(1);
        }
    }
}
