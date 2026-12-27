//! Shared helpers for the crate's unit tests.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use tch::Tensor;

use crate::cache_action::DeviceFrees;
use crate::components::ComponentType;
use crate::node::{AccessEvents, ChildKeyType};
use crate::unified_tree_core::{CacheAction, EvictionStepResult, MatchResult, UnifiedTreeCore};

pub(crate) fn matched_device_indices<K: ChildKeyType>(
    tc: &UnifiedTreeCore<K>,
    result: &MatchResult,
) -> Tensor {
    tc.collect_full_device_indices(result.last_device_node_id, tc.root_node_handle(None))
        .expect("live match node")
}

/// Fold an eviction step into a caller's running accumulators (the Controller
/// consumption contract: deltas add, freed tensors append).
pub(crate) fn accumulate_step(
    step: EvictionStepResult,
    tracker: &mut HashMap<ComponentType, usize>,
    device_frees: &mut DeviceFrees,
    host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
) {
    for (ct, delta) in step.tracker {
        *tracker.entry(ct).or_insert(0) += delta;
    }
    for (ct, tensors) in step.device_frees {
        device_frees.entry(ct).or_default().extend(tensors);
    }
    for (ct, tensors) in step.host_frees {
        host_frees.entry(ct).or_default().extend(tensors);
    }
}

/// Tags for diagnosing an action sequence's shape.
pub(crate) fn action_kinds(actions: &[Box<dyn CacheAction>]) -> Vec<&'static str> {
    actions.iter().map(|action| action.tag()).collect()
}

pub(crate) fn expect_action<T: std::any::Any>(action: &dyn CacheAction) -> &T {
    action
        .as_any()
        .downcast_ref::<T>()
        .unwrap_or_else(|| panic!("expected {}, got {:?}", std::any::type_name::<T>(), action))
}

/// Events an `AccessEventsRecorder` has received, in order.
#[derive(Default)]
pub(crate) struct RecordedAccessEvents {
    pub issued: Vec<i64>,
    pub full_device_releases: Vec<(i64, usize)>,
}

/// An `AccessEvents` observer that records every event for a test to read.
pub(crate) struct AccessEventsRecorder(pub Arc<Mutex<RecordedAccessEvents>>);

impl AccessEvents for AccessEventsRecorder {
    fn issued(&mut self, first_tick: i64) {
        self.0.lock().unwrap().issued.push(first_tick);
    }

    fn full_device_release(&mut self, last_access: i64, tokens: usize) {
        self.0
            .lock()
            .unwrap()
            .full_device_releases
            .push((last_access, tokens));
    }
}

/// A boxed recorder and the shared log it writes.
pub(crate) fn access_events_recorder()
-> (Box<AccessEventsRecorder>, Arc<Mutex<RecordedAccessEvents>>) {
    let recorded = Arc::new(Mutex::new(RecordedAccessEvents::default()));
    (
        Box::new(AccessEventsRecorder(Arc::clone(&recorded))),
        recorded,
    )
}
