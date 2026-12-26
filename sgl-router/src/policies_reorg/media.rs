// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Recent successful placements are hints. Only an engine can decide whether
//! a graph or conditioning tensor is actually reusable.

use std::cmp::Reverse;
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use futures::future::BoxFuture;
use moka::sync::Cache;
use parking_lot::Mutex;

use super::admission::{partition_admitted, EngineAdmission, EngineMetrics};
use super::{Pick, PickError, PickRequest, Policy, Stage};
use crate::state::load_monitor::engine_reported_load::EngineReportedLoadTable;
use crate::workers::{LoadGuard, Worker};

#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
pub struct Shape {
    pub height: u32,
    pub width: u32,
    pub frames: u32,
    /// Fingerprint of the endpoint, model, cache salt and quality.
    pub quality_scope: u64,
}

#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
enum Key {
    Shape(Shape),
    Condition(u64),
    Both(Shape, u64),
}

type Owners = Cache<Key, Weak<Worker>>;

struct Placement {
    _load: LoadGuard,
    worker: Weak<Worker>,
    owners: Owners,
}

#[derive(Default)]
pub struct MediaRequest {
    pub(crate) shape: Option<Shape>,
    pub(crate) condition: Option<u64>,
    placement: OnceLock<Placement>,
}

impl std::fmt::Debug for MediaRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaRequest").finish_non_exhaustive()
    }
}

impl MediaRequest {
    pub fn new(shape: Option<Shape>, condition: Option<u64>) -> Self {
        Self {
            shape,
            condition,
            ..Self::default()
        }
    }

    fn keys(&self) -> [Option<Key>; 3] {
        [
            self.shape.zip(self.condition).map(|(s, c)| Key::Both(s, c)),
            self.shape.map(Key::Shape),
            self.condition.map(Key::Condition),
        ]
    }

    /// Publish the placement only after a successful worker response.
    pub fn record_success(&self) {
        if let Some(p) = self.placement.get() {
            for key in self.keys().into_iter().flatten() {
                p.owners.insert(key, p.worker.clone());
            }
        }
    }

    pub(crate) fn reserved(&self) -> bool {
        self.placement.get().is_some()
    }
}

#[derive(Debug)]
pub struct MediaAffinity {
    load: Arc<EngineReportedLoadTable>,
    admission: Arc<dyn EngineAdmission>,
    owners: Owners,
    turn: Mutex<usize>,
}

impl MediaAffinity {
    pub fn new(load: Arc<EngineReportedLoadTable>, admission: Arc<dyn EngineAdmission>) -> Self {
        Self {
            load,
            admission,
            owners: Cache::builder()
                .max_capacity(8192)
                .time_to_live(Duration::from_secs(600))
                .build(),
            turn: Mutex::new(0),
        }
    }

    fn select(
        &self,
        engines: &[Arc<Worker>],
        request: &PickRequest<'_>,
    ) -> Result<Pick, PickError> {
        if !self.supports(request.stage) {
            return Err(PickError::InvalidConfiguration(
                "media requires plain workers".into(),
            ));
        }
        if engines.is_empty() {
            return Err(PickError::NoCandidates);
        }
        let keys = request.media.map(MediaRequest::keys).unwrap_or_default();
        let owners = keys.map(|k| {
            k.and_then(|key| self.owners.get(&key))
                .and_then(|w| w.upgrade())
        });
        let snapshot = self.load.capture_snapshot(Instant::now());
        // Serialize admission through reservation so simultaneous submissions
        // see one another even before the next engine load report.
        let mut turn = self.turn.lock();
        let (mut pool, rejected) = partition_admitted(self.admission.as_ref(), engines, &snapshot)?;
        if pool.is_empty() {
            return Err(PickError::NoAdmissibleEngine(rejected));
        }
        let offset = *turn % pool.len();
        *turn = turn.wrapping_add(1);
        pool.rotate_left(offset);
        let candidates: Vec<_> = pool
            .into_iter()
            .map(|worker| {
                let metrics = EngineMetrics::observe(&worker, &snapshot);
                let reported = metrics
                    .running_requests
                    .unwrap_or_default()
                    .saturating_add(metrics.waiting_requests.unwrap_or_default());
                let pressure = reported.max(metrics.inflight_requests);
                let hit = |i: usize| {
                    owners[i]
                        .as_ref()
                        .is_some_and(|owner| Arc::ptr_eq(owner, &worker))
                };
                let score = if hit(0) {
                    4
                } else {
                    2 * u8::from(hit(1)) + u8::from(hit(2))
                };
                (worker, pressure, score)
            })
            .collect();
        let min = candidates.iter().map(|(_, load, _)| *load).min().unwrap();
        let (engine, _, score) = candidates
            .into_iter()
            .filter(|(_, load, _)| *load <= min.saturating_add(1))
            .min_by_key(|(_, load, score)| (Reverse(*score), *load))
            .unwrap();
        if let Some(media) = request.media {
            media
                .placement
                .set(Placement {
                    worker: Arc::downgrade(&engine),
                    owners: self.owners.clone(),
                    _load: engine.load_guard(),
                })
                .map_err(|_| PickError::InvalidSignal("media request already placed".into()))?;
        }
        let reason = match score {
            0 => "media_least_loaded",
            1 => "media_condition",
            2 => "media_shape",
            _ => "media_shape_condition",
        };
        Ok(Pick { engine, reason })
    }
}

impl Policy for MediaAffinity {
    fn supports(&self, stage: Stage) -> bool {
        stage == Stage::Plain
    }
    fn pick<'a>(
        &'a self,
        engines: &'a [Arc<Worker>],
        request: &'a PickRequest<'a>,
    ) -> BoxFuture<'a, Result<Pick, PickError>> {
        Box::pin(async move { self.select(engines, request) })
    }
}
