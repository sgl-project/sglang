// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Instant;

use futures::future::BoxFuture;
use rand::seq::index::sample;
use rand::Rng;

use crate::config::DEFAULT_MIN_LOAD_CHOICES;
use crate::state::load_monitor::engine_ranking::CandidateLoads;
use crate::state::load_monitor::engine_reported_load::EngineReportedLoadTable;
use crate::workers::Worker;

use super::admission::{partition_admitted, AdmissionLimits, EngineAdmission};
use super::{Pick, PickError, PickRequest, Policy, Stage};

/// Samples `choices` (default 2) distinct admitted engines and selects the
/// better-ranked one for its stage. Engines that fail admission are never
/// sampled, so the pick fails only when no engine is admitted.
#[derive(Debug)]
pub struct PowerOfTwoPolicy {
    /// Shared application state; snapshots are local to each pick.
    engine_load: Arc<EngineReportedLoadTable>,
    choices: usize,
    pub admission: Arc<dyn EngineAdmission>,
}

impl PowerOfTwoPolicy {
    pub fn new(engine_load: Arc<EngineReportedLoadTable>) -> Self {
        Self {
            engine_load,
            choices: DEFAULT_MIN_LOAD_CHOICES,
            admission: Arc::new(AdmissionLimits::default()),
        }
    }

    /// Sets the sample size (clamped to at least 1); values `>= admitted.len()`
    /// scan every admitted engine from a random offset for the exact minimum.
    pub fn with_choices(mut self, choices: usize) -> Self {
        self.choices = choices.max(1);
        self
    }
}

impl Policy for PowerOfTwoPolicy {
    fn pick<'a>(
        &'a self,
        engines: &'a [Arc<Worker>],
        request: &'a PickRequest<'a>,
    ) -> BoxFuture<'a, Result<Pick, PickError>> {
        Box::pin(async move {
            if engines.is_empty() {
                return Err(PickError::NoCandidates);
            }
            // Selection and admission use the same load observation.
            let load = self.engine_load.capture_snapshot(Instant::now());
            let (admitted, rejections) =
                partition_admitted(self.admission.as_ref(), engines, &load)?;
            let engine = match admitted.as_slice() {
                [] => return Err(PickError::NoAdmissibleEngine(rejections)),
                [engine] => Arc::clone(engine),
                _ => {
                    let mut rng = rand::thread_rng();
                    let len = admitted.len();
                    let choices = self.choices.max(1);
                    let drawn: Vec<usize> = if choices >= len {
                        let start = rng.gen_range(0..len);
                        (0..len).map(|offset| (start + offset) % len).collect()
                    } else if choices == 1 {
                        vec![rng.gen_range(0..len)]
                    } else {
                        sample(&mut rng, len, choices).into_vec()
                    };
                    // Compare the whole sample under one consistent metric:
                    // reported load only if every sampled candidate is fresh,
                    // otherwise local in-flight load across the entire sample.
                    let sample_loads =
                        CandidateLoads::new(Some(&load), drawn.iter().map(|&idx| &admitted[idx]));
                    let mut best = &admitted[drawn[0]];
                    for &idx in &drawn[1..] {
                        let candidate = &admitted[idx];
                        let ordering = match request.stage {
                            Stage::Plain | Stage::Prefill => {
                                sample_loads.compare_prefill_engines(best, candidate)
                            }
                            Stage::Decode => sample_loads.compare_decode_engines(best, candidate),
                        };
                        if ordering.is_gt() {
                            best = candidate;
                        }
                    }
                    Arc::clone(best)
                }
            };
            Ok(Pick {
                engine,
                reason: "power_of_two",
            })
        })
    }
}
