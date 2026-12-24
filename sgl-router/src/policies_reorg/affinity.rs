// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::config::{AffinityConfig, AffinityMode, BalancedBy};
use crate::state::load_monitor::engine_reported_load::EngineReportedLoadSnapshot;
use crate::workers::Worker;

use super::admission::EngineMetrics;
use super::{Pick, PickError};

/// `uncached_tokens(engine)`: this request's prompt tokens `engine` would prefill.
pub(super) fn choose(
    config: &AffinityConfig,
    affinity: Option<Pick>,
    alternative: Result<Pick, PickError>,
    load: &EngineReportedLoadSnapshot,
    uncached_tokens: impl Fn(&Worker) -> u64,
) -> Result<Pick, PickError> {
    let Some(affinity) = affinity else {
        return alternative;
    };
    match alternative {
        Ok(pick)
            if prefer_alternative(
                config,
                &affinity.engine,
                &pick.engine,
                load,
                uncached_tokens,
            ) =>
        {
            Ok(pick)
        }
        Ok(_)
        | Err(
            PickError::NoCandidates
            | PickError::AdmissionRejected(_)
            | PickError::NoAdmissibleEngine(_),
        ) => Ok(affinity),
        Err(error) => Err(error),
    }
}

pub(super) fn prefer_alternative(
    config: &AffinityConfig,
    affinity: &Worker,
    alternative: &Worker,
    load: &EngineReportedLoadSnapshot,
    uncached_tokens: impl Fn(&Worker) -> u64,
) -> bool {
    if config.mode != AffinityMode::Balanced {
        return false;
    }
    if config.balanced_by == BalancedBy::QueueMs {
        let queue = |engine: &Worker| {
            load.fresh_native_cache_load_for_url(&engine.url)?
                .estimated_prefill_queue_ms
        };
        let (Some(a), Some(b)) = (queue(affinity), queue(alternative)) else {
            return false;
        };
        return a > b + config.load_gap() as f64 && a > b * config.load_factor;
    }
    let metric = |engine| count_load(config.balanced_by, engine, load, &uncached_tokens);
    let (Some(a), Some(b)) = (metric(affinity), metric(alternative)) else {
        return false;
    };
    a.saturating_sub(b) > config.load_gap() && a as f64 > b as f64 * config.load_factor
}

/// Integer cost after placement. Queue time is already the first prefill ranking key.
pub(super) fn count_load(
    by: BalancedBy,
    engine: &Worker,
    load: &EngineReportedLoadSnapshot,
    uncached_tokens: impl Fn(&Worker) -> u64,
) -> Option<u64> {
    match by {
        BalancedBy::PrefillTokens => EngineMetrics::observe(engine, load)
            .pending_prefill_tokens
            .map(|pending| pending.saturating_add(uncached_tokens(engine))),
        BalancedBy::RunningRequests => EngineMetrics::observe(engine, load).running_requests,
        BalancedBy::QueueMs => None,
    }
}
