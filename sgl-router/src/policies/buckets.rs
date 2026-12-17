// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Builds ordered candidate domains from request shape, SLO profile, and rank.

use crate::config::{BucketConfig, BucketSpec, BucketStage, SloBucketPolicy};
use crate::policies::admission::CandidateDomain;
use crate::policies::CacheCandidate;
use crate::token_count::{BucketMatch, TokenCount};
use crate::workers::Worker;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Request fields used for bucket selection.
#[derive(Debug, Clone, Copy)]
pub struct BucketRequest {
    pub input_tokens: u64,
    pub expected_peak_sequence_tokens: Option<u64>,
    pub ttft_slo_ms: Option<u64>,
    pub tps_slo: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct BucketSelector {
    config: Option<BucketConfig>,
    /// Precomputed only for buckets above the measured scan/hash crossover.
    member_ids: HashMap<String, HashSet<String>>,
}

/// Measured crossover: SipHash costs more than a few short string comparisons.
const MEMBER_SCAN_MAX: usize = 4;

impl BucketSelector {
    pub fn new(config: Option<BucketConfig>) -> Self {
        let member_ids = config
            .as_ref()
            .map(|config| {
                config
                    .buckets
                    .iter()
                    .filter(|spec| spec.worker_ids.len() > MEMBER_SCAN_MAX)
                    .map(|spec| {
                        (
                            spec.id.clone(),
                            spec.worker_ids.iter().cloned().collect::<HashSet<_>>(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        Self { config, member_ids }
    }

    pub fn is_enabled(&self) -> bool {
        self.config.is_some()
    }

    pub fn prefill_domains(
        &self,
        workers: &[Arc<Worker>],
        request: BucketRequest,
    ) -> Vec<CandidateDomain> {
        // With no cache hit, E equals L.
        self.prefill_domains_for_extend(workers, request, request.input_tokens)
    }

    /// Prefill domains for a request whose uncached work is `extend_tokens`.
    pub fn prefill_domains_for_extend(
        &self,
        workers: &[Arc<Worker>],
        request: BucketRequest,
        extend_tokens: u64,
    ) -> Vec<CandidateDomain> {
        self.prefill_domains_matching(workers, request, Some(extend_tokens))
    }

    /// Prefill domains that admit the request whatever its uncached work.
    pub fn prefill_domains_for_any_extend(
        &self,
        workers: &[Arc<Worker>],
        request: BucketRequest,
    ) -> Vec<CandidateDomain> {
        self.prefill_domains_matching(workers, request, None)
    }

    fn prefill_domains_matching(
        &self,
        workers: &[Arc<Worker>],
        request: BucketRequest,
        extend_tokens: Option<u64>,
    ) -> Vec<CandidateDomain> {
        self.prefill_domains_for_tokens(
            workers,
            TokenCount::exact(request.input_tokens),
            extend_tokens.map(TokenCount::exact),
            request.ttft_slo_ms,
        )
    }

    /// Prefill domains for a [`TokenCount`] that may carry uncertainty
    /// (`Preferred` buckets first, then `Possible` buckets; each group keeps
    /// the configured `SloBucketPolicy` ordering).
    pub fn prefill_domains_for_tokens(
        &self,
        workers: &[Arc<Worker>],
        input_tokens: TokenCount,
        extend_tokens: Option<TokenCount>,
        ttft_slo_ms: Option<u64>,
    ) -> Vec<CandidateDomain> {
        let Some(config) = &self.config else {
            return vec![CandidateDomain::global_prefill(workers)];
        };
        self.ordered_specs_by_match(
            BucketStage::Prefill,
            config.ttft_slo_policy,
            |spec| prefill_match(spec, extend_tokens, input_tokens),
            |spec| ttft_eligible(spec, ttft_slo_ms),
            |spec| {
                spec.max_extend_tokens
                    .unwrap_or(u64::MAX)
                    .min(spec.max_context_tokens.unwrap_or(u64::MAX))
            },
        )
        .into_iter()
        .filter_map(|spec| {
            let members = self.members(workers, spec);
            (!members.is_empty()).then(|| {
                CandidateDomain::bucket_prefill(
                    spec.id.clone(),
                    members,
                    spec.max_pending_prefill_tokens,
                )
            })
        })
        .collect()
    }

    pub fn decode_domains(
        &self,
        workers: &[Arc<Worker>],
        request: BucketRequest,
    ) -> Vec<CandidateDomain> {
        self.decode_domains_for_tokens(
            workers,
            TokenCount::exact(request.input_tokens),
            request.expected_peak_sequence_tokens.map(TokenCount::exact),
            request.tps_slo,
        )
    }

    /// Decode domains for a [`TokenCount`] that may carry uncertainty
    /// (`Preferred` buckets first, then `Possible` buckets; each group keeps
    /// the configured `SloBucketPolicy` ordering and preserves the catch-all
    /// requirement when `expected_peak_sequence_tokens` is `None`).
    pub fn decode_domains_for_tokens(
        &self,
        workers: &[Arc<Worker>],
        input_tokens: TokenCount,
        expected_peak_sequence_tokens: Option<TokenCount>,
        tps_slo: Option<f64>,
    ) -> Vec<CandidateDomain> {
        let Some(config) = &self.config else {
            return vec![CandidateDomain::global_decode(workers)];
        };
        // Keep a global decode domain when no decode bucket is configured.
        if !config
            .buckets
            .iter()
            .any(|spec| spec.stage == BucketStage::Decode)
        {
            return vec![CandidateDomain::global_decode(workers)];
        }
        self.ordered_specs_by_match(
            BucketStage::Decode,
            config.tps_slo_policy,
            |spec| decode_match(spec, input_tokens, expected_peak_sequence_tokens),
            |spec| tps_eligible(spec, tps_slo),
            |spec| {
                spec.max_sequence_tokens
                    .unwrap_or(u64::MAX)
                    .min(spec.max_context_tokens.unwrap_or(u64::MAX))
            },
        )
        .into_iter()
        .filter_map(|spec| {
            let members = self.members(workers, spec);
            (!members.is_empty()).then(|| CandidateDomain::bucket_decode(spec.id.clone(), members))
        })
        .collect()
    }

    /// Finds the prefill bucket containing a global session primary.
    pub fn prefill_affinity_domain(
        &self,
        workers: &[Arc<Worker>],
        primary: &Arc<Worker>,
        request: BucketRequest,
    ) -> Option<CandidateDomain> {
        let config = self.config.as_ref()?;
        let spec = config.buckets.iter().find(|spec| {
            spec.stage == BucketStage::Prefill
                && self.contains(spec, &primary.id.0)
                && spec
                    .max_context_tokens
                    .is_none_or(|max_context| request.input_tokens <= max_context)
                && (config.ttft_slo_policy != SloBucketPolicy::SloFirst
                    || ttft_eligible(spec, request.ttft_slo_ms))
        })?;
        let members = self.members(workers, spec);
        members
            .iter()
            .any(|worker| worker.id == primary.id)
            .then(|| {
                CandidateDomain::bucket_prefill(
                    spec.id.clone(),
                    members,
                    spec.max_pending_prefill_tokens,
                )
            })
    }

    /// Applies a cache candidate's Bucket metadata and hard limits.
    /// Unbucketed candidates remain globally eligible, and extend ranges do not
    /// constrain global cache affinity.
    pub fn prepare_prefill_cache_candidate(
        &self,
        mut candidate: CacheCandidate,
        request: BucketRequest,
    ) -> Option<CacheCandidate> {
        let Some(config) = &self.config else {
            return Some(candidate);
        };
        let Some(spec) = config.buckets.iter().find(|spec| {
            spec.stage == BucketStage::Prefill && self.contains(spec, &candidate.worker.id.0)
        }) else {
            return Some(candidate);
        };
        if spec
            .max_context_tokens
            .is_some_and(|max_context| request.input_tokens > max_context)
            || (config.ttft_slo_policy == SloBucketPolicy::SloFirst
                && !ttft_eligible(spec, request.ttft_slo_ms))
        {
            return None;
        }
        candidate.candidate_range_id = spec.id.clone();
        candidate.max_pending_prefill_tokens = spec.max_pending_prefill_tokens;
        Some(candidate)
    }

    fn contains(&self, spec: &BucketSpec, worker_id: &str) -> bool {
        if spec.worker_ids.len() <= MEMBER_SCAN_MAX {
            return spec.worker_ids.iter().any(|id| id == worker_id);
        }
        self.member_ids
            .get(&spec.id)
            .is_some_and(|ids| ids.contains(worker_id))
    }

    fn members(&self, workers: &[Arc<Worker>], spec: &BucketSpec) -> Vec<Arc<Worker>> {
        if spec.worker_ids.len() <= MEMBER_SCAN_MAX {
            return workers
                .iter()
                .filter(|worker| spec.worker_ids.iter().any(|id| id == &worker.id.0))
                .cloned()
                .collect();
        }
        let ids = self
            .member_ids
            .get(&spec.id)
            .expect("large bucket member index is built with the config");
        workers
            .iter()
            .filter(|worker| ids.contains(&worker.id.0))
            .cloned()
            .collect()
    }

    fn ordered_specs_by_match(
        &self,
        stage: BucketStage,
        slo_policy: SloBucketPolicy,
        classify: impl Fn(&BucketSpec) -> BucketMatch,
        slo_eligible: impl Fn(&BucketSpec) -> bool,
        capacity: impl Fn(&BucketSpec) -> u64,
    ) -> Vec<&BucketSpec> {
        let Some(config) = &self.config else {
            return Vec::new();
        };
        let mut preferred = Vec::new();
        let mut possible = Vec::new();
        for spec in config.buckets.iter().filter(|spec| spec.stage == stage) {
            match classify(spec) {
                BucketMatch::Preferred => preferred.push(spec),
                BucketMatch::Possible => possible.push(spec),
                BucketMatch::Incompatible => {}
            }
        }
        preferred.sort_by(|left, right| {
            left.rank
                .cmp(&right.rank)
                .then_with(|| left.id.cmp(&right.id))
        });
        possible.sort_by(|left, right| {
            capacity(right)
                .cmp(&capacity(left))
                .then_with(|| left.rank.cmp(&right.rank))
                .then_with(|| left.id.cmp(&right.id))
        });
        let mut ordered = partition_by_slo(preferred, slo_policy, &slo_eligible);
        ordered.extend(partition_by_slo(possible, slo_policy, &slo_eligible));
        ordered
    }
}

fn partition_by_slo<'a>(
    specs: Vec<&'a BucketSpec>,
    slo_policy: SloBucketPolicy,
    slo_eligible: &impl Fn(&BucketSpec) -> bool,
) -> Vec<&'a BucketSpec> {
    if slo_policy == SloBucketPolicy::Disabled {
        return specs;
    }
    let mut eligible = Vec::new();
    let mut degraded = Vec::new();
    for spec in specs {
        if slo_eligible(spec) {
            eligible.push(spec);
        } else {
            degraded.push(spec);
        }
    }
    match slo_policy {
        SloBucketPolicy::Disabled => unreachable!("handled before SLO partitioning"),
        SloBucketPolicy::SloFirst => {
            eligible.extend(degraded);
            eligible
        }
        SloBucketPolicy::BestEffort => {
            // Best effort prefers a bucket without an SLO tier.
            degraded.extend(eligible);
            degraded
        }
    }
}

fn prefill_match(
    spec: &BucketSpec,
    extend_tokens: Option<TokenCount>,
    input_tokens: TokenCount,
) -> BucketMatch {
    let extend_match = extend_tokens.map_or(BucketMatch::Preferred, |extend| {
        extend.match_range(spec.min_extend_tokens, spec.max_extend_tokens)
    });
    let context_match = input_tokens.match_range(None, spec.max_context_tokens);
    TokenCount::combine_match(extend_match, context_match)
}

fn decode_match(
    spec: &BucketSpec,
    input_tokens: TokenCount,
    expected_peak_sequence_tokens: Option<TokenCount>,
) -> BucketMatch {
    let Some(peak) = expected_peak_sequence_tokens else {
        // Unknown output length can only use a catch-all decode bucket;
        // heuristic visual tokens never relax this output-budget constraint.
        if spec.min_sequence_tokens.is_some() || spec.max_sequence_tokens.is_some() {
            return BucketMatch::Incompatible;
        }
        return input_tokens.match_range(None, spec.max_context_tokens);
    };
    TokenCount::combine_match(
        peak.match_range(spec.min_sequence_tokens, spec.max_sequence_tokens),
        peak.match_range(None, spec.max_context_tokens),
    )
}

fn ttft_eligible(spec: &BucketSpec, request_ttft_slo_ms: Option<u64>) -> bool {
    let Some(request_ttft_slo_ms) = request_ttft_slo_ms else {
        return true;
    };
    spec.ttft_p95_at_capacity_ms
        .is_some_and(|p95| p95 <= request_ttft_slo_ms)
}

fn tps_eligible(spec: &BucketSpec, request_tps_slo: Option<f64>) -> bool {
    let Some(request_tps_slo) = request_tps_slo else {
        return true;
    };
    spec.tps_p05_at_capacity
        .is_some_and(|p05| p05 >= request_tps_slo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};

    fn worker(id: &str, mode: WorkerMode) -> Arc<Worker> {
        Arc::new(Worker::new(WorkerSpec {
            id: WorkerId(id.to_string()),
            url: format!("http://{id}:30000"),
            mode,
            model_ids: vec![ModelId("model".into())],
            ..Default::default()
        }))
    }

    fn spec(id: &str, stage: BucketStage, worker_id: &str) -> BucketSpec {
        BucketSpec {
            id: id.to_string(),
            stage,
            rank: 0,
            worker_ids: vec![worker_id.to_string()],
            min_extend_tokens: None,
            max_extend_tokens: None,
            min_sequence_tokens: None,
            max_sequence_tokens: None,
            max_context_tokens: None,
            max_pending_prefill_tokens: None,
            ttft_p95_at_capacity_ms: None,
            tps_p05_at_capacity: None,
        }
    }

    #[test]
    fn decode_unknown_output_budget_never_bypasses_catch_all_for_heuristic_images() {
        let mut bounded = spec("d-1k", BucketStage::Decode, "d1");
        bounded.max_sequence_tokens = Some(1024);
        let selector = BucketSelector::new(Some(BucketConfig {
            ttft_slo_policy: SloBucketPolicy::Disabled,
            tps_slo_policy: SloBucketPolicy::Disabled,
            buckets: vec![bounded],
        }));
        let workers = vec![worker("d1", WorkerMode::Decode)];
        let img_input = TokenCount::heuristic(3200, 16);

        // Unknown output budget (`None`) must still reject bounded decode buckets.
        assert!(selector
            .decode_domains_for_tokens(&workers, img_input, None, None)
            .is_empty());

        // Known output budget (`Some`) keeps the bounded bucket as `Possible`.
        let domains = selector.decode_domains_for_tokens(
            &workers,
            img_input,
            Some(img_input.saturating_add_exact(16)),
            None,
        );
        assert_eq!(domains.len(), 1);
        assert_eq!(domains[0].id, "d-1k");
    }

    #[test]
    fn best_effort_slo_priority_is_preserved_on_possible_fallback() {
        let mut fast_p = spec("fast-p", BucketStage::Prefill, "p-fast");
        fast_p.max_context_tokens = Some(2048);
        fast_p.ttft_p95_at_capacity_ms = Some(100);
        let mut cheap_p = spec("cheap-p", BucketStage::Prefill, "p-cheap");
        cheap_p.max_context_tokens = Some(2048);
        cheap_p.ttft_p95_at_capacity_ms = Some(500);

        let mut fast_d = spec("fast-d", BucketStage::Decode, "d-fast");
        fast_d.max_context_tokens = Some(2048);
        fast_d.tps_p05_at_capacity = Some(50.0);
        let mut cheap_d = spec("cheap-d", BucketStage::Decode, "d-cheap");
        cheap_d.max_context_tokens = Some(2048);
        cheap_d.tps_p05_at_capacity = Some(10.0);

        let selector = BucketSelector::new(Some(BucketConfig {
            ttft_slo_policy: SloBucketPolicy::BestEffort,
            tps_slo_policy: SloBucketPolicy::BestEffort,
            buckets: vec![fast_p, cheap_p, fast_d, cheap_d],
        }));
        let p_workers = vec![
            worker("p-fast", WorkerMode::Prefill),
            worker("p-cheap", WorkerMode::Prefill),
        ];
        let d_workers = vec![
            worker("d-fast", WorkerMode::Decode),
            worker("d-cheap", WorkerMode::Decode),
        ];
        let img_input = TokenCount::heuristic(4096, 16);

        let prefill_ids: Vec<_> = selector
            .prefill_domains_for_tokens(&p_workers, img_input, Some(img_input), Some(200))
            .into_iter()
            .map(|d| d.id)
            .collect();
        assert_eq!(prefill_ids, vec!["cheap-p", "fast-p"]);

        let decode_ids: Vec<_> = selector
            .decode_domains_for_tokens(
                &d_workers,
                img_input,
                Some(img_input.saturating_add_exact(16)),
                Some(30.0),
            )
            .into_iter()
            .map(|d| d.id)
            .collect();
        assert_eq!(decode_ids, vec!["cheap-d", "fast-d"]);
    }
}
