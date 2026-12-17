// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Order length-compatible buckets by optional SLO preferences, then capacity and rank.
//!
//! ```text
//! BucketResolver (one model's buckets)
//!   -> Bucket (token limits, context capacity, rank, SLO estimates)
//!        -> Plain: one EngineGroup
//!        -> PD: prefill + decode EngineGroups
//!             -> each EngineGroup: worker membership + its own Policy
//! ```
//!
//! - [`BucketResolver::resolve`] returns length-compatible buckets in preference order.
//! - [`EngineGroup::pick`] filters live workers by model, health, stage, and membership,
//!   then calls [`Policy::pick`] and validates the returned engine.
//!
//! The handler tries buckets in order, advancing on missing candidates or admission
//! rejection. Both P/D picks must succeed in the same bucket before dispatch.
//! [`WorkerRegistry`] owns live workers; groups select by ID or Service. Policies own
//! their load/KV/affinity dependencies and pass selected observations to admission.

use std::collections::HashSet;
use std::sync::Arc;

use crate::discovery::{ModelId, WorkerId};
use crate::policies_reorg::{Pick, PickError, PickRequest, Policy, Stage};
use crate::state::kv_events::CacheNamespace;
use crate::workers::{paired_prefills, Worker, WorkerRegistry};

#[derive(Debug, Clone, Copy, Default)]
pub struct TokenLimits {
    pub min: Option<u64>,
    pub max: Option<u64>,
}

impl TokenLimits {
    fn fits(&self, tokens: u64) -> bool {
        self.min.is_none_or(|min| tokens >= min) && self.max.is_none_or(|max| tokens <= max)
    }
}

#[derive(Debug)]
pub struct EngineGroup {
    /// Exact identities. Omit both membership fields to include all engines of the role.
    pub worker_ids: Option<HashSet<WorkerId>>,
    /// Match any named Kubernetes Service (namespace/name), across pod replacements.
    pub worker_services: Option<HashSet<String>>,
    pub policy: Arc<dyn Policy>,
}

impl EngineGroup {
    pub fn new(policy: Arc<dyn Policy>) -> Self {
        Self {
            worker_ids: None,
            worker_services: None,
            policy,
        }
    }

    /// Resolve live members and invoke this group's policy. Never changes buckets.
    pub async fn pick(
        &self,
        workers: &WorkerRegistry,
        request: &PickRequest<'_>,
    ) -> Result<Pick, PickError> {
        self.pick_from(self.members(workers, request.model, request.stage), request)
            .await
    }

    fn members(&self, workers: &WorkerRegistry, model: &ModelId, stage: Stage) -> Vec<Arc<Worker>> {
        workers
            .healthy_workers_for(model)
            .into_iter()
            .filter(|engine| engine.mode() == stage)
            .filter(|engine| {
                self.worker_ids
                    .as_ref()
                    .is_none_or(|ids| ids.contains(&engine.id))
            })
            .filter(|engine| {
                self.worker_services
                    .as_ref()
                    .is_none_or(|services| engine.matches_services(services))
            })
            .collect()
    }

    /// Live members minus the engines this request already failed on.
    fn candidates(
        &self,
        workers: &WorkerRegistry,
        request: &BucketRequest<'_>,
        stage: Stage,
    ) -> Vec<Arc<Worker>> {
        let mut engines = self.members(workers, request.model, stage);
        engines.retain(|engine| !request.excluded.contains(&engine.id));
        engines
    }

    async fn pick_from(
        &self,
        mut engines: Vec<Arc<Worker>>,
        request: &PickRequest<'_>,
    ) -> Result<Pick, PickError> {
        // Stable order so cursor-based policies see a consistent candidate list.
        engines.sort_by(|left, right| left.id.0.cmp(&right.id.0));
        if engines.is_empty() {
            return Err(PickError::NoCandidates);
        }
        let pick = self.policy.pick(&engines, request).await?;
        if !engines
            .iter()
            .any(|engine| Arc::ptr_eq(engine, &pick.engine))
        {
            return Err(PickError::OutsideCandidates(pick.engine.id.clone()));
        }
        Ok(pick)
    }
}

/// A bucket serves a request on one plain engine or on its own P/D groups.
#[derive(Debug)]
pub enum BucketGroups {
    Plain(EngineGroup),
    Pd {
        prefill: EngineGroup,
        decode: EngineGroup,
    },
}

/// Prepared request facts shared by all bucket attempts. The bucket supplies
/// its ID and each group's stage when calling policies.
#[derive(Debug)]
pub struct BucketRequest<'a> {
    pub model: &'a ModelId,
    pub input_tokens: u64,
    pub total_input_tokens: u64,
    pub expected_peak_tokens: Option<u64>,
    pub prefix: Option<&'a crate::policies_reorg::cache_aware::PrefixMemo>,
    pub token_ids: Option<&'a [u32]>,
    pub cache_namespace: &'a CacheNamespace,
    pub session_key: Option<&'a str>,
    pub routing_key: Option<&'a str>,
    /// Engines this request already failed on; no group offers them again.
    pub excluded: &'a [WorkerId],
}

/// A complete selection from one bucket. For plain serving, `prefill` is the
/// plain engine and `decode` is absent; PD supplies both picks.
#[derive(Debug)]
pub struct BucketPick {
    pub prefill: Pick,
    pub decode: Option<Pick>,
}

/// Engines that can serve a request: the plain engines and no decoders, or
/// the prefills that have a decode in their version group and the decoders.
#[derive(Debug)]
pub struct ReadyPools {
    pub firsts: Vec<Arc<Worker>>,
    pub decoders: Vec<Arc<Worker>>,
}

#[derive(Debug)]
pub struct Bucket {
    pub id: String,
    /// Break ties within an SLO tier between equally sized buckets; lower ranks win.
    pub rank: u32,
    /// Inclusive input-token range used to choose the bucket.
    pub limits: TokenLimits,
    /// Full sequence capacity, checked against the expected peak when known.
    pub max_context_tokens: Option<u64>,
    /// Optional service estimates used only for bucket ordering.
    pub ttft_ms: Option<u64>,
    pub tokens_per_second: Option<f64>,
    pub groups: BucketGroups,
}

impl Bucket {
    pub fn new(id: impl Into<String>, groups: BucketGroups) -> Self {
        Self {
            id: id.into(),
            rank: 0,
            limits: TokenLimits::default(),
            max_context_tokens: None,
            ttft_ms: None,
            tokens_per_second: None,
            groups,
        }
    }

    /// Reject a policy installed on a stage it cannot serve before any request reaches it.
    pub fn validate(&self) -> Result<(), PickError> {
        let groups: &[(Stage, &EngineGroup)] = match &self.groups {
            BucketGroups::Plain(group) => &[(Stage::Plain, group)],
            BucketGroups::Pd { prefill, decode } => {
                &[(Stage::Prefill, prefill), (Stage::Decode, decode)]
            }
        };
        for (stage, group) in groups {
            if !group.policy.supports(*stage) {
                return Err(PickError::InvalidConfiguration(format!(
                    "bucket {} installs a policy that cannot serve the {stage:?} stage",
                    self.id
                )));
            }
        }
        Ok(())
    }

    /// Whether choosing or serving this bucket reads request tokens: a length
    /// bound, or a group policy that matches prefixes.
    pub fn needs_request_tokens(&self) -> bool {
        let groups: &[&EngineGroup] = match &self.groups {
            BucketGroups::Plain(group) => &[group],
            BucketGroups::Pd { prefill, decode } => &[prefill, decode],
        };
        self.limits.min.is_some()
            || self.limits.max.is_some()
            || self.max_context_tokens.is_some()
            || groups
                .iter()
                .any(|group| group.policy.needs_request_tokens())
    }

    /// Readiness uses this bucket's actual membership and pairing constraints.
    pub fn has_ready_workers(&self, workers: &WorkerRegistry, model: &ModelId) -> bool {
        !self.ready_pools(workers, model).firsts.is_empty()
    }

    /// This bucket's live engines that can serve a request.
    pub fn ready_pools(&self, workers: &WorkerRegistry, model: &ModelId) -> ReadyPools {
        match &self.groups {
            BucketGroups::Plain(group) => ReadyPools {
                firsts: group.members(workers, model, Stage::Plain),
                decoders: Vec::new(),
            },
            BucketGroups::Pd { prefill, decode } => {
                let decoders = decode.members(workers, model, Stage::Decode);
                ReadyPools {
                    firsts: paired_prefills(
                        prefill.members(workers, model, Stage::Prefill),
                        &decoders,
                    ),
                    decoders,
                }
            }
        }
    }

    /// Select this bucket's plain engine or complete P/D pair, without dispatching.
    /// A failed group reports its stage; the caller may then try another bucket.
    pub async fn pick_engines(
        &self,
        workers: &WorkerRegistry,
        request: &BucketRequest<'_>,
    ) -> Result<BucketPick, (Stage, PickError)> {
        let (prefill, decode) = match &self.groups {
            BucketGroups::Plain(group) => {
                let engines = group.candidates(workers, request, Stage::Plain);
                let plain = self.pick_from_group(group, Stage::Plain, engines, request);
                (plain.await?, None)
            }
            BucketGroups::Pd { prefill, decode } => {
                let prefills = prefill.candidates(workers, request, Stage::Prefill);
                let decoders = decode.candidates(workers, request, Stage::Decode);
                let stage = if prefills.is_empty() {
                    Stage::Prefill
                } else {
                    Stage::Decode
                };
                // A prefill hands its KV only to a decode in its own version group.
                let mut prefills = paired_prefills(prefills, &decoders);
                if prefills.is_empty() {
                    return Err((stage, PickError::NoCandidates));
                }
                loop {
                    let prefill = self
                        .pick_from_group(prefill, Stage::Prefill, prefills.clone(), request)
                        .await?;
                    let group = prefill.engine.version_group();
                    let peers = decoders
                        .iter()
                        .filter(|d| d.version_group() == group)
                        .cloned()
                        .collect();
                    match self
                        .pick_from_group(decode, Stage::Decode, peers, request)
                        .await
                    {
                        Ok(decode) => break (prefill, Some(decode)),
                        // A full group leaves the other version groups eligible.
                        Err((
                            _,
                            PickError::NoCandidates
                            | PickError::NoAdmissibleEngine(_)
                            | PickError::AdmissionRejected(_),
                        )) if prefills.iter().any(|p| p.version_group() != group) => {
                            prefills.retain(|p| p.version_group() != group);
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
        };
        Ok(BucketPick { prefill, decode })
    }

    /// Scope the request to this bucket and role, then ask the group for one engine.
    async fn pick_from_group(
        &self,
        group: &EngineGroup,
        stage: Stage,
        engines: Vec<Arc<Worker>>,
        request: &BucketRequest<'_>,
    ) -> Result<Pick, (Stage, PickError)> {
        let request = PickRequest {
            model: request.model,
            stage,
            bucket: &self.id,
            input_tokens: request.input_tokens,
            total_input_tokens: request.total_input_tokens,
            expected_peak_tokens: request.expected_peak_tokens,
            prefix: request.prefix,
            token_ids: request.token_ids,
            cache_namespace: request.cache_namespace,
            session_key: request.session_key,
            routing_key: request.routing_key,
        };
        group
            .pick_from(engines, &request)
            .await
            .map_err(|error| (stage, error))
    }

    fn fits(&self, input_tokens: u64, expected_peak_tokens: Option<u64>) -> bool {
        self.limits.fits(input_tokens)
            && self
                .max_context_tokens
                .is_none_or(|max| expected_peak_tokens.unwrap_or(input_tokens) <= max)
    }

    /// Check only upper bounds (`limits.max` and `max_context_tokens`).
    /// Used when falling back from a heuristic visual-token estimate: adding
    /// images can only increase tokens above `hard_input_tokens`, so a
    /// `limits.min` floor cannot be proven violated by the text-only count.
    fn fits_upper_bounds(&self, hard_input_tokens: u64, hard_peak_tokens: Option<u64>) -> bool {
        self.limits.max.is_none_or(|max| hard_input_tokens <= max)
            && self
                .max_context_tokens
                .is_none_or(|max| hard_peak_tokens.unwrap_or(hard_input_tokens) <= max)
    }

    fn input_capacity(&self) -> u64 {
        self.limits
            .max
            .unwrap_or(u64::MAX)
            .min(self.max_context_tokens.unwrap_or(u64::MAX))
    }
}

/// Soft preference; nonpreferred buckets remain available for fallback.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SloPreference {
    #[default]
    Disabled,
    SloFirst,
    BestEffort,
}

impl SloPreference {
    fn penalty(self, matches: Option<bool>) -> u8 {
        match (self, matches) {
            (Self::SloFirst, Some(false)) | (Self::BestEffort, Some(true)) => 1,
            _ => 0,
        }
    }
}

/// Model-specific bucket configuration. Selection does not inspect engine state.
#[derive(Debug, Default)]
pub struct BucketResolver {
    pub buckets: Vec<Bucket>,
    pub ttft_slo: SloPreference,
    pub tps_slo: SloPreference,
}

impl BucketResolver {
    /// Fails if any bucket installs a policy on a stage it cannot serve.
    pub fn new(buckets: Vec<Bucket>) -> Result<Self, PickError> {
        for bucket in &buckets {
            bucket.validate()?;
        }
        Ok(Self {
            buckets,
            ..Self::default()
        })
    }

    /// Whether any bucket reads request tokens; startup rejects this under `--no-tokenizer`.
    pub fn needs_request_tokens(&self) -> bool {
        self.buckets.iter().any(Bucket::needs_request_tokens)
    }

    /// Return all length-compatible buckets, ordered by unmet SLO preferences,
    /// then input capacity, rank, and ID. Both preferences have equal weight.
    /// The caller tries their groups in order until a complete engine selection succeeds.
    pub fn resolve(
        &self,
        input_tokens: u64,
        expected_peak_tokens: Option<u64>,
        ttft_ms: Option<u64>,
        tokens_per_second: Option<f64>,
    ) -> Result<Vec<&Bucket>, PickError> {
        if expected_peak_tokens.is_some_and(|tokens| tokens < input_tokens) {
            return Err(PickError::InvalidSignal(
                "expected peak tokens are below input length".into(),
            ));
        }
        if self.ttft_slo != SloPreference::Disabled && ttft_ms == Some(0) {
            return Err(PickError::InvalidSignal(
                "requested TTFT must be positive".into(),
            ));
        }
        if self.tps_slo != SloPreference::Disabled
            && tokens_per_second.is_some_and(|tps| !tps.is_finite() || tps <= 0.0)
        {
            return Err(PickError::InvalidSignal(
                "requested tokens per second must be finite and positive".into(),
            ));
        }
        let mut buckets: Vec<_> = self
            .buckets
            .iter()
            .filter(|bucket| bucket.fits(input_tokens, expected_peak_tokens))
            .collect();
        buckets.sort_by_key(|bucket| {
            let penalty = self.slo_penalty(bucket, ttft_ms, tokens_per_second);
            (penalty, bucket.input_capacity(), bucket.rank, &bucket.id)
        });
        Ok(buckets)
    }

    fn slo_penalty(
        &self,
        bucket: &Bucket,
        ttft_ms: Option<u64>,
        tokens_per_second: Option<f64>,
    ) -> u8 {
        let ttft_matches = ttft_ms.map(|target| {
            bucket
                .ttft_ms
                .is_some_and(|estimate| estimate > 0 && estimate <= target)
        });
        let tps_matches = tokens_per_second.map(|target| {
            bucket.tokens_per_second.is_some_and(|estimate| {
                estimate.is_finite() && estimate > 0.0 && estimate >= target
            })
        });
        self.ttft_slo.penalty(ttft_matches) + self.tps_slo.penalty(tps_matches)
    }

    /// Resolve buckets using a heuristic token count (`estimated_input_tokens`,
    /// `estimated_peak_tokens`) for preference, falling back to upper-bound-only
    /// filtering against the non-heuristic (`hard_input_tokens`,
    /// `hard_peak_tokens`) bounds if no bucket fits the heuristic so an
    /// overestimate never hard-rejects a valid request (including buckets with
    /// `limits.min` configured).
    ///
    /// When falling back, buckets are ordered by SLO preference, then largest
    /// `input_capacity()` first (since the request is expected to be larger
    /// than `hard_input_tokens`), then `rank` and `id`.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_with_heuristic(
        &self,
        estimated_input_tokens: u64,
        estimated_peak_tokens: Option<u64>,
        hard_input_tokens: u64,
        hard_peak_tokens: Option<u64>,
        ttft_ms: Option<u64>,
        tokens_per_second: Option<f64>,
    ) -> Result<Vec<&Bucket>, PickError> {
        let buckets = self.resolve(
            estimated_input_tokens,
            estimated_peak_tokens,
            ttft_ms,
            tokens_per_second,
        )?;
        if !buckets.is_empty() {
            return Ok(buckets);
        }
        if hard_peak_tokens.is_some_and(|tokens| tokens < hard_input_tokens) {
            return Err(PickError::InvalidSignal(
                "expected peak tokens are below input length".into(),
            ));
        }
        let mut fallback: Vec<_> = self
            .buckets
            .iter()
            .filter(|bucket| bucket.fits_upper_bounds(hard_input_tokens, hard_peak_tokens))
            .collect();
        fallback.sort_by_key(|bucket| {
            let penalty = self.slo_penalty(bucket, ttft_ms, tokens_per_second);
            (
                penalty,
                std::cmp::Reverse(bucket.input_capacity()),
                bucket.rank,
                &bucket.id,
            )
        });
        Ok(fallback)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policies_reorg::power_of_two::PowerOfTwoPolicy;
    use crate::state::load_monitor::engine_reported_load::EngineReportedLoadTable;

    /// A bucket whose group policy reads no tokens, so only the bucket's own
    /// length fields can make it token-hungry.
    fn load_only_bucket(id: &str) -> Bucket {
        let policy: Arc<dyn Policy> =
            Arc::new(PowerOfTwoPolicy::new(EngineReportedLoadTable::new()));
        Bucket::new(id, BucketGroups::Plain(EngineGroup::new(policy)))
    }

    /// `reorg::chat_completions` gates request tokenization on this predicate, so
    /// every length field [`Bucket::fits`] reads has to keep it true. Drop one and
    /// a length-bounded bucket would silently select on the request-size estimate
    /// that [`crate::server::routes::chat`] falls back to without tokens.
    #[test]
    fn a_bucket_needs_tokens_for_every_length_field_it_selects_on() {
        type Mutate = fn(&mut Bucket);
        assert!(
            !load_only_bucket("b").needs_request_tokens(),
            "a load-only bucket selects on nothing that needs tokens"
        );
        for (field, mutate) in [
            (
                "limits.min",
                (|b: &mut Bucket| b.limits.min = Some(1)) as Mutate,
            ),
            ("limits.max", |b: &mut Bucket| b.limits.max = Some(1)),
            ("max_context_tokens", |b: &mut Bucket| {
                b.max_context_tokens = Some(1)
            }),
        ] {
            let mut bucket = load_only_bucket("b");
            mutate(&mut bucket);
            assert!(bucket.needs_request_tokens(), "{field}");
        }
    }

    /// One bounded bucket makes every request to the model tokenize: the bucket is
    /// chosen from the token count, so it cannot be known to be irrelevant first.
    #[test]
    fn a_resolver_needs_tokens_when_any_bucket_does() {
        let mut bounded = load_only_bucket("bounded");
        bounded.limits.max = Some(1);
        assert!(!BucketResolver::new(vec![load_only_bucket("a")])
            .unwrap()
            .needs_request_tokens());
        assert!(BucketResolver::new(vec![load_only_bucket("a"), bounded])
            .unwrap()
            .needs_request_tokens());
    }

    #[test]
    fn heuristic_estimate_steers_to_larger_bucket_without_hard_rejecting() {
        let bucket = |id: &str, max_ctx: u64| {
            let mut b = load_only_bucket(id);
            b.max_context_tokens = Some(max_ctx);
            b
        };

        // Single 2048 bucket: heuristic overestimate (3223) must fall back to
        // hard text count (24 + 16 = 40) instead of rejecting with empty list.
        let single = BucketResolver::new(vec![bucket("medium", 2048)]).unwrap();
        let chosen = single
            .resolve_with_heuristic(3207, Some(3223), 24, Some(40), None, None)
            .unwrap();
        assert_eq!(
            chosen.iter().map(|b| b.id.as_str()).collect::<Vec<_>>(),
            vec!["medium"]
        );

        // 2048 + 8192 buckets: heuristic steers directly to 8192.
        let two = BucketResolver::new(vec![bucket("medium", 2048), bucket("large", 8192)]).unwrap();
        let chosen = two
            .resolve_with_heuristic(3207, Some(3223), 24, Some(40), None, None)
            .unwrap();
        assert_eq!(
            chosen.iter().map(|b| b.id.as_str()).collect::<Vec<_>>(),
            vec!["large"]
        );

        // 1024 + 2048 buckets: heuristic exceeds both, fallback prefers 2048 before 1024.
        let capped =
            BucketResolver::new(vec![bucket("small", 1024), bucket("medium", 2048)]).unwrap();
        let chosen = capped
            .resolve_with_heuristic(3207, Some(3223), 24, Some(40), None, None)
            .unwrap();
        assert_eq!(
            chosen.iter().map(|b| b.id.as_str()).collect::<Vec<_>>(),
            vec!["medium", "small"]
        );

        // Genuinely oversized text (hard_peak = 3000 > 2048) is still rejected.
        let rejected = capped
            .resolve_with_heuristic(3207, Some(3223), 2984, Some(3000), None, None)
            .unwrap();
        assert!(rejected.is_empty());

        // Single bucket with `limits.min = 1024, max_context_tokens = 2048`:
        // heuristic (4104) exceeds max and text-only (8) is below min, yet the
        // true image request (e.g. 1450 tokens) fits. Fallback checks upper
        // bounds only so the bucket is retained instead of returning 400.
        let mut ranged = bucket("ranged", 2048);
        ranged.limits.min = Some(1024);
        let ranged_resolver = BucketResolver::new(vec![ranged]).unwrap();
        let chosen = ranged_resolver
            .resolve_with_heuristic(4104, Some(4120), 8, Some(24), None, None)
            .unwrap();
        assert_eq!(
            chosen.iter().map(|b| b.id.as_str()).collect::<Vec<_>>(),
            vec!["ranged"]
        );
    }
}
