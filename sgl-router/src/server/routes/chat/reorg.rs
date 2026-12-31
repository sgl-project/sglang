// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::forward::SelectedWorkers;
use super::preparation::PreparedRequest;
use super::{
    nonempty_header, parse_optional_positive_f64_header, parse_optional_positive_u64_header,
    record_prefill_route, X_SGL_TPS_SLO, X_SGL_TTFT_SLO_MS,
};
use crate::buckets_reorg::{BucketGroups, BucketRequest, BucketResolver, SloPreference};
use crate::config::DpRankPolicy;
use crate::discovery::{ModelId, WorkerId};
use crate::policies_reorg::{PickError, Stage};
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use axum::http::HeaderMap;

/// Bucket-first selection used when `AppContext::chat_routing` is reorg.
pub(super) async fn select_workers(
    ctx: &AppContext,
    resolver: &BucketResolver,
    request: &PreparedRequest,
    headers: &HeaderMap,
    excluded: &[WorkerId],
) -> Result<SelectedWorkers, ApiError> {
    let input_tokens = request.sequence_token_count as u64;
    if request
        .output_tokens
        .is_some_and(|output| input_tokens.checked_add(output).is_none())
    {
        return Err(ApiError::BadRequest(
            "input and output token counts overflow".into(),
        ));
    }
    let expected_peak_tokens = request.expected_peak_sequence_tokens;

    let ttft_ms = if resolver.ttft_slo != SloPreference::Disabled {
        parse_optional_positive_u64_header(headers, &X_SGL_TTFT_SLO_MS, "TTFT SLO")?
    } else {
        None
    };
    let tokens_per_second = if resolver.tps_slo != SloPreference::Disabled {
        parse_optional_positive_f64_header(headers, &X_SGL_TPS_SLO, "TPS SLO")?
    } else {
        None
    };
    let buckets = resolver
        .resolve(
            input_tokens,
            expected_peak_tokens,
            ttft_ms,
            tokens_per_second,
        )
        .map_err(|error| selection_error(error, &request.model, None))?;
    if buckets.is_empty() {
        return Err(selection_error(
            PickError::NoMatchingBucket,
            &request.model,
            None,
        ));
    }
    let mut prefix = crate::policies_reorg::cache_aware::PrefixMemo::default();
    prefix.reserve_cold_guards = true;
    prefix.allow_cold_dp_striping = ctx.config.model.dp_aware
        && ctx.config.model.dp_rank_policy == DpRankPolicy::RoundRobin
        && request.accepts_dp_rank()
        && !request.fans_out;
    let bucket_request = BucketRequest {
        prefix: Some(&prefix),
        model: &request.model,
        input_tokens,
        total_input_tokens: request.input_token_count as u64,
        expected_peak_tokens,
        token_ids: request.tokens.as_ref().map(|tokens| tokens.ids.as_slice()),
        cache_namespace: &request.cache_namespace,
        session_key: ctx
            .config
            .model
            .affinity
            .as_ref()
            .and_then(|config| nonempty_header(headers, &config.session_id_header)),
        routing_key: ctx
            .config
            .model
            .sticky
            .as_ref()
            .and_then(|config| nonempty_header(headers, &config.header_name)),
        excluded,
    };
    let mut rejections: Option<Vec<_>> = None;
    let mut rejected_stage = None;
    let mut missing_stage = None;
    for bucket in buckets {
        let kimi_media_key = if matches!(&bucket.groups, BucketGroups::Pd { prefill, .. }
            if prefill.policy.needs_request_tokens())
        {
            *prefix.kimi_media_key.get_or_init(|| {
                let config = &ctx.config.model;
                if ctx.radix_tree_prefix_provider.is_some()
                    && config
                        .cache_aware
                        .as_ref()
                        .is_some_and(|cache| cache.media_affinity_ttl_ms > 0)
                    && config
                        .affinity
                        .as_ref()
                        .is_none_or(|config| config.allows_placement_only())
                {
                    request.kimi_image_key(ctx.preprocessor.tokenizers())
                } else {
                    None
                }
            })
        } else {
            None
        };
        match bucket.pick_engines(&ctx.registry, &bucket_request).await {
            Ok(picks) => {
                record_prefill_route(
                    ctx,
                    prefix.local_signal().as_deref(),
                    &picks.prefill.engine.url,
                );
                // Dispatch only after this bucket supplies the entire plain or PD selection.
                let cold_reservation = prefix
                    .take_cold_reservation()
                    .filter(|r| r.worker_id == picks.prefill.engine.id);
                return Ok(SelectedWorkers {
                    cold_prefill_dp_rank: cold_reservation
                        .as_ref()
                        .and_then(|r| r.rank.as_ref().map(|(rank, _)| *rank as usize)),
                    cold_reservation,
                    prefill: picks.prefill.engine,
                    decode: picks.decode.map(|pick| pick.engine),
                    track_dispatch_timestamps: false,
                    kimi_media_key,
                });
            }
            Err((stage, error)) => {
                drop(prefix.take_cold_reservation());
                tracing::debug!(bucket = %bucket.id, ?stage, %error, "bucket selection failed");
                if matches!(
                    error,
                    PickError::NoAdmissibleEngine(_) | PickError::AdmissionRejected(_)
                ) {
                    // After the first rejection, None means multiple stages rejected.
                    if rejections.is_none() {
                        rejected_stage = Some(stage);
                    } else if rejected_stage != Some(stage) {
                        rejected_stage = None;
                    }
                }
                match error {
                    PickError::NoCandidates => missing_stage = Some(stage),
                    PickError::NoAdmissibleEngine(reasons) => {
                        rejections.get_or_insert_with(Vec::new).extend(reasons);
                    }
                    PickError::AdmissionRejected(reason) => {
                        rejections.get_or_insert_with(Vec::new).push(reason);
                    }
                    error => return Err(selection_error(error, &request.model, Some(stage))),
                }
            }
        }
    }
    // Preserve admission exhaustion even if a later bucket has no candidates.
    let error = match rejections {
        Some(reasons) => {
            ctx.metrics.record_admission_exhausted(
                rejected_stage,
                reasons.iter().any(|r| r.reason == "max_waiting_requests"),
            );
            PickError::NoAdmissibleEngine(reasons)
        }
        None => PickError::NoCandidates,
    };
    Err(selection_error(error, &request.model, missing_stage))
}

fn selection_error(error: PickError, model: &ModelId, stage: Option<Stage>) -> ApiError {
    tracing::warn!(%model, ?stage, %error, "reorg selection failed");
    match error {
        PickError::NoMatchingBucket => {
            ApiError::BadRequest("no bucket supports the requested token length".into())
        }
        PickError::NoCandidates => match stage {
            Some(Stage::Prefill) => ApiError::NoPrefillWorkersAvailable {
                model: model.0.clone(),
            },
            Some(Stage::Decode) => ApiError::NoDecodeWorkersAvailable {
                model: model.0.clone(),
            },
            _ => ApiError::NoHealthyWorkers {
                model: model.0.clone(),
            },
        },
        PickError::NoAdmissibleEngine(_) | PickError::AdmissionRejected(_) => {
            ApiError::PolicySelectionFailed {
                model: model.0.clone(),
            }
        }
        error => ApiError::Internal(error.into()),
    }
}
