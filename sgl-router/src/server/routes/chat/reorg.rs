// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::forward::SelectedWorkers;
use super::preparation::PreparedRequest;
use super::{
    nonempty_header, parse_optional_positive_f64_header, parse_optional_positive_u64_header,
    record_prefill_route, X_SGL_TPS_SLO, X_SGL_TTFT_SLO_MS,
};
use crate::buckets_reorg::{Bucket, BucketRequest, BucketResolver, SloPreference};
use crate::discovery::{ModelId, WorkerId};
use crate::policies::PrefixLookupResult;
use crate::policies_reorg::{PickError, Stage};
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use axum::http::HeaderMap;
use sgl_kv_indexer::PrefixOutcome;
use std::collections::HashSet;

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
    let prefix = crate::policies_reorg::cache_aware::PrefixMemo::default();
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
    let mut missing_stage = None;
    let mut gated = false;
    for bucket in buckets {
        // A bucket with `max_uncached_tokens` is tried only while the work its first
        // stage would still prefill is within the bound. The lookup happens only for
        // a bucket actually tried, and the pick below reuses it through the memo.
        if let Some(max) = bucket.max_uncached_tokens {
            let uncached = uncached_tokens(ctx, bucket, &bucket_request)
                .await
                .map_err(|(stage, error)| selection_error(error, &request.model, Some(stage)))?;
            // No first-stage engine to choose: let the pick report it (503), so an
            // outage is not mistaken for a request no bucket can take (400).
            if let Some(uncached) = uncached.filter(|uncached| !bucket.admits_uncached(*uncached)) {
                tracing::debug!(bucket = %bucket.id, uncached, max, "bucket above max_uncached_tokens");
                gated = true;
                continue;
            }
        }
        match bucket.pick_engines(&ctx.registry, &bucket_request).await {
            Ok(picks) => {
                record_prefill_route(
                    ctx,
                    prefix.local_signal().as_deref(),
                    &picks.prefill.engine.url,
                );
                // Dispatch only after this bucket supplies the entire plain or PD selection.
                return Ok(SelectedWorkers {
                    prefill: picks.prefill.engine,
                    decode: picks.decode.map(|pick| pick.engine),
                    track_dispatch_timestamps: false,
                });
            }
            Err((stage, error)) => {
                tracing::debug!(bucket = %bucket.id, ?stage, %error, "bucket selection failed");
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
        Some(reasons) => PickError::NoAdmissibleEngine(reasons),
        // Every bucket that fits the length was above its uncached bound.
        None if gated && missing_stage.is_none() => PickError::NoMatchingBucket,
        None => PickError::NoCandidates,
    };
    Err(selection_error(error, &request.model, missing_stage))
}

/// New prefill work `request` would put on `bucket`'s first stage: its prompts
/// minus the deepest prefix of the longest one that an engine the pick may choose
/// holds. The signal comes from that group's cache source through the request's
/// memo. Without a signal (no tokens, index unavailable) nothing counts as cached;
/// a query the index rejects fails, as it would in the group's pick. `None` when
/// the pick has no first-stage engine to choose; then nothing is looked up.
async fn uncached_tokens(
    ctx: &AppContext,
    bucket: &Bucket,
    request: &BucketRequest<'_>,
) -> Result<Option<u64>, (Stage, PickError)> {
    let urls = bucket.first_stage_urls(&ctx.registry, request);
    if urls.is_empty() {
        return Ok(None);
    }
    let (group, stage) = bucket.first_stage();
    let signal = match (group.policy.cache_source(), request.prefix) {
        (Some(source), Some(memo)) => memo
            .signal(source, request.token_ids, request.cache_namespace)
            .await
            .map_err(|error| (stage, error))?,
        _ => None,
    };
    Ok(Some(uncached_on(
        signal.as_deref(),
        &urls,
        request.input_tokens,
        request.total_input_tokens,
    )))
}

/// `total` prompt tokens minus the cached part of the longest prompt (`input`
/// tokens): the deepest prefix any engine in `urls` holds. No signal, no match
/// among `urls` or no query blocks leave all of `total` uncached.
pub(super) fn uncached_on(
    signal: Option<&PrefixLookupResult>,
    urls: &HashSet<String>,
    input: u64,
    total: u64,
) -> u64 {
    let total = total.max(input);
    let Some(PrefixLookupResult {
        outcome: PrefixOutcome::Matched { matches, .. },
        query_blocks,
        ..
    }) = signal.filter(|signal| signal.query_blocks > 0)
    else {
        return total;
    };
    let query_blocks = *query_blocks as u64;
    let blocks = matches
        .iter()
        .filter(|entry| urls.contains(&entry.address))
        .map(|entry| u64::from(entry.matched_prefix_blocks).min(query_blocks))
        .max()
        .unwrap_or(0);
    total - input.saturating_mul(blocks) / query_blocks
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

#[cfg(test)]
mod uncached_tests {
    use super::*;
    use sgl_kv_indexer::PrefixMatch;

    fn signal(query_blocks: usize, holders: &[(&str, u32)]) -> PrefixLookupResult {
        PrefixLookupResult {
            outcome: PrefixOutcome::Matched {
                matches: holders
                    .iter()
                    .map(|(url, blocks)| PrefixMatch {
                        address: (*url).into(),
                        matched_prefix_blocks: *blocks,
                        worker_id: (*url).into(),
                    })
                    .collect(),
                best_prefix_blocks: holders.iter().map(|(_, b)| *b).max().unwrap_or(0),
            },
            query_blocks,
            pending_winners: Vec::new(),
            block_hashes: None,
            media_hashes: None,
            media_winners: Vec::new(),
        }
    }

    fn urls(list: &[&str]) -> HashSet<String> {
        list.iter().map(|u| (*u).to_string()).collect()
    }

    #[test]
    fn uncached_counts_only_the_buckets_own_engines() {
        // 100 blocks of a 100_000-token prompt; the short pool holds 95, the long pool 10.
        let s = signal(100, &[("http://short-1", 95), ("http://long-1", 10)]);
        assert_eq!(
            uncached_on(
                Some(&s),
                &urls(&["http://short-1", "http://short-2"]),
                100_000,
                100_000
            ),
            5_000
        );
        assert_eq!(
            uncached_on(Some(&s), &urls(&["http://long-1"]), 100_000, 100_000),
            90_000
        );
        assert_eq!(
            uncached_on(Some(&s), &urls(&["http://nobody"]), 100_000, 100_000),
            100_000
        );
    }

    #[test]
    fn uncached_is_the_full_input_without_a_usable_signal() {
        assert_eq!(uncached_on(None, &urls(&["http://a"]), 42, 42), 42);
        let empty = PrefixLookupResult {
            outcome: PrefixOutcome::Empty,
            query_blocks: 10,
            pending_winners: Vec::new(),
            block_hashes: None,
            media_hashes: None,
            media_winners: Vec::new(),
        };
        assert_eq!(uncached_on(Some(&empty), &urls(&["http://a"]), 42, 42), 42);
        let no_blocks = signal(0, &[("http://a", 3)]);
        assert_eq!(
            uncached_on(Some(&no_blocks), &urls(&["http://a"]), 42, 42),
            42
        );
        // A depth past the query (stale tree) is capped at the whole prompt.
        let over = signal(4, &[("http://a", 9)]);
        assert_eq!(uncached_on(Some(&over), &urls(&["http://a"]), 400, 400), 0);
    }

    #[test]
    fn uncached_counts_every_prompt_of_a_batch() {
        // 8 prompts of 50k (400k in all); an engine holds 48k of the longest.
        let s = signal(50, &[("http://short-1", 48)]);
        let short = urls(&["http://short-1"]);
        assert_eq!(uncached_on(Some(&s), &short, 50_000, 50_000), 2_000);
        assert_eq!(uncached_on(Some(&s), &short, 50_000, 400_000), 352_000);
        // A total below the longest prompt never undercounts it.
        assert_eq!(uncached_on(None, &short, 50_000, 10), 50_000);
    }
}
