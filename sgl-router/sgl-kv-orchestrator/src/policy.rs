// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Selection and admission do not change the worker chosen for inference.

use crate::{
    ingress::ControlError, models::PrefixTarget, protocol::*, session_index::storage_pages,
};

pub(super) fn validate(request: &Request) -> Result<(), ControlError> {
    if request.delay_ms.is_some()
        || request
            .ttl_ms
            .is_some_and(|ttl| !(1..=MAX_TIME_MS).contains(&ttl))
        || request
            .timeout_ms
            .is_some_and(|ttl| !(1..=MAX_TIME_MS).contains(&ttl))
        || request
            .ttl_seconds
            .is_some_and(|ttl| !(ttl > 0.0 && ttl <= MAX_TTL_SECONDS))
        || request.revision.is_some_and(|rev| rev > MAX_INTEGER)
        || request
            .input_ids
            .as_ref()
            .is_some_and(|ids| ids.len() > MAX_SCOPE_TOKENS)
    {
        return Err(ControlError::InvalidPayload(
            "invalid duration, revision or token count".into(),
        ));
    }
    Ok(())
}

pub(super) fn supports(request: &Requirements, receiver: &Registration) -> bool {
    let matches = |location: &Option<Location>, tier: &Option<String>| {
        location.as_ref().is_none_or(|location| {
            tier.as_ref() == Some(&location.tier)
                && location.engine_id.is_none()
                && location
                    .backend
                    .as_ref()
                    .is_none_or(|name| name == &receiver.backend)
                && location
                    .backend_namespace
                    .as_ref()
                    .is_none_or(|pool| pool == &receiver.domain.pool)
        })
    };
    let tiers = &receiver.tiers;
    request.priority.is_none()
        && request
            .required_protection
            .as_ref()
            .is_none_or(|kind| tiers.protection.as_ref() == Some(kind))
        && matches(&request.location, &tiers.location)
        && matches(&request.source, &tiers.source)
        && matches(&request.destination, &tiers.destination)
}

pub(super) fn pages(mut prefix: PrefixTarget, request_end: Option<usize>) -> Vec<String> {
    let page = prefix.compatibility.page_size as usize;
    let mut hashes = prefix.page_hashes.take().unwrap_or_else(|| {
        storage_pages(
            prefix.token_ids.as_deref().unwrap_or_default(),
            page,
            prefix.compatibility.cache_salt.as_deref(),
        )
    });
    if let Some(end) = request_end {
        hashes.truncate(end / page);
    }
    hashes
}

pub(super) fn component_pages(pages: &[String], window: usize) -> &[String] {
    if window == 0 {
        pages
    } else {
        &pages[pages.len().saturating_sub(window)..]
    }
}
