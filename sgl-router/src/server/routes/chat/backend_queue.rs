// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use super::forward::SelectedWorkers;
use crate::discovery::{ModelId, WorkerId};
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use crate::server::weighted_queue::{QueueError, QueuePermit, QueueReadiness};
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::Notify;

struct Slot {
    selected: Option<Result<SelectedWorkers, ApiError>>,
    committed: bool,
    retry_at: tokio::time::Instant,
}

fn capacity_error(error: &ApiError) -> bool {
    matches!(
        error,
        ApiError::NoHealthyWorkers { .. }
            | ApiError::NoPrefillWorkersAvailable { .. }
            | ApiError::NoDecodeWorkersAvailable { .. }
            | ApiError::PolicySelectionFailed { .. }
    )
}

pub(super) async fn admit_and_select<S, F>(
    ctx: &AppContext,
    model: &ModelId,
    tenant: Option<&str>,
    weight: u8,
    body_bytes: usize,
    start: Instant,
    mut select: S,
) -> Result<(QueuePermit, SelectedWorkers), ApiError>
where
    S: FnMut(Vec<WorkerId>) -> F,
    F: Future<Output = Result<SelectedWorkers, ApiError>>,
{
    let queue = ctx.weighted_queue.as_ref().ok_or_else(|| {
        ApiError::Internal(anyhow::anyhow!(
            "backend admission requires a weighted queue"
        ))
    })?;
    let backend = ctx.backend_capacity.as_ref().ok_or_else(|| {
        ApiError::Internal(anyhow::anyhow!(
            "backend admission requires backend capacity"
        ))
    })?;
    let deadline = start
        .checked_add(ctx.request_budget())
        .map(tokio::time::Instant::from_std)
        .ok_or(QueueError::Timeout)?;
    let slot = Arc::new(Mutex::new(Slot {
        selected: None,
        committed: false,
        retry_at: tokio::time::Instant::now(),
    }));
    let notify = Arc::new(Notify::new());
    let ready = {
        let slot = slot.clone();
        let notify = notify.clone();
        let backend = backend.clone();
        let model = model.clone();
        Arc::new(move || {
            let mut slot = slot.lock().unwrap();
            if slot.committed {
                return QueueReadiness::Ready;
            }
            match slot.selected.as_mut() {
                Some(Ok(workers)) => {
                    if let Some(reserved) =
                        backend.try_reserve(&workers.prefill, workers.decode.as_ref())
                    {
                        workers.reserved_prefill = Some(reserved.prefill);
                        workers.reserved_decode = reserved.decode;
                        slot.committed = true;
                        return QueueReadiness::Ready;
                    }
                }
                Some(Err(_)) => {
                    slot.committed = true;
                    return QueueReadiness::Ready;
                }
                None => {}
            }
            // All queued requests share this model's worker pool.
            if !backend.has_capacity(&model) {
                return QueueReadiness::Pending;
            }
            if tokio::time::Instant::now() >= slot.retry_at {
                notify.notify_one();
                return QueueReadiness::Pending;
            }
            QueueReadiness::Blocked
        }) as Arc<dyn Fn() -> QueueReadiness + Send + Sync>
    };
    backend.start_polling(queue);
    let admission = queue.acquire_for_when(tenant, weight, body_bytes, deadline, Some(ready));
    tokio::pin!(admission);
    loop {
        tokio::select! {
            biased;
            admitted = &mut admission => {
                let permit = admitted?;
                let selected = slot.lock().unwrap().selected.take().ok_or_else(|| {
                    ApiError::Internal(anyhow::anyhow!("backend admission omitted worker selection"))
                })??;
                return Ok((permit, selected));
            }
            _ = notify.notified() => {}
        }
        let selection = select(backend.blocked_workers(model));
        tokio::pin!(selection);
        let selected = tokio::select! {
            biased;
            admitted = &mut admission => {
                let permit = admitted?;
                let selected = slot.lock().unwrap().selected.take().ok_or_else(|| {
                    ApiError::Internal(anyhow::anyhow!("backend admission omitted worker selection"))
                })??;
                return Ok((permit, selected));
            }
            selected = &mut selection => selected,
        };
        {
            let mut slot = slot.lock().unwrap();
            // A concurrent capacity refresh may already have committed the old selection.
            if !slot.committed {
                if selected.as_ref().err().is_some_and(capacity_error) {
                    slot.selected = None;
                } else {
                    slot.selected = Some(selected);
                }
                slot.retry_at = tokio::time::Instant::now() + backend.poll_interval();
            }
        }
        // Queue callbacks acquire the slot; release it before entering the queue.
        queue.refresh_dispatch();
    }
}

pub(super) async fn select_for_retry<S, F>(
    ctx: &AppContext,
    start: Instant,
    model: &ModelId,
    mut select: S,
) -> Result<SelectedWorkers, ApiError>
where
    S: FnMut(Vec<WorkerId>) -> F,
    F: Future<Output = Result<SelectedWorkers, ApiError>>,
{
    let Some(backend) = ctx.backend_capacity.as_ref() else {
        return select(Vec::new()).await;
    };
    let deadline = start
        .checked_add(ctx.request_budget())
        .map(tokio::time::Instant::from_std)
        .ok_or(QueueError::Timeout)?;
    let attempt = async {
        loop {
            if backend.has_capacity(model) {
                match select(backend.blocked_workers(model)).await {
                    Ok(mut workers) => {
                        if let Some(reserved) =
                            backend.try_reserve(&workers.prefill, workers.decode.as_ref())
                        {
                            workers.reserved_prefill = Some(reserved.prefill);
                            workers.reserved_decode = reserved.decode;
                            return Ok(workers);
                        }
                    }
                    Err(error) if capacity_error(&error) => {}
                    Err(error) => return Err(error),
                }
            }
            tokio::time::sleep(backend.poll_interval()).await;
        }
    };
    tokio::time::timeout_at(deadline, attempt)
        .await
        .map_err(|_| ApiError::from(QueueError::Timeout))?
}
