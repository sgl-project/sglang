// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Adapter from the Router's worker registry to session KV orchestration.

use std::sync::Arc;

pub use sgl_kv_orchestrator::{ControlError, KvContext, OrchestrationConfig, Runtime};

use crate::{
    discovery::{ModelId, WorkerMode},
    workers::WorkerRegistry,
};

pub(crate) async fn start(
    config: OrchestrationConfig,
    registry: Arc<WorkerRegistry>,
    model: ModelId,
) -> anyhow::Result<Arc<Runtime>> {
    Runtime::start(config, move || {
        let mut workers = registry.healthy_workers_for(&model);
        workers.retain(|worker| matches!(worker.mode(), WorkerMode::Plain | WorkerMode::Prefill));
        workers.sort_by(|left, right| {
            left.router_inflight_load()
                .cmp(&right.router_inflight_load())
                .then_with(|| left.id.0.cmp(&right.id.0))
        });
        workers
            .into_iter()
            .map(|worker| worker.url.clone())
            .collect()
    })
    .await
}
