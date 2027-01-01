// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Shared test harness re-exports.

pub mod cache_aware_fixture;
pub mod grpc_engine;
pub mod mock_worker;
pub mod streaming;

#[allow(dead_code)] // not every test file inspects forwarded rids
pub fn is_engine_shaped_rid(rid: &str) -> bool {
    rid.len() == 32
        && rid
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// Workers share the checkpoint defaults and serve chat on their own OpenAI
/// endpoint. Requesting output IDs is one deployment setting that requires it.
pub fn chat_worker_profile() -> sgl_router::workers::EngineProfile {
    sgl_router::workers::EngineProfile {
        openai: Some(std::sync::Arc::new(
            sglang_processor::openai::OpenAiSettings {
                return_output_ids: true,
                ..Default::default()
            },
        )),
        ..sgl_router::workers::WireProtocol::default().into()
    }
}
