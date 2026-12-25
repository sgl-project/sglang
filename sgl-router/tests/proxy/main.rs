// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Full HTTP proxy integration tests.
//!
//! Each submodule spins up the router via `build_router(AppContext)` and
//! drives real requests through a `common::mock_worker::MockWorker`
//! backend. For component-scope tests that don't need the router, see
//! `tests/component/`.

mod common;

mod api_only_startup;
mod bucket_routing;
mod cache_aware_input_ids;
mod chat_routing;
mod dp_rank_routing;
mod embeddings_routing;
mod external_indexer_routing;
mod failover;
mod generate_routing;
mod graceful_shutdown;
mod grpc_routing;
mod h2c_forward;
mod header_forwarding;
mod inbound_h2c;
mod messages_api;
mod mm_prefetch;
mod openai_generate;
mod pd_bootstrap_injection;
mod pd_pool_isolation;
mod pd_protocol_binding;
mod radix_tree_routing;
mod reorg_launch;
mod rerank_routing;
mod responses_api;
mod retry;
mod roundrobin_input_ids;
mod sampling_overrides;
mod shared_prefill_admission;
mod static_worker_lifecycle;
mod sticky_input_ids;
mod sticky_routing;
mod timeout;
