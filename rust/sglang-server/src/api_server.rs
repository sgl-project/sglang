//! API server (axum / tokio). I/O-bound; own pinned multi-thread runtime. The
//! transport-neutral [`handlers::CoreHandle`] is the shared entry into the runtime
//! pipeline; `http` and `grpc` are the wire adapters on top of it. Generation
//! handlers render semantic core events as unary JSON, SSE, or gRPC frames;
//! control handlers serialize typed core results such as server metadata.
pub(crate) mod anthropic;
pub(crate) mod core;
mod disaggregation;
pub(crate) mod grpc;
pub(crate) mod handlers;
pub(crate) mod http;
mod load_snapshot;
#[cfg(test)]
pub(crate) use load_snapshot::test_support::SnapshotFile;
mod log;
pub(crate) mod ollama;
pub(crate) mod responses;
