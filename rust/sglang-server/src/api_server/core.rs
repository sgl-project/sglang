//! What the transport-neutral handlers (`api_server::handlers`) are built from:
//! the error categories, the semantic [`CoreEvent`]s and their rendering into
//! the generated `api.v1` response types, the DP-rank fan-out and its peers,
//! media prefetch, and a model package's admission check and abort hook.
//! Deliberately knows nothing about Axum, SSE framing, or Tonic.

mod abort_hook;
mod drain;
mod error;
pub(crate) mod fanout;
pub(crate) mod flat_top_logprobs;
mod frame;
mod metrics;
mod peer;
pub(crate) mod prefetch;
mod request_log;
mod validator;

pub(crate) use crate::utils::inflight::InFlight;
pub use abort_hook::AbortHook;
pub(crate) use drain::{DEFAULT_PD_QUIESCENCE_TIMEOUT, DrainEnd, DrainState};
pub(crate) use error::{CoreError, CoreErrorKind, STREAM_INVALID_REQUEST_ERROR};
#[cfg(test)]
pub(crate) use frame::frame_metadata_case;
pub(crate) use frame::{CoreEvent, CoreOutput, HealthStatus};
pub use metrics::{ExtensionCounter, ExtensionHistogram};
pub(crate) use metrics::{
    ExtensionGauge, FLUSH_INTERVAL, FrontendMetrics, RequestMetrics, queue_len,
};
pub(crate) use peer::{FORWARD_PEER_PATH, PEER_TOKEN_HEADER, own_peer_token, peer_endpoints};
pub(crate) use request_log::{
    BodySnapshot, DumpedResponse, LoggedHeaders, OpenAiRequest, RawBody, ReceivedAs, RequestDump,
    RequestLog, RequestLogControl, RequestRecord, flush_request_log,
};
pub use validator::GenerateValidator;
#[cfg(test)]
pub(crate) use validator::TopLogprobsCap;
