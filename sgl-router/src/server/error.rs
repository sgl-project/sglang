// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use axum::http::{HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;
use thiserror::Error;

pub const X_ROUTER_ERROR_CODE: HeaderName = HeaderName::from_static("x-router-error-code");

/// Original worker status when a failed prefill or incomplete body becomes a router 502.
/// Absent when no upstream response arrived or its status was forwarded unchanged.
pub const X_ROUTER_UPSTREAM_STATUS: HeaderName =
    HeaderName::from_static("x-router-upstream-status");

/// Coarse failure class for a router-originated error. The router's HTTP status
/// is a pure function of the class, so two conditions that mean the same thing
/// — e.g. a per-request timeout and a stale-deadline cancel — can never drift to
/// different status codes. The *precise* condition travels in
/// `x-router-error-code` (see [`ApiError::error_code`]): a gateway in front
/// converts on that header (the authoritative signal), while the status stays a
/// self-sufficient HTTP-honest default for a direct caller. The class never
/// contradicts the precise code — it only generalizes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ErrorClass {
    /// 400 — request rejected at ingress as malformed / invalid.
    BadRequest,
    /// 429 — admission capacity is exhausted.
    Overloaded,
    /// 401 — the request lacks a valid credential for a protected route.
    Unauthorized,
    /// 404 — requested model / resource not found.
    NotFound,
    /// 409 — request conflicts with current resource state.
    Conflict,
    /// 502 — a selected worker failed to return a usable response (unreachable,
    /// or started a response then dropped the body).
    Upstream,
    /// 503 — the router had no worker to dispatch to, or declined to.
    NoTarget,
    /// 504 — the router gave up waiting (any timeout / deadline).
    Timeout,
    /// 501 — the path names a feature this router does not provide yet.
    NotImplemented,
    /// 500 — internal router fault.
    Internal,
}

impl ErrorClass {
    fn status(self) -> StatusCode {
        match self {
            ErrorClass::BadRequest => StatusCode::BAD_REQUEST,
            ErrorClass::Overloaded => StatusCode::TOO_MANY_REQUESTS,
            ErrorClass::Unauthorized => StatusCode::UNAUTHORIZED,
            ErrorClass::NotFound => StatusCode::NOT_FOUND,
            ErrorClass::Conflict => StatusCode::CONFLICT,
            ErrorClass::Upstream => StatusCode::BAD_GATEWAY,
            ErrorClass::NoTarget => StatusCode::SERVICE_UNAVAILABLE,
            ErrorClass::Timeout => StatusCode::GATEWAY_TIMEOUT,
            ErrorClass::NotImplemented => StatusCode::NOT_IMPLEMENTED,
            ErrorClass::Internal => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

/// The inverse of `into_grpc_status`, close to gRPC's HTTP status mapping.
fn grpc_error_class(code: tonic::Code) -> ErrorClass {
    use tonic::Code;
    match code {
        Code::InvalidArgument | Code::OutOfRange | Code::FailedPrecondition => {
            ErrorClass::BadRequest
        }
        Code::NotFound => ErrorClass::NotFound,
        Code::ResourceExhausted => ErrorClass::NoTarget,
        Code::DeadlineExceeded => ErrorClass::Timeout,
        _ => ErrorClass::Upstream,
    }
}

#[derive(Debug, Error)]
pub enum ApiError {
    #[error("{0}")]
    Queue(#[from] crate::server::weighted_queue::QueueError),
    #[error("bad request: {0}")]
    BadRequest(String),

    #[error("model not found: {0}")]
    ModelNotFound(String),

    #[error(transparent)]
    WorkerControl(#[from] crate::workers::control::WorkerControlError),

    /// A request refused by the fleet-wide sampling contract
    /// (`--override-sampling-params` under `--sampling-param-conflict
    /// reject`).
    ///
    /// Distinct from [`Self::BadRequest`] on purpose: rolling a contract out
    /// across a fleet turns previously-served client traffic into 400s, and
    /// the operator's first question is how much and on which parameter.
    /// Folded into `bad_request` that is unanswerable — the code would be the
    /// same one malformed JSON and a missing `model` field already emit.
    /// `param` is a `&'static str` from
    /// [`crate::config::SamplingField::wire_name`], which keeps it usable as a
    /// bounded metric label.
    #[error("{param} violates this deployment's sampling contract: {detail}")]
    SamplingContract { param: &'static str, detail: String },

    /// Could not reach the upstream worker (connect refused, DNS, TLS, request
    /// build error). `source` captures the full anyhow chain for server-side
    /// logging; clients see a generic message.
    ///
    /// `worker` is the typed `reqwest::Url` so we don't re-stringify a value
    /// that is already a `Url` at the construction site. Rendering goes
    /// through `Display`, which produces the same canonical form as
    /// `Url::as_str()`.
    #[error("upstream unreachable: worker {worker}")]
    UpstreamUnreachable {
        worker: reqwest::Url,
        #[source]
        source: anyhow::Error,
    },

    /// The worker started a response (status + headers received) but failed
    /// to deliver the full body — mid-body socket drop, framing error, etc.
    /// Distinct from `UpstreamUnreachable` (no reply at all) and from a
    /// well-formed non-2xx (which `Proxy` forwards verbatim with the worker's
    /// own body).
    #[error("upstream response body incomplete after status {status}")]
    UpstreamStatus { status: StatusCode },

    #[error("prefill failed before KV transfer completed")]
    PrefillFailed { status: Option<StatusCode> },

    /// Wall-clock timeout exceeded while waiting for the upstream worker's
    /// response (per-request `request_timeout`).
    ///
    /// `worker` is the typed `reqwest::Url` for the same reason as
    /// `UpstreamUnreachable`.
    #[error("upstream timed out: worker {worker}")]
    UpstreamTimeout { worker: reqwest::Url },

    /// No healthy worker is available for `model`: either none were ever
    /// registered, or every candidate's circuit breaker is open.  Clients
    /// should retry; operators should check discovery + worker health.
    #[error("no healthy workers for model {model}")]
    NoHealthyWorkers { model: String },

    /// PD-mode deployment whose prefill pool has zero healthy workers.
    /// Distinct from `NoHealthyWorkers` because the decode pool may
    /// still be healthy — the failure is pool-specific, and surfacing
    /// the distinct code lets operators alert on prefill-fleet outages
    /// independently of full-model outages.
    #[error("no prefill workers available for model {model}")]
    NoPrefillWorkersAvailable { model: String },

    /// PD-mode deployment whose decode pool has zero healthy workers.
    /// Mirror of [`Self::NoPrefillWorkersAvailable`].
    #[error("no decode workers available for model {model}")]
    NoDecodeWorkersAvailable { model: String },

    /// A request whose lifetime exceeded `stale_request_timeout` — the
    /// active-load janitor force-expired the in-flight bookkeeping
    /// AND fired the per-request cancellation token, which the chat
    /// handler `select!`-races against the upstream fetch.  When the
    /// token wins, the handler returns this variant → HTTP 504 →
    /// client sees `stale_request_expired`.
    ///
    /// Classed as [`ErrorClass::Timeout`] (→ 504), the same class as
    /// `UpstreamTimeout`: from the client's perspective both are a router-side
    /// gateway timeout. Here the upstream worker is still potentially fine — the
    /// router gave up because the per-request budget elapsed. The shared class
    /// is what keeps the two timeouts on the same status; they stay tellable
    /// apart only by `x-router-error-code`.
    #[error("stale request expired for model {model}")]
    StaleRequestExpired { model: String },

    /// The per-model policy returned `None` despite the candidate set
    /// being non-empty.  Almost always a router bug or an unsupported
    /// policy state; surfaced as 503 (not 500) so retry-on-failure clients
    /// can drain through a rotation rather than fail-fast on internal_error.
    #[error("policy selected no worker for model {model}")]
    PolicySelectionFailed { model: String },

    /// The worker's circuit breaker was open at the moment of dispatch.
    /// Surfaced post-policy-selection (race with `healthy_workers_for`);
    /// the next selection will skip this worker.
    #[error("worker circuit breaker open: {worker}")]
    BreakerOpen { worker: String },

    /// The worker URL emitted by discovery failed to parse.  Always a
    /// config / discovery-backend bug, not a transient infra issue — but
    /// from the client's perspective the worker is unreachable, so 503.
    /// The forwarder trips the circuit breaker before returning so the
    /// malformed worker drops out of subsequent selection.
    #[error("worker misconfigured: {worker}")]
    WorkerMisconfigured {
        worker: String,
        #[source]
        source: anyhow::Error,
    },

    /// An endpoint of a feature this router does not provide yet
    /// (`/v1/responses/{id}`, `/v1/loads`, ...); `path` is the request path.
    #[error("{path} is not supported by sgl-router yet")]
    UnsupportedEndpoint { path: String },

    /// A non-OK status from an engine's gRPC server, relayed to a gRPC client unchanged.
    #[error("upstream gRPC status: {0}")]
    UpstreamGrpc(tonic::Status),

    #[error("internal: {0}")]
    Internal(#[from] anyhow::Error),
}

impl ApiError {
    /// The failure class — the sole determinant of the HTTP status. Grouping by
    /// class is what makes the status non-divergent: every timeout is
    /// [`ErrorClass::Timeout`], so a per-request timeout and a stale-deadline
    /// cancel are guaranteed the same status, and no future variant can quietly
    /// pick a different one.
    fn class(&self) -> ErrorClass {
        match self {
            ApiError::Queue(error) => match error {
                crate::server::weighted_queue::QueueError::Full => ErrorClass::Overloaded,
                crate::server::weighted_queue::QueueError::Timeout => ErrorClass::Timeout,
                crate::server::weighted_queue::QueueError::Closed => ErrorClass::NoTarget,
                crate::server::weighted_queue::QueueError::InvalidWeight
                | crate::server::weighted_queue::QueueError::InvalidTenant => {
                    ErrorClass::BadRequest
                }
            },
            ApiError::BadRequest(_) => ErrorClass::BadRequest,
            ApiError::SamplingContract { .. } => ErrorClass::BadRequest,
            ApiError::ModelNotFound(_) => ErrorClass::NotFound,
            ApiError::WorkerControl(error) => match error {
                crate::workers::control::WorkerControlError::Invalid(_)
                | crate::workers::control::WorkerControlError::MissingRevision
                | crate::workers::control::WorkerControlError::InvalidRevision => {
                    ErrorClass::BadRequest
                }
                crate::workers::control::WorkerControlError::Unauthorized => {
                    ErrorClass::Unauthorized
                }
                crate::workers::control::WorkerControlError::NotFound(_) => ErrorClass::NotFound,
                crate::workers::control::WorkerControlError::Conflict { .. } => {
                    ErrorClass::Conflict
                }
                crate::workers::control::WorkerControlError::Unavailable => ErrorClass::NoTarget,
            },
            ApiError::UpstreamUnreachable { .. } => ErrorClass::Upstream,
            ApiError::UpstreamStatus { .. } | ApiError::PrefillFailed { .. } => {
                ErrorClass::Upstream
            }
            ApiError::UpstreamTimeout { .. } => ErrorClass::Timeout,
            ApiError::NoHealthyWorkers { .. } => ErrorClass::NoTarget,
            ApiError::NoPrefillWorkersAvailable { .. } => ErrorClass::NoTarget,
            ApiError::NoDecodeWorkersAvailable { .. } => ErrorClass::NoTarget,
            ApiError::StaleRequestExpired { .. } => ErrorClass::Timeout,
            ApiError::PolicySelectionFailed { .. } => ErrorClass::NoTarget,
            ApiError::BreakerOpen { .. } => ErrorClass::NoTarget,
            ApiError::WorkerMisconfigured { .. } => ErrorClass::NoTarget,
            ApiError::UnsupportedEndpoint { .. } => ErrorClass::NotImplemented,
            ApiError::UpstreamGrpc(status) => grpc_error_class(status.code()),
            ApiError::Internal(_) => ErrorClass::Internal,
        }
    }

    /// Stable, machine-readable `x-router-error-code` — the authoritative signal
    /// a gateway converts on. Distinct per condition even when two conditions
    /// share a class (and thus a status): `upstream_timeout` and
    /// `stale_request_expired` both map to 504 but stay tellable apart here.
    fn error_code(&self) -> &'static str {
        match self {
            ApiError::Queue(error) => match error {
                crate::server::weighted_queue::QueueError::Full => "weighted_queue_full",
                crate::server::weighted_queue::QueueError::Timeout => "weighted_queue_timeout",
                crate::server::weighted_queue::QueueError::Closed => "weighted_queue_unavailable",
                crate::server::weighted_queue::QueueError::InvalidWeight => {
                    "invalid_request_weight"
                }
                crate::server::weighted_queue::QueueError::InvalidTenant => "invalid_tenant_id",
            },
            ApiError::BadRequest(_) => "bad_request",
            // Shares `ErrorClass::BadRequest` (and thus the 400) with
            // `BadRequest`, but keeps its own code: an operator rolling a
            // sampling contract across a fleet has to be able to alert on
            // contract rejections separately from malformed client requests.
            ApiError::SamplingContract { .. } => "sampling_contract_violation",
            ApiError::ModelNotFound(_) => "model_not_found",
            ApiError::WorkerControl(error) => error.code(),
            ApiError::UpstreamUnreachable { .. } => "upstream_unreachable",
            // Mid-body drop: headers (incl. a status) arrived, then the body
            // didn't. We surface a 502 but echo the worker's status in
            // `x-router-upstream-status` (see `into_response`).
            ApiError::UpstreamStatus { .. } => "upstream_body_incomplete",
            ApiError::PrefillFailed { .. } => "prefill_failed",
            ApiError::UpstreamTimeout { .. } => "upstream_timeout",
            ApiError::NoHealthyWorkers { .. } => "no_healthy_workers",
            ApiError::NoPrefillWorkersAvailable { .. } => "no_prefill_workers_available",
            ApiError::NoDecodeWorkersAvailable { .. } => "no_decode_workers_available",
            ApiError::StaleRequestExpired { .. } => "stale_request_expired",
            ApiError::PolicySelectionFailed { .. } => "policy_selection_failed",
            ApiError::BreakerOpen { .. } => "breaker_open",
            ApiError::WorkerMisconfigured { .. } => "worker_misconfigured",
            ApiError::UnsupportedEndpoint { .. } => "unsupported_endpoint",
            ApiError::UpstreamGrpc(_) => "upstream_grpc_status",
            ApiError::Internal(_) => "internal_error",
        }
    }

    /// The worker's *own* status to echo in `x-router-upstream-status`, for the
    /// case where the router synthesized its own status over a worker that did
    /// respond, including a failed prefill or an incomplete response body. This
    /// is an exhaustive, wildcard-free match (not an `if let` at the call site) so
    /// a future "synthesized over a responding worker" variant is forced to decide
    /// whether it echoes a status, rather than silently inheriting `None`.
    fn upstream_status(&self) -> Option<StatusCode> {
        match self {
            ApiError::UpstreamStatus { status } => Some(*status),
            ApiError::PrefillFailed { status } => *status,
            ApiError::Queue(_)
            | ApiError::BadRequest(_)
            | ApiError::SamplingContract { .. }
            | ApiError::ModelNotFound(_)
            | ApiError::UpstreamUnreachable { .. }
            | ApiError::UpstreamTimeout { .. }
            | ApiError::NoHealthyWorkers { .. }
            | ApiError::NoPrefillWorkersAvailable { .. }
            | ApiError::NoDecodeWorkersAvailable { .. }
            | ApiError::StaleRequestExpired { .. }
            | ApiError::PolicySelectionFailed { .. }
            | ApiError::BreakerOpen { .. }
            | ApiError::WorkerMisconfigured { .. }
            | ApiError::UnsupportedEndpoint { .. }
            | ApiError::UpstreamGrpc(_)
            | ApiError::Internal(_) => None,
            ApiError::WorkerControl(_) => None,
        }
    }

    /// The HTTP status this error maps to — the same value the client receives
    /// via `into_response`. Exposed so a caller holding the error, rather than
    /// the response, can label it with the status the client actually saw.
    pub fn status_code(&self) -> StatusCode {
        self.class().status()
    }
}

#[derive(Serialize)]
struct ErrorEnvelope<'a> {
    error: ErrorBody<'a>,
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    #[serde(rename = "type")]
    typ: &'static str,
    code: &'a str,
    message: String,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = self.class().status();
        let code = self.error_code();
        let typ = crate::protocol::openai_error_type(status.as_u16());
        let message = self.client_message();
        let mut resp = (
            status,
            Json(ErrorEnvelope {
                error: ErrorBody { typ, code, message },
            }),
        )
            .into_response();
        resp.headers_mut()
            .insert(X_ROUTER_ERROR_CODE, HeaderValue::from_static(code));
        // Preserve the worker's real status when we synthesized our own.
        if let Some(upstream) = self.upstream_status() {
            resp.headers_mut().insert(
                X_ROUTER_UPSTREAM_STATUS,
                HeaderValue::from(upstream.as_u16()),
            );
        }
        resp
    }
}

impl ApiError {
    /// What a gRPC client receives: an engine's status unchanged, otherwise the
    /// error's class as a gRPC code, with the HTTP path's message and error code.
    pub fn into_grpc_status(self) -> tonic::Status {
        use tonic::Code;
        if let ApiError::UpstreamGrpc(status) = self {
            return status;
        }
        let code = match self.class() {
            ErrorClass::BadRequest => Code::InvalidArgument,
            ErrorClass::Overloaded => Code::ResourceExhausted,
            ErrorClass::Unauthorized => Code::Unauthenticated,
            ErrorClass::NotFound => Code::NotFound,
            ErrorClass::Conflict => Code::FailedPrecondition,
            ErrorClass::Upstream | ErrorClass::NoTarget => Code::Unavailable,
            ErrorClass::Timeout => Code::DeadlineExceeded,
            ErrorClass::NotImplemented => Code::Unimplemented,
            ErrorClass::Internal => Code::Internal,
        };
        router_grpc_status(code, self.error_code(), self.client_message())
    }

    /// The client-facing message; never leaks worker URLs or source chains,
    /// which are logged here instead.
    fn client_message(&self) -> String {
        match self {
            ApiError::Internal(e) => {
                // `{:#}` prints the anyhow chain (top error + sources) — `?e`
                // would only show the outermost message.
                tracing::error!("internal error serving request: {e:#}");
                "internal error".to_string()
            }
            ApiError::UpstreamUnreachable { worker, source } => {
                tracing::warn!(
                    upstream = %worker,
                    error = %format_args!("{source:#}"),
                    "upstream worker unreachable",
                );
                "upstream unavailable".to_string()
            }
            ApiError::UpstreamStatus { status } => {
                // The worker's status is usually 200 here — it answered, then
                // dropped the body — so neither message may call it an error
                // status.
                tracing::warn!(
                    upstream_status = %status,
                    "upstream response body did not complete",
                );
                "upstream response was incomplete".to_string()
            }
            ApiError::PrefillFailed { .. } => self.to_string(),
            ApiError::UpstreamTimeout { worker } => {
                tracing::warn!(upstream = %worker, "upstream request timed out");
                "upstream request timed out".to_string()
            }
            ApiError::NoHealthyWorkers { model } => {
                tracing::warn!(model = %model, reason = "no_healthy_workers", "service unavailable");
                "no healthy workers for the requested model".to_string()
            }
            ApiError::NoPrefillWorkersAvailable { model } => {
                tracing::warn!(
                    model = %model,
                    reason = "no_prefill_workers_available",
                    "service unavailable",
                );
                "no prefill workers available for the requested model".to_string()
            }
            ApiError::NoDecodeWorkersAvailable { model } => {
                tracing::warn!(
                    model = %model,
                    reason = "no_decode_workers_available",
                    "service unavailable",
                );
                "no decode workers available for the requested model".to_string()
            }
            ApiError::StaleRequestExpired { model } => {
                tracing::warn!(
                    model = %model,
                    reason = "stale_request_expired",
                    "stale-request janitor expired in-flight request",
                );
                "request expired before completion".to_string()
            }
            ApiError::PolicySelectionFailed { .. } => "service unavailable".to_string(),
            ApiError::BreakerOpen { worker } => {
                tracing::warn!(upstream = %worker, reason = "breaker_open", "service unavailable");
                "service unavailable".to_string()
            }
            ApiError::WorkerMisconfigured { worker, source } => {
                tracing::error!(
                    upstream = %worker,
                    error = %format_args!("{source:#}"),
                    "worker URL emitted by discovery is malformed",
                );
                "service unavailable".to_string()
            }
            ApiError::Queue(_)
            | ApiError::BadRequest(_)
            | ApiError::ModelNotFound(_)
            | ApiError::SamplingContract { .. }
            | ApiError::UnsupportedEndpoint { .. }
            | ApiError::WorkerControl(_) => self.to_string(),
            ApiError::UpstreamGrpc(status) => status.message().to_string(),
        }
    }
}

/// A status the router raises itself; `error_code` travels as `x-router-error-code`,
/// as it does in the HTTP header.
pub fn router_grpc_status(
    code: tonic::Code,
    error_code: &'static str,
    message: impl Into<String>,
) -> tonic::Status {
    let mut status = tonic::Status::new(code, message);
    status.metadata_mut().insert(
        "x-router-error-code",
        tonic::metadata::MetadataValue::from_static(error_code),
    );
    status
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::response::IntoResponse;
    use http_body_util::BodyExt;
    use serde::Deserialize;

    fn collect_body(resp: Response) -> String {
        let bytes = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(async { BodyExt::collect(resp.into_body()).await.unwrap().to_bytes() });
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Pin the exact JSON envelope shape that clients see. Renaming any of
    /// these fields (or removing one) breaks every downstream consumer
    /// silently, so we deserialize into a fixed struct rather than
    /// regex-matching the rendered JSON.
    #[derive(Deserialize)]
    struct ErrEnv {
        error: ErrField,
    }

    #[derive(Deserialize)]
    struct ErrField {
        #[serde(rename = "type")]
        typ: String,
        code: String,
        message: String,
    }

    fn parse_envelope(resp: Response) -> (StatusCode, Option<String>, ErrEnv) {
        let status = resp.status();
        let code_header = resp
            .headers()
            .get("x-router-error-code")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let body_str = collect_body(resp);
        let env: ErrEnv = serde_json::from_str(&body_str)
            .unwrap_or_else(|e| panic!("envelope did not match expected shape: {e}: {body_str}"));
        (status, code_header, env)
    }

    #[test]
    fn weighted_queue_errors_preserve_http_and_grpc_contracts() {
        use crate::server::weighted_queue::QueueError;
        for (error, http, grpc) in [
            (
                QueueError::Full,
                StatusCode::TOO_MANY_REQUESTS,
                tonic::Code::ResourceExhausted,
            ),
            (
                QueueError::Timeout,
                StatusCode::GATEWAY_TIMEOUT,
                tonic::Code::DeadlineExceeded,
            ),
            (
                QueueError::Closed,
                StatusCode::SERVICE_UNAVAILABLE,
                tonic::Code::Unavailable,
            ),
            (
                QueueError::InvalidWeight,
                StatusCode::BAD_REQUEST,
                tonic::Code::InvalidArgument,
            ),
        ] {
            assert_eq!(ApiError::from(error).status_code(), http);
            let status = ApiError::from(error).into_grpc_status();
            assert_eq!(status.code(), grpc);
        }
    }

    #[test]
    fn upstream_unreachable_envelope_has_code_and_no_leak() {
        let worker_str = "http://10.0.0.42:30000/";
        let worker = reqwest::Url::parse(worker_str).unwrap();
        let secret = "TLS_HANDSHAKE_FAILED at /etc/secret_ca.pem";
        let err = ApiError::UpstreamUnreachable {
            worker: worker.clone(),
            source: anyhow::anyhow!("{secret}"),
        };
        let resp = err.into_response();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            resp.headers()
                .get("x-router-error-code")
                .and_then(|v| v.to_str().ok()),
            Some("upstream_unreachable"),
        );
        let body = collect_body(resp);
        assert!(body.contains("\"code\":\"upstream_unreachable\""), "{body}");
        assert!(body.contains("\"type\":\"server_error\""), "{body}");
        assert!(
            !body.contains(worker_str) && !body.contains(secret),
            "client body must NOT leak worker URL or reqwest source chain; got: {body}",
        );
    }

    #[test]
    fn upstream_body_incomplete_preserves_worker_status_in_header() {
        // Mid-body drop: the worker sent a status (here 500) then dropped the
        // body. The router synthesizes its own 502, but the worker's real status
        // is preserved in `x-router-upstream-status` rather than silently lost.
        let err = ApiError::UpstreamStatus {
            status: StatusCode::INTERNAL_SERVER_ERROR,
        };
        let resp = err.into_response();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            resp.headers()
                .get("x-router-error-code")
                .and_then(|v| v.to_str().ok()),
            Some("upstream_body_incomplete"),
        );
        assert_eq!(
            resp.headers()
                .get("x-router-upstream-status")
                .and_then(|v| v.to_str().ok()),
            Some("500"),
            "the worker's real status must be preserved, not discarded",
        );
        let body = collect_body(resp);
        assert!(
            body.contains("\"code\":\"upstream_body_incomplete\""),
            "{body}"
        );
    }

    #[test]
    fn upstream_timeout_envelope_has_code_and_no_leak() {
        let worker_str = "http://10.0.0.42:30000/";
        let worker = reqwest::Url::parse(worker_str).unwrap();
        let err = ApiError::UpstreamTimeout {
            worker: worker.clone(),
        };
        let resp = err.into_response();
        // A timeout is a gateway timeout (504), not a bad gateway (502): the
        // same class — and so the same status — as the stale-deadline cancel.
        assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            resp.headers()
                .get("x-router-error-code")
                .and_then(|v| v.to_str().ok()),
            Some("upstream_timeout"),
        );
        let body = collect_body(resp);
        assert!(body.contains("\"code\":\"upstream_timeout\""), "{body}");
        assert!(
            !body.contains(worker_str),
            "client body must NOT leak worker URL; got: {body}",
        );
    }

    #[test]
    fn policy_selection_failed_envelope_is_unchanged() {
        let resp = ApiError::PolicySelectionFailed {
            model: "tiny".into(),
        }
        .into_response();
        let (status, code_header, env) = parse_envelope(resp);

        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(code_header.as_deref(), Some("policy_selection_failed"));
        assert_eq!(env.error.typ, "server_error");
        assert_eq!(env.error.code, "policy_selection_failed");
        assert_eq!(env.error.message, "service unavailable");
    }

    #[test]
    fn bad_request_envelope_has_expected_shape() {
        let msg = "invalid_request: body must be an object";
        let err = ApiError::BadRequest(msg.into());
        let resp = err.into_response();
        let (status, code_header, env) = parse_envelope(resp);

        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(code_header.as_deref(), Some("bad_request"));
        assert_eq!(env.error.code, "bad_request");
        assert_eq!(env.error.typ, "invalid_request_error");
        assert!(
            !env.error.message.is_empty(),
            "message must not be empty: {:?}",
            env.error.message,
        );
        assert_ne!(env.error.code, "internal_error");
        assert_ne!(env.error.code, "model_not_found");
    }

    #[test]
    fn model_not_found_envelope_has_expected_shape() {
        let err = ApiError::ModelNotFound("ghost-7b".into());
        let resp = err.into_response();
        let (status, code_header, env) = parse_envelope(resp);

        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(code_header.as_deref(), Some("model_not_found"));
        assert_eq!(env.error.code, "model_not_found");
        assert_eq!(env.error.typ, "invalid_request_error");
        assert!(
            !env.error.message.is_empty(),
            "message must not be empty: {:?}",
            env.error.message,
        );
        assert_ne!(env.error.code, "internal_error");
        assert_ne!(env.error.code, "bad_request");
    }

    #[test]
    fn internal_error_response_sanitizes_anyhow_chain() {
        let secret_msg = "internal /opt/secret/credential.json missing";
        let err = ApiError::Internal(anyhow::anyhow!("{secret_msg}"));
        let resp = err.into_response();
        let body_str = collect_body(resp);
        // Generic to client:
        assert!(
            body_str.contains("\"code\":\"internal_error\""),
            "body: {body_str}"
        );
        assert!(
            body_str.contains("\"type\":\"server_error\""),
            "body: {body_str}"
        );
        // No leak of the original anyhow message:
        assert!(
            !body_str.contains(secret_msg),
            "ApiError::Internal must not leak anyhow chain to client; got: {body_str}"
        );
    }
    /// A sampling-contract rejection must not be filed under `bad_request`:
    /// an operator rolling `--sampling-param-conflict reject` across a fleet
    /// has to be able to alert on contract rejections without them being
    /// indistinguishable from clients sending malformed JSON.
    #[test]
    fn sampling_contract_has_a_distinct_code_from_other_bad_requests() {
        let err = ApiError::SamplingContract {
            param: "temperature",
            detail: "got 0.5, expected 1 (or omit the field)".into(),
        };
        let (status, code_header, env) = parse_envelope(err.into_response());
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(code_header.as_deref(), Some("sampling_contract_violation"));
        assert_eq!(env.error.code, "sampling_contract_violation");
        assert_ne!(env.error.code, "bad_request");
        // The parameter and both values reach the client: a 400 here is
        // actionable without an operator explaining it.
        assert!(
            env.error.message.contains("temperature") && env.error.message.contains("0.5"),
            "got: {}",
            env.error.message
        );
    }

    /// The three client-facing signals of the router status-code contract:
    /// the HTTP status, `x-router-error-code`, and `x-router-upstream-status`.
    fn signals(err: ApiError) -> (StatusCode, Option<String>, Option<String>) {
        let resp = err.into_response();
        let status = resp.status();
        let header = |name: &str| {
            resp.headers()
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned)
        };
        (
            status,
            header("x-router-error-code"),
            header("x-router-upstream-status"),
        )
    }

    /// Every router-*originated* condition maps to a fixed (status, error-code)
    /// pair, and ONLY the mid-body-drop case echoes the worker's real status in
    /// `x-router-upstream-status`. This pins the router half of the status-code
    /// contract:
    ///   * same condition class → same status — both timeouts are 504, so the
    ///     per-request timeout and the stale-deadline cancel cannot diverge;
    ///   * a worker's real status is preserved, never silently rewritten.
    #[test]
    fn router_originated_scenarios_match_status_and_headers() {
        let worker = reqwest::Url::parse("http://host:1/").unwrap();
        // (label, error, expected status, expected x-router-error-code,
        //  expected x-router-upstream-status)
        let cases: Vec<(&str, ApiError, StatusCode, &str, Option<&str>)> = vec![
            (
                "mid-body drop preserves worker status",
                ApiError::UpstreamStatus {
                    status: StatusCode::OK,
                },
                StatusCode::BAD_GATEWAY,
                "upstream_body_incomplete",
                Some("200"),
            ),
            (
                "unreachable",
                ApiError::UpstreamUnreachable {
                    worker: worker.clone(),
                    source: anyhow::anyhow!("connect refused"),
                },
                StatusCode::BAD_GATEWAY,
                "upstream_unreachable",
                None,
            ),
            (
                "request timeout",
                ApiError::UpstreamTimeout {
                    worker: worker.clone(),
                },
                StatusCode::GATEWAY_TIMEOUT,
                "upstream_timeout",
                None,
            ),
            (
                "stale-deadline cancel",
                ApiError::StaleRequestExpired { model: "m".into() },
                StatusCode::GATEWAY_TIMEOUT,
                "stale_request_expired",
                None,
            ),
            (
                "no healthy workers",
                ApiError::NoHealthyWorkers { model: "m".into() },
                StatusCode::SERVICE_UNAVAILABLE,
                "no_healthy_workers",
                None,
            ),
            (
                "bad request",
                ApiError::BadRequest("bad".into()),
                StatusCode::BAD_REQUEST,
                "bad_request",
                None,
            ),
            (
                "sampling contract rejection",
                ApiError::SamplingContract {
                    param: "temperature",
                    detail: "got 0.5, expected 1".into(),
                },
                StatusCode::BAD_REQUEST,
                "sampling_contract_violation",
                None,
            ),
            (
                "model not found",
                ApiError::ModelNotFound("ghost".into()),
                StatusCode::NOT_FOUND,
                "model_not_found",
                None,
            ),
            (
                "no prefill workers",
                ApiError::NoPrefillWorkersAvailable { model: "m".into() },
                StatusCode::SERVICE_UNAVAILABLE,
                "no_prefill_workers_available",
                None,
            ),
            (
                "no decode workers",
                ApiError::NoDecodeWorkersAvailable { model: "m".into() },
                StatusCode::SERVICE_UNAVAILABLE,
                "no_decode_workers_available",
                None,
            ),
            (
                "policy selection failed",
                ApiError::PolicySelectionFailed { model: "m".into() },
                StatusCode::SERVICE_UNAVAILABLE,
                "policy_selection_failed",
                None,
            ),
            (
                "breaker open",
                ApiError::BreakerOpen {
                    worker: "http://w:1".into(),
                },
                StatusCode::SERVICE_UNAVAILABLE,
                "breaker_open",
                None,
            ),
            (
                "worker misconfigured",
                ApiError::WorkerMisconfigured {
                    worker: "http://w:1".into(),
                    source: anyhow::anyhow!("unparsable url"),
                },
                StatusCode::SERVICE_UNAVAILABLE,
                "worker_misconfigured",
                None,
            ),
            (
                "unsupported endpoint",
                ApiError::UnsupportedEndpoint {
                    path: "/v1/loads".into(),
                },
                StatusCode::NOT_IMPLEMENTED,
                "unsupported_endpoint",
                None,
            ),
            (
                "internal",
                ApiError::Internal(anyhow::anyhow!("boom")),
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                None,
            ),
        ];
        for (label, err, want_status, want_code, want_upstream) in cases {
            let (status, code, upstream) = signals(err);
            assert_eq!(status, want_status, "status mismatch for `{label}`");
            assert_eq!(
                code.as_deref(),
                Some(want_code),
                "x-router-error-code mismatch for `{label}`",
            );
            assert_eq!(
                upstream.as_deref(),
                want_upstream,
                "x-router-upstream-status mismatch for `{label}`",
            );
        }
    }
}
