//! Multimodal processing for an embedding package's own routes
//! ([`crate::HttpLayer`]): a request's media processed as `/generate`
//! processes them, without generating.

use std::fmt;
use std::sync::Arc;

use axum::http::{Extensions, StatusCode};
use pyo3::prelude::*;

use super::app::AppState;
use super::native_api::{attach_ingress, generate_requests};
use crate::MmRequestContext;
use crate::api_server::core::InFlight;
use crate::message::buffers::Buffer;
use crate::message::types::TokenIds;
use crate::tokenizer_manager::channel::Unpushed;

/// The server's multimodal processing, which an [`crate::HttpLayer`]'s routes
/// take from their request's extensions ([`Self::of`]).
#[derive(Clone)]
pub struct MultimodalProcessing(pub(super) Arc<AppState>);

impl MultimodalProcessing {
    /// The server's, from the extensions of a request an
    /// [`crate::HttpLayer`] serves; `None` outside a server's app.
    pub fn of(extensions: &Extensions) -> Option<Self> {
        extensions.get::<Self>().cloned()
    }

    /// Run the multimodal processing of `body`, a native `/generate` body of
    /// one request that carries its `input_ids`, and nothing after it: the
    /// body decoded and checked as `/generate` decodes and checks it, the
    /// launch's checks, the media fetched and processed on the MM pool, and
    /// the expanded ids checked as the scheduler would get them. `context`
    /// is the request's media context, as a body hook's is
    /// ([`crate::MmIngress::context`], [`crate::MmRequestInfo::context`]). A
    /// failure is `/generate`'s, with its status and message. Dropping the
    /// future cancels the processing. The server's drain waits for the
    /// processing, then for the result until it is dropped or handed to
    /// Python ([`ProcessedMultimodal::into_py`]), as for a `/generate` until
    /// the scheduler takes it; the load reports count it as accepted and not
    /// pushed until then too.
    pub async fn process(
        &self,
        body: serde_json::Value,
        context: Option<MmRequestContext>,
    ) -> Result<ProcessedMultimodal, ProcessingError> {
        let (mut requests, is_batch) = generate_requests(&self.0, body)
            .map_err(|(status, message, _)| ProcessingError::new(status, message))?;
        if is_batch || requests.len() != 1 {
            return Err(ProcessingError::new(
                StatusCode::BAD_REQUEST,
                "multimodal processing takes one request, not a batch".into(),
            ));
        }
        attach_ingress(&mut requests, is_batch, None, context);
        let request = requests.pop().expect("one request");
        let (input_ids, buffers, in_flight, unpushed) = self
            .0
            .core
            .process_multimodal(request)
            .await
            .map_err(|error| ProcessingError::new(error.http_status(), error.to_string()))?;
        Ok(ProcessedMultimodal {
            input_ids,
            buffers,
            _in_flight: in_flight,
            _unpushed: unpushed,
        })
    }
}

/// What a multimodal processing made of a request: the placeholder-expanded
/// ids and the feature buffers, laid out as the scheduler would get them.
/// Dropping it releases the buffers (their shm segments are unlinked). While
/// it lives the server's drain waits for it, and the frontend counts it as
/// accepted and not pushed: it is a request's work not yet handed to the
/// scheduler.
pub struct ProcessedMultimodal {
    input_ids: TokenIds,
    buffers: Vec<Buffer>,
    _in_flight: InFlight,
    _unpushed: Option<Unpushed>,
}

impl fmt::Debug for ProcessedMultimodal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProcessedMultimodal")
            .field("input_ids", &self.input_ids)
            .field("buffers", &self.buffers)
            .finish_non_exhaustive()
    }
}

impl ProcessedMultimodal {
    /// The placeholder-expanded ids.
    pub fn input_ids(&self) -> &[i64] {
        &self.input_ids
    }

    /// The buffers as `recv_requests` hands a request's to Python:
    /// `(name, numpy array | ShmBuffer | external buffer object)` in
    /// producer order, each shm segment's unlink duty moving with its
    /// `ShmBuffer` (`release()` once admitted, `discard()` on a refusal,
    /// unlinked on drop otherwise). The drain and the count let go of it
    /// here: it is the scheduler's now.
    pub fn into_py(self, py: Python<'_>) -> PyResult<Vec<(String, Py<PyAny>)>> {
        self.buffers
            .into_iter()
            .map(|buffer| crate::buffer_to_py(py, buffer))
            .collect()
    }
}

/// Why a multimodal processing failed, as `/generate` would answer it.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct ProcessingError {
    status: StatusCode,
    message: String,
}

impl ProcessingError {
    /// A failure `/generate` would answer with `status` and `message`.
    pub fn new(status: StatusCode, message: String) -> Self {
        Self { status, message }
    }

    /// The HTTP status `/generate` would answer.
    pub fn status(&self) -> StatusCode {
        self.status
    }

    /// The message `/generate` would answer with.
    pub fn message(&self) -> &str {
        &self.message
    }
}
