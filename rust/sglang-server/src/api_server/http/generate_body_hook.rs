//! The seam a model package uses to check or edit a native `/generate` body
//! on the server's own parse of it, instead of parsing the body again in an
//! HTTP layer.

use std::any::Any;
use std::sync::{Arc, Mutex, PoisonError};

use axum::http::{Extensions, HeaderMap};
use axum::response::Response;
use serde_json::Value;

/// Checks or edits a native `/generate` body (POST or PUT) before it is
/// decoded into its requests; installed at launch with
/// [`crate::Server::start_with_extensions`]. `Ok(())` decodes the body, with
/// any edits, and submits its requests; `Err(response)` answers the request
/// with that response as it is, e.g. a refusal in the shape the package's
/// clients expect.
///
/// It runs on the body the server parsed for its own decode, after the header
/// overrides (when enabled) are written into it and before the request log's
/// snapshot and the typed decode. `body` is that parse, an object or not
/// (decoding refuses a non-object); `headers` are the HTTP request's and
/// `extensions` a copy of its extensions, what an [`crate::HttpLayer`]
/// inserted included. It runs wherever the decode runs: inline on the async
/// worker for a small body, on the blocking pool for a large one, the size
/// counting what [`Self::extra_bytes`] says the hook adds. It runs only on
/// native `/generate`, not on gRPC or the OpenAI routes (not even the chat
/// path, which lowers its body to a `/generate`-shaped one): a check every
/// ingress needs belongs in a [`crate::GenerateValidator`].
///
/// Because of where it runs:
/// - An edit changes the requests submitted, and the request log's fields
///   show the edited body.
/// - A crash dump keeps the body's bytes as received (with the header
///   overrides), so it does not show the edits; replaying it runs the hook
///   again. A hook that sets [`RecordServedBody`] has it keep the edited
///   body instead.
/// - A [`crate::GenerateHook`] still sees the `sampling_params` the client
///   sent, from before the edits.
///
/// Of the hook's changes to `extensions`, only these are read back: the
/// [`crate::GenerateExt`] they hold when the hook returns `Ok` is the one the
/// request carries, so one the hook inserts replaces an outer layer's and one
/// it removes is dropped; [`RecordServedBody`]; [`DeferredRefusal`]; and
/// [`MmRequestContext`]. The copy holds no [`crate::ReceivedBody`]: it is
/// taken out before the copy, for the request's
/// [`MmIngress`](crate::MmIngress). Every other change to
/// the map is discarded with the copy; state an extension holds in an `Arc`
/// is not copied but shared, e.g. with the layer that inserted it, so the
/// hook's changes to that state stay.
pub trait GenerateBodyHook: Send + Sync + std::fmt::Debug {
    /// Checks or edits `body`, as above. It must not block: for a small body
    /// it runs on the async worker, where blocking stalls the worker's other
    /// requests and a `block_on` panics.
    // A plain `Response` keeps a package's hook simple; the server boxes it
    // once, and only for a request the hook answers itself.
    #[allow(clippy::result_large_err)]
    fn prepare(
        &self,
        body: &mut Value,
        headers: &HeaderMap,
        extensions: &mut Extensions,
    ) -> Result<(), Response>;

    /// How many bytes of JSON text [`Self::prepare`] will add to this
    /// request's body, or an estimate: `/generate` adds it to the body's
    /// length when it decides whether the body's parse, this hook, the
    /// request log's snapshot and the typed decode run inline on the async
    /// worker or on the blocking pool, so a hook that turns a small body into
    /// a large one does not stall the worker. Asked on the async worker once
    /// the body is read, before it is parsed, with the request's headers and
    /// the copy of its extensions `prepare` then gets; it should be cheap.
    /// Default 0: the body's length decides alone.
    fn extra_bytes(&self, _headers: &HeaderMap, _extensions: &Extensions) -> usize {
        0
    }
}

/// Set in a [`GenerateBodyHook`]'s `extensions` to have the crash dump keep
/// the body as served, with the hook's edits, instead of the bytes as
/// received: for a hook that replaces large inline content with data derived
/// from it, whose dump would otherwise hold the content the request no longer
/// carries. The server then serializes the edited body for the dump, only
/// while the crash dump records. Replaying such a dump runs the hook on the
/// served body.
#[derive(Clone, Copy, Debug)]
pub struct RecordServedBody;

/// Set in a [`GenerateBodyHook`]'s `extensions` to answer the request with
/// this response once its body has decoded into requests, before the
/// request is held for a pause or started: a body the decode refuses gets
/// the decode's answer instead. Shared, since the extensions are cloned.
#[derive(Clone)]
pub struct DeferredRefusal(Arc<Mutex<Option<Response>>>);

impl DeferredRefusal {
    pub fn new(response: Response) -> Self {
        Self(Arc::new(Mutex::new(Some(response))))
    }

    pub(crate) fn take(&self) -> Option<Response> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

impl std::fmt::Debug for DeferredRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeferredRefusal").finish_non_exhaustive()
    }
}

/// Set in a [`GenerateBodyHook`]'s `extensions` for the MM processor: a
/// single (non-batch) request with media carries it as
/// [`MmIngress::context`](crate::MmIngress::context); any other drops it.
/// An in-process [`crate::MultimodalProcessing`] takes one too.
#[derive(Clone, Debug)]
pub struct MmRequestContext(pub Arc<dyn Any + Send + Sync>);
