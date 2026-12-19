//! In-process multimodal processing: a generate request's media run through
//! the same admission, prefetch and MM pool as `/generate`'s, answered with
//! the expanded ids and feature buffers instead of reaching the scheduler.

use crate::message::buffers::Buffer;
use crate::message::request::{GenerateRequest, RequestKind};
use crate::message::response::ResponseItem;
use crate::message::types::TokenIds;
use crate::tokenizer_manager::channel::Unpushed;

use super::handle::{CoreHandle, translate_runtime_error};
use crate::api_server::core::{CoreError, InFlight};

impl CoreHandle {
    /// Run `request`'s multimodal processing, as `/generate` would before
    /// the scheduler: it counts as accepted and not pushed (the backlog the
    /// overload guard and load reports read), a pause holds it, the launch's
    /// checks ([`Self::validate`]) and media prefetch run, then intake walks
    /// it through the MM pool and the final-id checks. The drain
    /// waits for it from admission on. The count and the drain go on for
    /// what it made as long as the returned [`InFlight`] and [`Unpushed`]
    /// live: the caller hands that work on to the scheduler. It
    /// is not a client's generation: no request-log record, no request
    /// metrics, no `/abort_request` entry; dropping the future cancels it.
    pub(crate) async fn process_multimodal(
        &self,
        request: GenerateRequest,
    ) -> Result<(TokenIds, Vec<Buffer>, InFlight, Option<Unpushed>), CoreError> {
        let mut request = request;
        self.count_unpushed(&mut request);
        self.inner.frontend.wait_unpaused().await;
        let in_flight = self.inner.drain.track();
        self.validate(std::slice::from_ref(&request))?;
        self.prepare_generations(std::slice::from_mut(&mut request))
            .await?;
        let mut call = self
            .submit(RequestKind::ProcessMultimodal {
                request: Box::new(request),
            })
            .await?;
        match call.recv().await {
            Some(ResponseItem::Processed {
                input_ids,
                buffers,
                unpushed,
            }) => Ok((input_ids, buffers, in_flight, unpushed)),
            Some(ResponseItem::Error(error)) => Err(translate_runtime_error(error)),
            Some(_) => Err(CoreError::InvalidResponse(
                "unexpected output for a multimodal processing".into(),
            )),
            None => Err(CoreError::Internal("reply channel closed".into())),
        }
    }
}
