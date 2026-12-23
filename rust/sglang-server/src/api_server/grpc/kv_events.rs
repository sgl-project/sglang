//! The `sglang.api.v1.KvEvents` service: this listener's scheduler's KV cache
//! events, with the sequence numbers of its ZMQ publisher.

mod relay;
#[cfg(test)]
mod tests;
mod wire;

use std::sync::Arc;

use sglang_api_types::api::v1 as pb;
use sglang_api_types::api::v1::kv_events_server::KvEvents;
use tokio::sync::watch;
use tonic::{Request, Response, Status};

use self::relay::KvEventReader;
pub(crate) use self::relay::KvEventRelay;
use super::service::ResponseStream;

pub(crate) struct KvEventsService {
    /// `None` when this listener's scheduler publishes no KV events over ZMQ,
    /// or its relay socket could not be set up.
    relay: Option<KvEventRelay>,
    /// Turns true to end every stream, which a graceful shutdown would
    /// otherwise wait for.
    stop: watch::Receiver<bool>,
}

impl KvEventsService {
    pub(crate) fn new(relay: Option<KvEventRelay>, stop: watch::Receiver<bool>) -> Self {
        Self { relay, stop }
    }
}

#[tonic::async_trait]
impl KvEvents for KvEventsService {
    type SubscribeKvEventsStream = ResponseStream<pb::KvEventBatch>;

    async fn subscribe_kv_events(
        &self,
        _request: Request<pb::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        let relay = self.relay.as_ref().ok_or_else(|| {
            Status::failed_precondition(
                "this server relays no KV cache events: either the scheduler publishes none \
                 over ZMQ (enable them with --kv-events-config and the zmq publisher), or its \
                 relay socket could not be set up (see the scheduler log)",
            )
        })?;
        let reader = relay
            .reader()
            .ok_or_else(|| Status::unavailable("the KV event relay stopped"))?;
        Ok(Response::new(Box::pin(batches(reader, self.stop.clone()))))
    }
}

/// The reader's batches until an error or shutdown.
fn batches(
    mut reader: KvEventReader,
    mut stop: watch::Receiver<bool>,
) -> impl futures::Stream<Item = Result<pb::KvEventBatch, Status>> + Send + 'static {
    async_stream::try_stream! {
        let stopped = stop.wait_for(|stop| *stop);
        tokio::pin!(stopped);
        loop {
            let batch = tokio::select! {
                _ = &mut stopped => {
                    Err(Status::unavailable("the server is shutting down"))
                }
                batch = reader.next_batch() => {
                    batch.ok_or_else(|| Status::unavailable("the KV event relay stopped"))
                }
            }?;
            yield Arc::unwrap_or_clone(batch);
        }
    }
}
