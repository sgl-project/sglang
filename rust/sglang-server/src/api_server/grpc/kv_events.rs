//! The `sglang.api.v1.KvEvents` service: this listener's scheduler's KV cache
//! events, with the sequence numbers of its ZMQ publisher, and a snapshot of
//! its device cache's blocks.

mod ledger;
mod relay;
mod snapshot;
#[cfg(test)]
mod tests;
mod wire;

use std::sync::Arc;

use sglang_api_types::api::v1 as pb;
use sglang_api_types::api::v1::kv_events_server::KvEvents;
use tokio::sync::{mpsc, watch};
use tonic::{Request, Response, Status};

use self::relay::KvEventReader;
pub(crate) use self::relay::KvEventRelay;
use super::service::ResponseStream;

pub(crate) struct KvEventsService {
    /// `None` when this listener's scheduler publishes no KV events over ZMQ.
    relay: Option<KvEventRelay>,
    /// Turns true to end every stream, which a graceful shutdown would
    /// otherwise wait for.
    stop: watch::Receiver<bool>,
}

impl KvEventsService {
    pub(crate) fn new(relay: Option<KvEventRelay>, stop: watch::Receiver<bool>) -> Self {
        Self { relay, stop }
    }

    fn relay(&self) -> Result<&KvEventRelay, Status> {
        self.relay.as_ref().ok_or_else(|| {
            Status::failed_precondition(
                "this server's scheduler publishes no KV cache events over ZMQ; enable them \
                 with --kv-events-config and the zmq publisher",
            )
        })
    }
}

#[tonic::async_trait]
impl KvEvents for KvEventsService {
    type SubscribeKvEventsStream = ResponseStream<pb::KvEventBatch>;

    async fn subscribe_kv_events(
        &self,
        _request: Request<pb::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        let relay = self.relay()?;
        Ok(Response::new(Box::pin(batches(
            relay.reader(),
            self.stop.clone(),
        ))))
    }

    type GetKvSnapshotStream = ResponseStream<pb::GetKvSnapshotResponse>;

    async fn get_kv_snapshot(
        &self,
        _request: Request<pb::GetKvSnapshotRequest>,
    ) -> Result<Response<Self::GetKvSnapshotStream>, Status> {
        let relay = self.relay()?;
        let snapshots = relay.snapshots.as_ref().ok_or_else(|| {
            Status::failed_precondition(
                "KV cache snapshots are off: `grpc_snapshot` is false in --kv-events-config",
            )
        })?;
        // A client that subscribed before this call drops the batches below
        // the snapshot's end, so the snapshot must hold every batch forwarded by now.
        let responses = snapshots.take(relay.forwarded()).await?;
        Ok(Response::new(Box::pin(snapshot_responses(
            responses,
            self.stop.clone(),
        ))))
    }
}

/// The snapshot's responses as they are built, until the last or shutdown.
fn snapshot_responses(
    mut responses: mpsc::Receiver<pb::GetKvSnapshotResponse>,
    mut stop: watch::Receiver<bool>,
) -> impl futures::Stream<Item = Result<pb::GetKvSnapshotResponse, Status>> + Send + 'static {
    async_stream::try_stream! {
        loop {
            let response = tokio::select! {
                // Shutdown first, so ready responses cannot delay it.
                biased;
                _ = stop.wait_for(|stop| *stop) => {
                    Err(Status::unavailable("the server is shutting down"))
                }
                response = responses.recv() => Ok(response),
            }?;
            match response {
                Some(response) => yield response,
                None => break,
            }
        }
    }
}

/// The reader's batches until an error or shutdown.
fn batches(
    mut reader: KvEventReader,
    mut stop: watch::Receiver<bool>,
) -> impl futures::Stream<Item = Result<pb::KvEventBatch, Status>> + Send + 'static {
    async_stream::try_stream! {
        loop {
            let batch = tokio::select! {
                _ = stop.wait_for(|stop| *stop) => {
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
