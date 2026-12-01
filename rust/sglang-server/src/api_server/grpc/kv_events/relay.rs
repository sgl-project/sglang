//! Follows the scheduler's `ZmqEventPublisher` over its private PUB socket
//! (`python/sglang/srt/disaggregation/kv_events.py`) and forwards its batches
//! live. The relay keeps no history: a reader that misses a batch skips it,
//! and its client sees the gap in the sequence numbers.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use sglang_api_types::api::v1 as pb;
use tokio::sync::{broadcast, watch};
use zeromq::{Socket, SocketRecv, SubSocket};

use super::snapshot::Snapshots;
use super::wire::decode_batch;

/// Live batches a reader may fall behind by before it skips some. Arbitrary.
const LIVE_CAPACITY: usize = 1024;
/// Pause after a failed read from the publisher. Arbitrary.
pub(super) const RETRY_DELAY: Duration = Duration::from_secs(1);

pub(crate) struct KvEventRelay {
    live: broadcast::Sender<Arc<pb::KvEventBatch>>,
    /// The number after the last batch forwarded; 0 before the first.
    forwarded: watch::Receiver<u64>,
    /// `None` when `grpc_snapshot` is false in the KV events config.
    pub(super) snapshots: Option<Snapshots>,
}

impl KvEventRelay {
    /// Follow the publisher until the runtime stops, keeping the blocks for
    /// snapshots when `grpc_snapshot`.
    pub(crate) fn start(endpoint: &str, grpc_snapshot: bool) -> Self {
        let (live, _) = broadcast::channel(LIVE_CAPACITY);
        let (forward, forwarded) = watch::channel(0);
        let snapshots = grpc_snapshot.then(|| Snapshots::follow(reader(&live)));
        tokio::spawn(follow(endpoint.to_owned(), live.clone(), forward));
        Self {
            live,
            forwarded,
            snapshots,
        }
    }

    /// The number after the last batch forwarded; 0 before the first.
    pub(super) fn forwarded(&self) -> u64 {
        *self.forwarded.borrow()
    }

    /// A reader of the batches forwarded from now on.
    pub(super) fn reader(&self) -> KvEventReader {
        reader(&self.live)
    }
}

fn reader(live: &broadcast::Sender<Arc<pb::KvEventBatch>>) -> KvEventReader {
    KvEventReader {
        live: live.subscribe(),
        next: None,
    }
}

async fn follow(
    endpoint: String,
    live: broadcast::Sender<Arc<pb::KvEventBatch>>,
    forwarded: watch::Sender<u64>,
) {
    // The publisher binds before this server starts, so no failure is expected;
    // this task has no caller to return one to, so it logs and retries.
    let mut socket = loop {
        match subscribe(&endpoint).await {
            Ok(socket) => break socket,
            Err(error) => {
                tracing::warn!(%error, endpoint, "cannot subscribe to the KV event publisher");
                tokio::time::sleep(RETRY_DELAY).await;
            }
        }
    };
    loop {
        let (sequence_number, payload) = match next_published(&mut socket).await {
            Ok(published) => published,
            Err(error) => {
                tracing::warn!(%error, "failed to read KV events from the scheduler");
                tokio::time::sleep(RETRY_DELAY).await;
                continue;
            }
        };
        if live.receiver_count() == 0 {
            continue;
        }
        // The decode walks every token id of the batch: keep it off the API
        // runtime, which serves requests. Readers see an undecodable batch as a gap.
        let decoded = tokio::task::spawn_blocking(move || decode_batch(sequence_number, &payload));
        let batch = match decoded.await {
            Ok(Ok(batch)) => batch,
            Ok(Err(error)) => {
                tracing::warn!(sequence_number, %error, "dropping an undecodable KV event batch");
                continue;
            }
            Err(error) => {
                tracing::warn!(sequence_number, %error, "dropping a KV event batch whose decode failed");
                continue;
            }
        };
        // Before the send: a snapshot taken once a reader has the batch must
        // wait for it.
        forwarded.send_modify(|next| *next = (*next).max(sequence_number + 1));
        // No receiver is not an error: readers come and go.
        let _ = live.send(Arc::new(batch));
    }
}

async fn subscribe(endpoint: &str) -> Result<SubSocket, zeromq::ZmqError> {
    let mut socket = SubSocket::new();
    socket.connect(endpoint).await?;
    socket.subscribe("").await?;
    Ok(socket)
}

/// The next batch the publisher sends, as `(sequence number, payload)`.
async fn next_published(socket: &mut SubSocket) -> Result<(u64, Bytes), PublisherError> {
    let message = socket.recv().await?;
    published_batch(&message.into_vec()).ok_or(PublisherError::Malformed)
}

/// One subscriber's position in the relay's stream.
pub(super) struct KvEventReader {
    live: broadcast::Receiver<Arc<pb::KvEventBatch>>,
    /// The sequence number of the next batch to yield; `None` until the
    /// reader's first batch.
    next: Option<u64>,
}

impl KvEventReader {
    /// The next batch, in increasing sequence-number order with gaps where
    /// batches were missed; `None` once the relay stops with the server.
    pub(super) async fn next_batch(&mut self) -> Option<Arc<pb::KvEventBatch>> {
        loop {
            let batch = match self.live.recv().await {
                Ok(batch) => batch,
                // The subscriber read slower than the relay forwarded.
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return None,
            };
            // Already yielded.
            if self.next.is_some_and(|next| batch.sequence_number < next) {
                continue;
            }
            self.next = Some(batch.sequence_number + 1);
            return Some(batch);
        }
    }
}

/// Why the publisher's next batch cannot be read.
#[derive(Debug, thiserror::Error)]
enum PublisherError {
    #[error(transparent)]
    Zmq(#[from] zeromq::ZmqError),
    #[error("malformed frame")]
    Malformed,
}

/// `(sequence number, payload)` of the frames `[topic, sequence number, payload]`.
fn published_batch(frames: &[Bytes]) -> Option<(u64, Bytes)> {
    let [_topic, sequence_number, payload] = frames else {
        return None;
    };
    let sequence_number = u64::from_be_bytes(sequence_number.as_ref().try_into().ok()?);
    Some((sequence_number, payload.clone()))
}
