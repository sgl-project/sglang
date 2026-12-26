//! Follows the scheduler's `ZmqEventPublisher` over its private PUB socket
//! (`python/sglang/srt/disaggregation/kv_events.py`) and forwards its batches
//! live. The relay keeps no history: a reader that misses a batch skips it,
//! and its client sees the gap in the sequence numbers.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use sglang_api_types::api::v1 as pb;
use tokio::sync::broadcast;
use tokio::time::Instant;
use zeromq::{Socket, SocketRecv, SubSocket};

use super::wire::decode_batch;

/// Live batches a reader may fall behind by before it skips some. Arbitrary;
/// each holds a decoded batch, about 16 bytes per token at page size 1.
pub(super) const LIVE_CAPACITY: usize = 128;
/// Pause after a failed read from the publisher. Arbitrary.
const RETRY_DELAY: Duration = Duration::from_secs(1);
/// Smaller payloads decode inline: below about 1k tokens, the hop to the
/// blocking pool costs more than the decode. Measured; re-tune with the decoder.
pub(super) const INLINE_DECODE_BYTES: usize = 16 * 1024;
/// Least time between two warnings about dropped batches. Arbitrary.
const DROP_WARN_INTERVAL: Duration = Duration::from_secs(10);

pub(crate) struct KvEventRelay {
    /// Weak: `follow` holds the only sender, so the streams end if it stops.
    live: broadcast::WeakSender<Arc<pb::KvEventBatch>>,
}

impl KvEventRelay {
    /// Follow the publisher until the runtime stops.
    pub(crate) fn start(endpoint: &str) -> Self {
        Self::spawn(endpoint).0
    }

    /// The relay, and the task that follows the publisher for it.
    pub(super) fn spawn(endpoint: &str) -> (Self, tokio::task::JoinHandle<()>) {
        let (live, _) = broadcast::channel(LIVE_CAPACITY);
        let weak = live.downgrade();
        let follower = tokio::spawn(follow(endpoint.to_owned(), live));
        (Self { live: weak }, follower)
    }

    /// A reader of the batches forwarded from now on; `None` once the relay
    /// has stopped.
    pub(super) fn reader(&self) -> Option<KvEventReader> {
        Some(KvEventReader {
            live: self.live.upgrade()?.subscribe(),
            next: None,
        })
    }
}

async fn follow(endpoint: String, live: broadcast::Sender<Arc<pb::KvEventBatch>>) {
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
    let mut dropped = DroppedBatches::default();
    loop {
        let published = match dropped.next_report() {
            // `recv` reads a stream, so dropping it at the deadline loses nothing.
            Some(deadline) => tokio::select! {
                published = next_published(&mut socket) => published,
                _ = tokio::time::sleep_until(deadline) => {
                    dropped.report_if_due();
                    continue;
                }
            },
            None => next_published(&mut socket).await,
        };
        let (sequence_number, payload) = match published {
            Ok(published) => published,
            Err(PublisherError::Malformed) => {
                dropped.record(None, "malformed frame".into());
                continue;
            }
            Err(error) => {
                tracing::warn!(%error, "failed to read KV events from the scheduler");
                tokio::time::sleep(RETRY_DELAY).await;
                continue;
            }
        };
        if live.receiver_count() == 0 {
            continue;
        }
        // Readers see an undecodable batch as a gap.
        match decode(sequence_number, payload).await {
            // No receiver is not an error: readers come and go.
            Ok(batch) => drop(live.send(Arc::new(batch))),
            Err(error) => dropped.record(Some(sequence_number), error),
        }
    }
}

/// The decode walks every token id of the batch: a large one runs off the API
/// runtime, which serves requests.
pub(super) async fn decode(
    sequence_number: u64,
    payload: Bytes,
) -> Result<pb::KvEventBatch, String> {
    if payload.len() < INLINE_DECODE_BYTES {
        return decode_batch(sequence_number, &payload).map_err(|error| error.to_string());
    }
    match tokio::task::spawn_blocking(move || decode_batch(sequence_number, &payload)).await {
        Ok(decoded) => decoded.map_err(|error| error.to_string()),
        Err(error) => Err(format!("the decode failed: {error}")),
    }
}

/// Warns about dropped batches at most once per `DROP_WARN_INTERVAL`, with the
/// count since the last warning, so a stream of bad batches cannot flood the log.
#[derive(Default)]
struct DroppedBatches {
    /// Dropped since the last warning, and the latest of them.
    unreported: u64,
    latest: Option<(Option<u64>, String)>,
    last_warning: Option<Instant>,
}

impl DroppedBatches {
    fn record(&mut self, sequence_number: Option<u64>, error: String) {
        self.unreported += 1;
        self.latest = Some((sequence_number, error));
        self.report_if_due();
    }

    /// When the unreported drops are due, if there are any.
    fn next_report(&self) -> Option<Instant> {
        let last_warning = self.last_warning?;
        (self.unreported > 0).then(|| last_warning + DROP_WARN_INTERVAL)
    }

    fn report_if_due(&mut self) {
        let now = Instant::now();
        if self.next_report().is_some_and(|due| now < due) {
            return;
        }
        let Some((sequence_number, error)) = self.latest.take() else {
            return;
        };
        tracing::warn!(
            sequence_number,
            error,
            dropped = self.unreported,
            "dropping KV event batches the relay cannot read"
        );
        self.unreported = 0;
        self.last_warning = Some(now);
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
    /// batches were missed; `None` once the relay stops.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn the_rest_of_a_burst_of_drops_is_reported_at_the_deadline() {
        let mut dropped = DroppedBatches::default();
        dropped.record(Some(1), "bad".into());
        assert_eq!(dropped.unreported, 0, "the first drop is reported at once");

        dropped.record(Some(2), "bad".into());
        dropped.record(Some(3), "bad".into());
        assert_eq!(dropped.unreported, 2);
        let due = Instant::now() + DROP_WARN_INTERVAL;
        assert_eq!(dropped.next_report(), Some(due));

        tokio::time::advance(DROP_WARN_INTERVAL - Duration::from_millis(1)).await;
        dropped.report_if_due();
        assert_eq!(dropped.unreported, 2);

        tokio::time::advance(Duration::from_millis(1)).await;
        dropped.report_if_due();
        assert_eq!(dropped.unreported, 0);
        assert_eq!(dropped.next_report(), None);
    }
}
