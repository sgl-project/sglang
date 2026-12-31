//! Client for the engine's KV snapshot: its cache state right after one live batch.
//!
//! Wire contract: `ZmqEventPublisher._service_snapshot` in `disaggregation/kv_events.py`;
//! replies carry `[b"", KVSnapshotHeader, KVEventBatch]`, numbered `0..total`.
//! A cursor request is answered by `[b"", KVSnapshotHeader]` alone.

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

use anyhow::{anyhow, ensure, Context};
use bytes::Bytes;
use serde::de::{self, Deserializer, IgnoredAny, Visitor};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio::time::Instant;
use tracing::{debug, info, warn};
use zeromq::{DealerSocket, Socket, SocketRecv, SocketSend, ZmqMessage};

use super::subscriber::{SnapshotStep, WorkerEvent};
use super::tree::KvWorkerId;
use super::wire::{decode_event_batch, KvEventBatch};

/// `SNAPSHOT_REQUEST` in `kv_events.py`.
const SNAPSHOT_REQUEST: &[u8] = b"snapshot";
/// `CURSOR_REQUEST` in `kv_events.py`.
const CURSOR_REQUEST: &[u8] = b"cursor";
/// `SNAPSHOT_FORMAT` in `kv_events.py`.
const SNAPSHOT_FORMAT: u32 = 1;
/// `SnapshotStatus.OK` in `kv_events.py`.
const STATUS_OK: u32 = 0;
/// `ZmqEventPublisher.REPLAY_IDLE_TIMEOUT`, after which the engine drops a waiting request.
const SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(30);
/// How long live batches may wait behind one cursor request; arbitrary.
const CURSOR_TIMEOUT: Duration = Duration::from_secs(2);
/// Least time from the end of one snapshot request to the next; arbitrary.
const SNAPSHOT_INTERVAL: Duration = Duration::from_secs(30);
/// Live messages kept for one snapshot; past it the request is given up. Arbitrary.
const MAX_KEPT: usize = 20_000;

#[derive(Debug, PartialEq, Eq)]
struct PublisherId(Vec<u8>);

impl<'de> Deserialize<'de> for PublisherId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl Visitor<'_> for V {
            type Value = PublisherId;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("publisher id bytes")
            }
            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<PublisherId, E> {
                Ok(PublisherId(v.to_vec()))
            }
        }
        deserializer.deserialize_bytes(V)
    }
}

/// Field order is the wire order of `KVSnapshotHeader`.
#[derive(Deserialize)]
struct Header {
    format: u32,
    status: u32,
    cursor: i64,
    index: u32,
    total: u32,
    publisher_id: PublisherId,
    #[serde(rename = "topic")]
    _topic: IgnoredAny,
}

impl Header {
    fn into_coverage(self) -> Coverage {
        Coverage {
            cursor: self.cursor,
            publisher_id: self.publisher_id,
        }
    }
}

/// The live batches of one publisher up to `cursor`.
#[derive(Debug)]
pub(super) struct Coverage {
    pub cursor: i64,
    publisher_id: PublisherId,
}

impl Coverage {
    /// An unknown `earlier` counts as the same publisher.
    pub fn continues(&self, earlier: Option<&Coverage>) -> bool {
        earlier.is_none_or(|e| e.publisher_id == self.publisher_id)
    }

    /// The same publisher before its first batch.
    pub fn at_origin(self) -> Self {
        Self { cursor: -1, ..self }
    }

    /// Whether this live message is one of them.
    /// A restarted publisher reuses sequence numbers under another id, so both must match.
    fn includes(&self, live: &ZmqMessage) -> bool {
        let seq = live.get(1).and_then(|seq| seq.as_ref().try_into().ok());
        // The number first: finding the publisher id means reading the whole payload.
        seq.is_some_and(|seq| i64::from_be_bytes(seq) <= self.cursor) && self.same_publisher(live)
    }

    /// For a `[topic, seq, payload]` live message.
    fn same_publisher(&self, live: &ZmqMessage) -> bool {
        let id = live.get(2).map(|payload| {
            rmp_serde::from_slice::<(IgnoredAny, IgnoredAny, IgnoredAny, PublisherId)>(payload)
        });
        matches!(id, Some(Ok((_, _, _, id))) if id == self.publisher_id)
    }
}

/// The engine's answer to a cursor request.
pub(super) struct StreamHead {
    /// Every live batch published so far.
    pub published: Coverage,
    /// Whether the engine still keeps the state that a snapshot is taken from.
    pub has_snapshot: bool,
}

/// Keeps a rank's state equal to its engine's cache:
/// while the two may differ, loads a snapshot beside the live stream and swaps it in.
pub(super) struct SnapshotSync {
    /// `None` if the engine advertises no snapshot; nothing is ever in doubt then.
    endpoint: Option<String>,
    in_doubt: bool,
    next_request: Instant,
    load: Option<Load>,
    /// How far the engine's last snapshot or cursor reaches.
    pub coverage: Option<Coverage>,
}

struct Load {
    done: Pin<Box<dyn Future<Output = Option<Coverage>> + Send>>,
    kept: Kept,
}

/// Live messages since the request, each with its batch and those replay recovered before it.
type Kept = Vec<(ZmqMessage, Vec<(i64, KvEventBatch)>)>;

impl SnapshotSync {
    /// A new subscriber knows nothing of what the engine cached before.
    pub fn new(endpoint: Option<String>) -> Self {
        Self {
            in_doubt: endpoint.is_some(),
            endpoint,
            next_request: Instant::now(),
            load: None,
            coverage: None,
        }
    }

    /// Makes [`Self::loaded`] request a snapshot, if the engine advertises one.
    pub fn doubt(&mut self) {
        self.in_doubt = self.endpoint.is_some();
    }

    /// The publisher restarted: what a running load brings belongs to the old one.
    pub fn restarted(&mut self, now: Option<Coverage>) {
        self.load = None;
        self.next_request = Instant::now();
        self.coverage = now;
        self.doubt();
    }

    /// The snapshot endpoint, unless a load is running.
    pub fn idle(&self) -> Option<&str> {
        self.endpoint.as_deref().filter(|_| self.load.is_none())
    }

    pub fn includes(&self, live: &ZmqMessage) -> bool {
        self.coverage.as_ref().is_some_and(|c| c.includes(live))
    }

    /// Keeps a live message, and the `events` it led to, for a running load.
    pub fn keep(&mut self, live: ZmqMessage, events: &[WorkerEvent]) {
        let Some(load) = &mut self.load else { return };
        if load.kept.len() == MAX_KEPT {
            self.load = None;
            self.next_request = Instant::now() + SNAPSHOT_INTERVAL;
            return;
        }
        let batches = events.iter().filter_map(|event| match event {
            WorkerEvent::Batch { seq, batch, .. } => Some((*seq, batch.clone())),
            _ => None,
        });
        load.kept.push((live, batches.collect()));
    }

    /// Waits until a snapshot is loaded, requesting it if the rank is in doubt.
    /// Can be dropped and called again: the load itself lives in `self`.
    pub async fn loaded(&mut self, id: &KvWorkerId, tx: &mpsc::Sender<WorkerEvent>) -> Loaded {
        loop {
            let Some(load) = &mut self.load else {
                let Some(endpoint) = self.endpoint.clone().filter(|_| self.in_doubt) else {
                    return std::future::pending().await;
                };
                tokio::time::sleep_until(self.next_request).await;
                self.load = Some(Load {
                    done: Box::pin(forward_snapshot(id.clone(), endpoint, tx.clone())),
                    kept: Vec::new(),
                });
                continue;
            };
            let coverage = load.done.as_mut().await;
            let kept = self.load.take().map(|l| l.kept).unwrap_or_default();
            // The interval is for repeated repairs, not for the one after the first snapshot.
            let first = self.coverage.is_none() && coverage.is_some();
            let wait = if first {
                Duration::ZERO
            } else {
                SNAPSHOT_INTERVAL
            };
            self.next_request = Instant::now() + wait;
            // Without one the rank keeps its state and stays in doubt.
            if let Some(coverage) = coverage {
                return Loaded { coverage, kept };
            }
        }
    }

    /// Puts the live batches after the snapshot's cursor on top of it, and makes it the rank's state.
    /// Returns the last batch in it, or `None` once the pump is gone.
    pub async fn install(
        &mut self,
        id: &KvWorkerId,
        loaded: Loaded,
        tx: &mpsc::Sender<WorkerEvent>,
    ) -> Option<i64> {
        let Loaded { coverage, kept } = loaded;
        let mut last = coverage.cursor;
        self.in_doubt = false;
        for (live, batches) in kept {
            if !coverage.same_publisher(&live) {
                // Another publisher's: the engine restarted meanwhile.
                self.in_doubt = true;
                continue;
            }
            for (seq, batch) in batches {
                if seq > coverage.cursor {
                    self.in_doubt |= seq != last + 1;
                    last = seq;
                    forward(id, SnapshotStep::Batch(batch), tx).await?;
                }
            }
        }
        forward(id, SnapshotStep::Swap(last), tx).await?;
        self.coverage = Some(coverage);
        Some(last)
    }
}

/// A snapshot the pump holds beside the rank's state.
pub(super) struct Loaded {
    coverage: Coverage,
    kept: Kept,
}

async fn forward(
    id: &KvWorkerId,
    state: SnapshotStep,
    tx: &mpsc::Sender<WorkerEvent>,
) -> Option<()> {
    let worker = id.clone();
    let event = WorkerEvent::EngineSnapshot { worker, state };
    tx.send(event).await.ok()
}

/// Forwards the engine's snapshot, or that it has none to give or did not answer in time.
async fn forward_snapshot(
    id: KvWorkerId,
    endpoint: String,
    tx: mpsc::Sender<WorkerEvent>,
) -> Option<Coverage> {
    let request = request_snapshot(&id, &endpoint, &tx);
    let coverage = tokio::time::timeout(SNAPSHOT_TIMEOUT, request)
        .await
        .unwrap_or_else(|_| Err(anyhow!("no complete snapshot within {SNAPSHOT_TIMEOUT:?}")));
    match coverage {
        Ok(coverage) => {
            info!(
                worker = ?id,
                cursor = coverage.cursor,
                "kv-events: received the engine's snapshot",
            );
            Some(coverage)
        }
        Err(e) => {
            warn!(
                worker = ?id,
                endpoint,
                error = %e,
                "kv-events: no engine snapshot for this rank",
            );
            forward(&id, SnapshotStep::None, &tx).await?;
            None
        }
    }
}

/// Awaits `connect`, and after [`SNAPSHOT_TIMEOUT`] reports that there is no snapshot yet,
/// so that peers can seed the rank meanwhile.
pub(super) async fn report_slow_connect<T>(
    id: &KvWorkerId,
    connect: impl Future<Output = T>,
    tx: &mpsc::Sender<WorkerEvent>,
) -> T {
    tokio::pin!(connect);
    if let Ok(connected) = tokio::time::timeout(SNAPSHOT_TIMEOUT, &mut connect).await {
        return connected;
    }
    let (worker, state) = (id.clone(), SnapshotStep::None);
    // A closed channel ends the subscriber at its next live event.
    let _ = tx.send(WorkerEvent::EngineSnapshot { worker, state }).await;
    connect.await
}

/// Asks where the engine's live stream is, without a snapshot export.
/// `None` when no valid answer arrives in time.
pub(super) async fn request_cursor(id: &KvWorkerId, endpoint: &str) -> Option<StreamHead> {
    let answer = async {
        let mut dealer = send_request(endpoint, CURSOR_REQUEST).await?;
        let (header, _) = recv_reply(&mut dealer, 2).await?;
        anyhow::Ok(StreamHead {
            has_snapshot: header.status == STATUS_OK,
            published: header.into_coverage(),
        })
    };
    let answer = tokio::time::timeout(CURSOR_TIMEOUT, answer)
        .await
        .unwrap_or_else(|_| Err(anyhow!("no answer within {CURSOR_TIMEOUT:?}")));
    if let Err(e) = &answer {
        debug!(worker = ?id, endpoint, error = %e, "kv-events: no cursor for this rank");
    }
    answer.ok()
}

async fn send_request(endpoint: &str, kind: &'static [u8]) -> anyhow::Result<DealerSocket> {
    let mut dealer = DealerSocket::new();
    dealer.connect(endpoint).await?;
    let mut request = ZmqMessage::from(Bytes::new());
    request.push_back(Bytes::from_static(kind));
    dealer.send(request).await?;
    Ok(dealer)
}

async fn recv_reply(
    dealer: &mut DealerSocket,
    frames: usize,
) -> anyhow::Result<(Header, ZmqMessage)> {
    let reply = dealer.recv().await?;
    ensure!(reply.len() == frames, "reply has {} frames", reply.len());
    let header = reply.get(1).context("header frame")?;
    let header: Header = rmp_serde::from_slice(header).context("header")?;
    let format = header.format;
    ensure!(format == SNAPSHOT_FORMAT, "unknown format {format}");
    Ok((header, reply))
}

/// Forwards each chunk as it arrives.
async fn request_snapshot(
    id: &KvWorkerId,
    endpoint: &str,
    tx: &mpsc::Sender<WorkerEvent>,
) -> anyhow::Result<Coverage> {
    let mut dealer = send_request(endpoint, SNAPSHOT_REQUEST).await?;
    forward(id, SnapshotStep::Start, tx).await.context("pump")?;
    let mut received = 0;
    loop {
        let (header, reply) = recv_reply(&mut dealer, 3).await?;
        let status = header.status;
        ensure!(status == STATUS_OK, "engine answered status {status}");
        let (index, total) = (header.index, header.total);
        ensure!(
            index == received && index < total,
            "got chunk {index} of {total}, expected {received}"
        );
        let chunk = decode_event_batch(reply.get(2).context("batch frame")?)?;
        forward(id, SnapshotStep::Batch(chunk), tx)
            .await
            .context("pump")?;
        received += 1;
        if received == total {
            return Ok(header.into_coverage());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Batches that replay recovered while a snapshot was loading are part of the new state too.
    #[tokio::test]
    async fn a_swap_keeps_what_replay_recovered_during_the_load() {
        let id = KvWorkerId::new("http://w".into(), 0);
        let live = |seq: i64| {
            // [ts, events, dp rank, publisher id]
            let payload = [&[0x94, 0, 0x90, 0, 0xc4, 16][..], &[7; 16]].concat();
            let mut message = ZmqMessage::from(Bytes::new());
            message.push_back(Bytes::copy_from_slice(&seq.to_be_bytes()));
            message.push_back(payload.into());
            message
        };
        let event = |seq| WorkerEvent::Batch {
            worker: id.clone(),
            seq,
            batch: KvEventBatch {
                ts: 0.0,
                events: vec![],
                attn_dp_rank: None,
            },
        };
        let coverage = Coverage {
            cursor: 100,
            publisher_id: rmp_serde::from_slice(&[&[0xc4, 16][..], &[7; 16]].concat()).unwrap(),
        };
        let mut sync = SnapshotSync::new(Some(String::new()));
        sync.load = Some(Load {
            done: Box::pin(async { Some(coverage) }),
            kept: Vec::new(),
        });
        sync.keep(live(100), &[event(100)]);
        sync.keep(live(101), &[event(101)]);
        // 102 was lost, and replay gave it back.
        sync.keep(live(103), &[event(102), event(103)]);

        let (tx, mut rx) = mpsc::channel(8);
        let loaded = sync.loaded(&id, &tx).await;
        assert_eq!(sync.install(&id, loaded, &tx).await, Some(103));
        assert!(!sync.in_doubt);
        drop(tx);
        let mut steps = Vec::new();
        while let Some(WorkerEvent::EngineSnapshot { state, .. }) = rx.recv().await {
            steps.push(state);
        }
        assert_eq!(steps.len(), 4, "101, 102, 103 and the swap: {steps:?}");
        assert!(matches!(steps[3], SnapshotStep::Swap(103)));
    }
}
