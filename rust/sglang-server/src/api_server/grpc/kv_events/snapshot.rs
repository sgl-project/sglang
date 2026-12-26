//! Forwards the snapshot of the scheduler's `ZmqEventPublisher` from its
//! snapshot endpoint (`python/sglang/srt/disaggregation/kv_events.py`): the
//! publisher keeps the cache state, and this server keeps none.

use std::fmt;
use std::time::Duration;

use bytes::Bytes;
use serde::Deserialize;
use serde::de::{self, Deserializer, IgnoredAny, SeqAccess, Visitor};
use sglang_api_types::api::v1 as pb;
use tonic::Status;
use zeromq::{DealerSocket, Socket, SocketRecv, SocketSend, ZmqMessage};

use super::relay::decode;

/// `SNAPSHOT_REQUEST` of the publisher.
const SNAPSHOT_REQUEST: &[u8] = b"snapshot";
/// `SNAPSHOT_FORMAT` of the publisher; it bumps it on any incompatible change.
const SNAPSHOT_FORMAT: u32 = 1;
/// Longest wait for the publisher's next message. The publisher drops a
/// request that waited 30 s for its turn and expires a reply with no send
/// progress for 30 s (`REPLAY_IDLE_TIMEOUT`); a little more covers both.
pub(super) const REPLY_TIMEOUT: Duration = Duration::from_secs(35);

/// `SnapshotStatus` of the publisher.
const STATUS_OK: u32 = 0;
const STATUS_FAILED: u32 = 1;
const STATUS_BUSY: u32 = 2;

/// `KVSnapshotHeader`, the positional array
/// `[format, status, cursor, index, total, publisher_id, topic]`. Elements
/// after `total` are ignored: this server serves neither of them.
struct Header {
    format: u32,
    status: u32,
    /// The last live batch the snapshot includes; -1 before the first.
    cursor: i64,
    index: u64,
    total: u64,
}

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct HeaderVisitor;

        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = Header;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a KV snapshot header array")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Header, A::Error> {
                let mut next = |index| {
                    seq.next_element::<i64>()?
                        .ok_or_else(|| de::Error::invalid_length(index, &self))
                };
                let [format, status, cursor, index, total] =
                    [next(0)?, next(1)?, next(2)?, next(3)?, next(4)?];
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                let unsigned = |value: i64| {
                    u64::try_from(value)
                        .map_err(|_| de::Error::custom(format!("negative header field {value}")))
                };
                Ok(Header {
                    format: unsigned(format)? as u32,
                    status: unsigned(status)? as u32,
                    cursor,
                    index: unsigned(index)?,
                    total: unsigned(total)?,
                })
            }
        }

        deserializer.deserialize_seq(HeaderVisitor)
    }
}

/// A snapshot from the publisher at `endpoint`, as the RPC's responses.
pub(super) fn snapshot(
    endpoint: String,
) -> impl futures::Stream<Item = Result<pb::GetKvSnapshotResponse, Status>> + Send + 'static {
    async_stream::try_stream! {
        let mut socket = DealerSocket::new();
        within(socket.connect(&endpoint)).await?;
        // A DEALER sends the empty delimiter a REQ socket would.
        let request = ZmqMessage::try_from(vec![Bytes::new(), Bytes::from_static(SNAPSHOT_REQUEST)])
            .expect("two frames");
        within(socket.send(request)).await?;
        let mut expected = 0;
        loop {
            let (header, batch) = chunk(within(socket.recv()).await?.into_vec())?;
            check(&header, expected)?;
            let blocks = stores(decode(0, batch).await.map_err(protocol_error)?)?;
            yield response(pb::get_kv_snapshot_response::Item::Blocks(blocks));
            expected += 1;
            if expected == header.total {
                // The cursor is at least -1.
                let next_sequence_number = (header.cursor + 1) as u64;
                yield response(pb::get_kv_snapshot_response::Item::End(pb::KvSnapshotEnd {
                    next_sequence_number,
                }));
                break;
            }
        }
    }
}

fn response(item: pb::get_kv_snapshot_response::Item) -> pb::GetKvSnapshotResponse {
    pb::GetKvSnapshotResponse { item: Some(item) }
}

/// The header and batch of the frames `[empty delimiter, header, batch]`.
fn chunk(frames: Vec<Bytes>) -> Result<(Header, Bytes), Status> {
    let [delimiter, header, batch] = <[Bytes; 3]>::try_from(frames)
        .map_err(|frames| protocol_error(format!("{} frames, not 3", frames.len())))?;
    if !delimiter.is_empty() {
        return Err(protocol_error("no empty delimiter"));
    }
    let header = rmp_serde::from_slice(&header).map_err(protocol_error)?;
    Ok((header, batch))
}

/// Errors unless `header` is the OK chunk numbered `expected`.
fn check(header: &Header, expected: u64) -> Result<(), Status> {
    if header.format != SNAPSHOT_FORMAT {
        return Err(protocol_error(format!(
            "snapshot format {}, not {SNAPSHOT_FORMAT}",
            header.format
        )));
    }
    match header.status {
        STATUS_OK => {}
        STATUS_FAILED => {
            return Err(Status::failed_precondition(
                "the scheduler's KV snapshot state failed; there is no snapshot until it restarts",
            ));
        }
        STATUS_BUSY => {
            return Err(Status::unavailable(
                "the scheduler's KV snapshot endpoint is busy; retry shortly",
            ));
        }
        other => return Err(protocol_error(format!("snapshot status {other}"))),
    }
    if header.index != expected || header.index >= header.total || header.cursor < -1 {
        return Err(protocol_error(format!(
            "chunk {} of {} at cursor {}, expected chunk {expected}",
            header.index, header.total, header.cursor
        )));
    }
    Ok(())
}

/// The stores of a snapshot chunk, which holds nothing else.
fn stores(batch: pb::KvEventBatch) -> Result<pb::KvSnapshotBlocks, Status> {
    let stored = batch
        .events
        .into_iter()
        .map(|event| match event.event {
            Some(pb::kv_cache_event::Event::BlockStored(stored)) => Ok(stored),
            _ => Err(protocol_error("an event other than BlockStored")),
        })
        .collect::<Result<_, _>>()?;
    Ok(pb::KvSnapshotBlocks { stored })
}

/// `operation`, unless the publisher takes longer than `REPLY_TIMEOUT`.
async fn within<T>(
    operation: impl std::future::Future<Output = Result<T, zeromq::ZmqError>>,
) -> Result<T, Status> {
    match tokio::time::timeout(REPLY_TIMEOUT, operation).await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => Err(Status::unavailable(format!(
            "the scheduler's KV snapshot endpoint failed: {error}"
        ))),
        Err(_) => Err(Status::unavailable(
            "the scheduler's KV snapshot endpoint did not answer in time; retry",
        )),
    }
}

fn protocol_error(error: impl std::fmt::Display) -> Status {
    Status::internal(format!("malformed KV snapshot from the scheduler: {error}"))
}
