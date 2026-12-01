use std::path::PathBuf;
use std::time::Duration;

use bytes::Bytes;
use futures::StreamExt;
use zeromq::{PubSocket, Socket, SocketSend};

use super::*;

const TIMEOUT: Duration = Duration::from_secs(5);

type Batches = ResponseStream<pb::KvEventBatch>;

/// Stand-in for `ZmqEventPublisher`'s PUB socket, with whatever sequence
/// numbers a test asks for.
struct Publisher {
    dir: PathBuf,
    endpoint: String,
    events: PubSocket,
}

impl Publisher {
    async fn bind() -> Self {
        let dir = std::env::temp_dir().join(format!("kv-events-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let endpoint = format!("ipc://{}/events", dir.display());
        let mut events = PubSocket::new();
        events.bind(&endpoint).await.unwrap();
        Self {
            dir,
            endpoint,
            events,
        }
    }

    /// Send `[topic, sequence number, payload]`, as `ZmqEventPublisher` does.
    async fn publish(&mut self, sequence_number: u64, payload: Bytes) {
        let sequence_number = Bytes::copy_from_slice(&sequence_number.to_be_bytes());
        let frames = vec![Bytes::new(), sequence_number, payload];
        self.events.send(frames.try_into().unwrap()).await.unwrap();
    }
}

impl Drop for Publisher {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The service over a relay of `publisher`, with snapshots, and the sender
/// that stops its streams.
fn service(publisher: &Publisher) -> (KvEventsService, watch::Sender<bool>) {
    service_with(publisher, true)
}

fn service_with(
    publisher: &Publisher,
    grpc_snapshot: bool,
) -> (KvEventsService, watch::Sender<bool>) {
    let (stop, stopped) = watch::channel(false);
    let relay = KvEventRelay::start(&publisher.endpoint, grpc_snapshot);
    (KvEventsService::new(Some(relay), stopped), stop)
}

async fn subscribe(service: &KvEventsService) -> Result<Batches, Status> {
    let request = pb::SubscribeKvEventsRequest {};
    Ok(service
        .subscribe_kv_events(Request::new(request))
        .await?
        .into_inner())
}

async fn next_batch(stream: &mut Batches) -> Result<pb::KvEventBatch, Status> {
    tokio::time::timeout(TIMEOUT, stream.next())
        .await
        .expect("no batch in time")
        .expect("the stream ended")
}

/// `[ts, events, attn_dp_rank]` with no events.
fn empty_batch() -> Bytes {
    batch(&[])
}

/// `[ts, events, attn_dp_rank]`, the events as msgspec encodes them.
fn batch(events: &[serde_json::Value]) -> Bytes {
    rmp_serde::to_vec(&(0.5, events, 0)).unwrap().into()
}

/// A device-tier store of two-token blocks: block `hash` holds `[hash, hash + 100]`.
fn stored(block_hashes: &[i64], parent_block_hash: Option<i64>) -> serde_json::Value {
    let token_ids: Vec<i64> = (block_hashes.iter())
        .flat_map(|hash| [*hash, hash + 100])
        .collect();
    serde_json::json!({
        "type": "BlockStored",
        "block_hashes": block_hashes,
        "parent_block_hash": parent_block_hash,
        "token_ids": token_ids,
        "block_size": 2,
        "lora_id": null,
        "medium": "GPU",
        "session_id": "session",
    })
}

/// A snapshot's stores and its end.
async fn snapshot(
    service: &KvEventsService,
) -> Result<(Vec<pb::BlockStored>, pb::KvSnapshotEnd), Status> {
    use pb::get_kv_snapshot_response::Item;
    let request = Request::new(pb::GetKvSnapshotRequest {});
    let mut responses = service.get_kv_snapshot(request).await?.into_inner();
    let mut stored = Vec::new();
    loop {
        match responses.next().await.expect("an end")?.item {
            Some(Item::Blocks(blocks)) => stored.extend(blocks.stored),
            Some(Item::End(end)) => {
                assert!(responses.next().await.is_none(), "`end` is last");
                return Ok((stored, end));
            }
            None => panic!("a response without an item"),
        }
    }
}

/// Publish an empty batch until `stream` yields it. A PUB socket drops what
/// it sends before the subscription reaches it, and readers skip the repeats.
async fn publish_until_received(
    publisher: &mut Publisher,
    sequence_number: u64,
    stream: &mut Batches,
) -> pb::KvEventBatch {
    let received = async {
        loop {
            publisher.publish(sequence_number, empty_batch()).await;
            let batch = tokio::time::timeout(Duration::from_millis(20), stream.next());
            if let Ok(Some(Ok(batch))) = batch.await {
                return batch;
            }
        }
    };
    tokio::time::timeout(TIMEOUT, received)
        .await
        .unwrap_or_else(|_| panic!("no batch {sequence_number} in time"))
}

/// A batch with every event type and field: the bytes `ZmqEventPublisher`
/// sends for it (`testdata/kv_event_batch.hex`, which `test_kv_events.py`
/// compares with msgspec's encoding), and the message the stream carries.
fn batch_with_every_field() -> (Bytes, pb::KvEventBatch) {
    use pb::block_stored::TokenIds;
    use pb::kv_cache_event::Event;

    let payload = include_str!("../../../../testdata/kv_event_batch.hex").trim();
    let payload: Vec<u8> = (0..payload.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&payload[i..i + 2], 16).unwrap())
        .collect();

    let image = pb::MmRoutingSpan {
        start: 0,
        length: 1,
        label: "image".into(),
    };
    let events = vec![
        Event::BlockStored(pb::BlockStored {
            block_hashes: vec![-7, 1 << 62],
            parent_block_hash: Some(-1),
            token_ids: Some(TokenIds::Single(pb::TokenIdList {
                token_ids: vec![1, 2, 1 << 40, 3],
            })),
            block_size: 2,
            lora_id: Some(5),
            medium: Some("CPU_PINNED".into()),
            cache_salt: Some("salt".into()),
            session_id: Some("session".into()),
            lora_name: Some("adapter".into()),
            mm_routing_spans: vec![
                pb::BlockMmRoutingSpans { spans: vec![image] },
                pb::BlockMmRoutingSpans { spans: vec![] },
            ],
        }),
        // An EAGLE page: `[token, next token]` pairs, and no parent.
        Event::BlockStored(pb::BlockStored {
            block_hashes: vec![11],
            token_ids: Some(TokenIds::Pairs(pb::TokenIdPairList {
                pairs: [(1, 2), (2, 3)]
                    .map(|(first, second)| pb::TokenIdPair { first, second })
                    .into(),
            })),
            block_size: 2,
            ..Default::default()
        }),
        Event::BlockRemoved(pb::BlockRemoved {
            block_hashes: vec![-7],
            medium: Some("GPU".into()),
        }),
        Event::AllBlocksCleared(pb::AllBlocksCleared {}),
    ];
    let streamed = pb::KvEventBatch {
        sequence_number: 0,
        ts: 1.5,
        attn_dp_rank: Some(3),
        events: events
            .into_iter()
            .map(|event| pb::KvCacheEvent { event: Some(event) })
            .collect(),
    };
    (payload.into(), streamed)
}

#[tokio::test]
async fn stream_carries_every_field_until_shutdown() {
    let mut publisher = Publisher::bind().await;
    let (service, stop) = service(&publisher);

    let mut live = subscribe(&service).await.unwrap();
    publish_until_received(&mut publisher, 0, &mut live).await;
    let (payload, mut every_field) = batch_with_every_field();
    every_field.sequence_number = 1;
    publisher.publish(1, payload).await;
    assert_eq!(next_batch(&mut live).await.unwrap(), every_field);

    // A shutdown ends the open streams, which it would otherwise wait for.
    stop.send(true).unwrap();
    let status = next_batch(&mut live).await.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status}");
}

#[tokio::test]
async fn missed_batch_leaves_a_gap_in_the_sequence_numbers() {
    let mut publisher = Publisher::bind().await;
    let (service, _stop) = service(&publisher);
    let mut stream = subscribe(&service).await.unwrap();
    publish_until_received(&mut publisher, 0, &mut stream).await;

    // The PUB socket dropped batch 1.
    publisher.publish(2, empty_batch()).await;
    let batch = next_batch(&mut stream).await.unwrap();
    assert_eq!(batch.sequence_number, 2);
}

#[tokio::test]
async fn kv_events_off_is_a_failed_precondition() {
    let (_stop, stopped) = watch::channel(false);
    let service = KvEventsService::new(None, stopped);
    let status = subscribe(&service).await.err().expect("a status");
    assert_eq!(status.code(), tonic::Code::FailedPrecondition, "{status}");
}

#[tokio::test]
async fn snapshot_holds_every_batch_a_subscriber_received() {
    let mut publisher = Publisher::bind().await;
    let (service, stop) = service(&publisher);
    let mut live = subscribe(&service).await.unwrap();
    publish_until_received(&mut publisher, 0, &mut live).await;

    // Two prompts share blocks 1 and 2, which the second stores again; then
    // the second prompt's last block is evicted.
    let prompts = [stored(&[1, 2, 3], None), stored(&[1, 2, 4, 5], None)];
    publisher.publish(1, batch(&prompts)).await;
    let evicted = serde_json::json!({"type": "BlockRemoved", "block_hashes": [5], "medium": "GPU"});
    publisher.publish(2, batch(&[evicted])).await;
    for sequence_number in [1, 2] {
        assert_eq!(
            next_batch(&mut live).await.unwrap().sequence_number,
            sequence_number
        );
    }

    let (snapshot, end) = snapshot(&service).await.unwrap();
    assert_eq!((end.next_sequence_number, end.complete), (3, true));
    // The stores that recreate the held blocks, each after its parent, without the session.
    let expected = [
        stored(&[1, 2], None),
        stored(&[3], Some(2)),
        stored(&[4], Some(2)),
    ];
    let expected = wire::decode_batch(0, &batch(&expected)).unwrap().events;
    let expected = expected.into_iter().map(|event| match event.event {
        Some(pb::kv_cache_event::Event::BlockStored(store)) => pb::BlockStored {
            session_id: None,
            ..store
        },
        _ => unreachable!(),
    });
    assert_eq!(snapshot, expected.collect::<Vec<_>>());

    // A shutdown ends a snapshot that its client has not read.
    let request = Request::new(pb::GetKvSnapshotRequest {});
    let mut unread = service.get_kv_snapshot(request).await.unwrap().into_inner();
    stop.send(true).unwrap();
    let status = unread.next().await.expect("a status").unwrap_err();
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status}");
}

#[tokio::test]
async fn snapshot_waits_for_the_batches_a_subscriber_has_received() {
    let mut publisher = Publisher::bind().await;
    let (service, _stop) = service(&publisher);
    let mut live = subscribe(&service).await.unwrap();
    // Stall the fold. Sent once the blocks are locked, and again to unlock them.
    let snapshots = service.relay.as_ref().unwrap().snapshots.as_ref().unwrap();
    let blocks = snapshots.blocks.clone();
    let (hold, held) = std::sync::mpsc::sync_channel(0);
    std::thread::spawn(move || {
        let _blocks = blocks.lock().unwrap();
        hold.send(()).and_then(|()| hold.send(()))
    });
    held.recv().unwrap();
    publish_until_received(&mut publisher, 0, &mut live).await;

    // A client that subscribed first drops the batches below the snapshot's
    // end, so the snapshot is not cut before the blocks hold batch 0.
    let request = Request::new(pb::GetKvSnapshotRequest {});
    let early = tokio::time::timeout(Duration::from_millis(100), service.get_kv_snapshot(request));
    assert!(
        early.await.is_err(),
        "the snapshot did not wait for batch 0"
    );
    held.recv().unwrap();
    let (_, end) = snapshot(&service).await.unwrap();
    assert_eq!(end.next_sequence_number, 1);
}

#[tokio::test]
async fn snapshot_is_incomplete_after_a_gap_until_the_cache_is_cleared() {
    let mut publisher = Publisher::bind().await;
    let (service, _stop) = service(&publisher);
    let mut live = subscribe(&service).await.unwrap();
    publish_until_received(&mut publisher, 0, &mut live).await;
    assert!(snapshot(&service).await.unwrap().1.complete);

    // The PUB socket dropped batch 1.
    publisher.publish(2, empty_batch()).await;
    next_batch(&mut live).await.unwrap();
    assert!(!snapshot(&service).await.unwrap().1.complete);

    let cleared = serde_json::json!({"type": "AllBlocksCleared"});
    publisher.publish(3, batch(&[cleared])).await;
    next_batch(&mut live).await.unwrap();
    let (snapshot, end) = snapshot(&service).await.unwrap();
    assert!(snapshot.is_empty() && end.complete);
}

#[tokio::test]
async fn snapshot_can_be_turned_off_and_the_stream_kept() {
    let mut publisher = Publisher::bind().await;
    let (service, _stop) = service_with(&publisher, false);
    let status = snapshot(&service).await.expect_err("a status");
    assert_eq!(status.code(), tonic::Code::FailedPrecondition, "{status}");

    let mut stream = subscribe(&service).await.unwrap();
    publish_until_received(&mut publisher, 0, &mut stream).await;
}
