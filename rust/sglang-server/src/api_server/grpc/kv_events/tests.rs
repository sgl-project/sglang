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

/// The service over a relay of `publisher`, and the sender that stops its streams.
fn service(publisher: &Publisher) -> (KvEventsService, watch::Sender<bool>) {
    let (stop, stopped) = watch::channel(false);
    let relay = KvEventRelay::start(&publisher.endpoint);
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
    rmp_serde::to_vec(&(0.5, [(); 0], 0)).unwrap().into()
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
            medium: Some("CPU_PINNED".into()),
            cache_salt: Some("salt".into()),
            session_id: Some("session".into()),
            lora_name: Some("adapter".into()),
            request_cache_salt: Some("request".into()),
            request_unsalted: false,
            ownership: Some("kvcr".into()),
            component_types: vec!["full".into(), "mamba".into()],
            mm_routing_spans: vec![
                pb::BlockMmRoutingSpans { spans: vec![image] },
                pb::BlockMmRoutingSpans { spans: vec![] },
            ],
        }),
        // An EAGLE page: `[token, next token]` pairs, and no parent.
        Event::BlockStored(pb::BlockStored {
            block_hashes: vec![11],
            token_ids: Some(TokenIds::Pairs(pb::TokenIdPairList {
                token_ids: vec![1, 2, 2, 3],
            })),
            block_size: 2,
            request_unsalted: true,
            ..Default::default()
        }),
        Event::BlockRemoved(pb::BlockRemoved {
            block_hashes: vec![-7],
            medium: Some("GPU".into()),
            ownership: Some("kvcr".into()),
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
async fn a_slow_reader_skips_batches_without_holding_back_the_others() {
    let mut publisher = Publisher::bind().await;
    let (service, _stop) = service(&publisher);
    let mut fast = subscribe(&service).await.unwrap();
    let mut slow = subscribe(&service).await.unwrap();
    publish_until_received(&mut publisher, 0, &mut fast).await;

    // `slow` is not polled while it falls more than LIVE_CAPACITY batches behind.
    let last = 2 * super::relay::LIVE_CAPACITY as u64;
    for sequence_number in 1..=last {
        publisher.publish(sequence_number, empty_batch()).await;
        let batch = next_batch(&mut fast).await.unwrap();
        assert_eq!(batch.sequence_number, sequence_number);
    }

    let mut received = Vec::new();
    while received.last() != Some(&last) {
        received.push(next_batch(&mut slow).await.unwrap().sequence_number);
    }
    assert!(
        received.windows(2).all(|pair| pair[0] < pair[1]),
        "{received:?}"
    );
    assert!(
        received.len() <= super::relay::LIVE_CAPACITY,
        "{received:?}"
    );
}

#[tokio::test]
async fn an_undecodable_batch_is_a_gap() {
    let mut publisher = Publisher::bind().await;
    let (service, _stop) = service(&publisher);
    let mut stream = subscribe(&service).await.unwrap();
    publish_until_received(&mut publisher, 0, &mut stream).await;

    // 0xc1 is never used in msgpack.
    publisher.publish(1, Bytes::from_static(b"\xc1")).await;
    publisher.publish(2, empty_batch()).await;
    let batch = next_batch(&mut stream).await.unwrap();
    assert_eq!(batch.sequence_number, 2);
}

#[tokio::test]
async fn a_batch_received_while_a_drop_report_is_pending_is_kept() {
    let mut publisher = Publisher::bind().await;
    let (service, _stop) = service(&publisher);
    let mut stream = subscribe(&service).await.unwrap();
    publish_until_received(&mut publisher, 0, &mut stream).await;

    // The second drop leaves a report pending, so batch 3 is received under its deadline.
    publisher.publish(1, Bytes::from_static(b"\xc1")).await;
    publisher.publish(2, Bytes::from_static(b"\xc1")).await;
    publisher.publish(3, empty_batch()).await;
    let batch = next_batch(&mut stream).await.unwrap();
    assert_eq!(batch.sequence_number, 3);
}

#[tokio::test]
async fn a_batch_decoded_off_the_runtime_keeps_its_place() {
    #[derive(serde::Serialize)]
    struct BlockStored {
        #[serde(rename = "type")]
        kind: &'static str,
        block_hashes: [i64; 1],
        token_ids: Vec<(u64, u64)>,
        block_size: u32,
    }

    let mut publisher = Publisher::bind().await;
    let (service, _stop) = service(&publisher);
    let mut stream = subscribe(&service).await.unwrap();
    publish_until_received(&mut publisher, 0, &mut stream).await;

    // 4k EAGLE pairs of 5-byte ids: well above the inline-decode limit.
    let pairs: Vec<(u64, u64)> = (0..4096).map(|i| (100_000 + i, 100_001 + i)).collect();
    let event = BlockStored {
        kind: "BlockStored",
        block_hashes: [1],
        token_ids: pairs.clone(),
        block_size: 4096,
    };
    let large: Bytes = rmp_serde::to_vec_named(&(0.5, [event], 0)).unwrap().into();
    assert!(
        large.len() >= super::relay::INLINE_DECODE_BYTES,
        "{}",
        large.len()
    );

    publisher.publish(1, empty_batch()).await;
    publisher.publish(2, large).await;
    publisher.publish(3, empty_batch()).await;
    let mut received = Vec::new();
    for _ in 1..=3 {
        received.push(next_batch(&mut stream).await.unwrap());
    }
    let numbers: Vec<u64> = received.iter().map(|batch| batch.sequence_number).collect();
    assert_eq!(numbers, [1, 2, 3]);
    let Some(pb::kv_cache_event::Event::BlockStored(stored)) = &received[1].events[0].event else {
        panic!("{:?}", received[1]);
    };
    let flat: Vec<u64> = pairs
        .iter()
        .flat_map(|&(token, next)| [token, next])
        .collect();
    let expected = pb::block_stored::TokenIds::Pairs(pb::TokenIdPairList { token_ids: flat });
    assert_eq!(stored.token_ids, Some(expected));
}

#[tokio::test]
async fn a_stopped_relay_ends_open_streams_and_refuses_new_ones() {
    let mut publisher = Publisher::bind().await;
    let (_stop, stopped) = watch::channel(false);
    let (relay, follower) = KvEventRelay::spawn(&publisher.endpoint);
    let service = KvEventsService::new(Some(relay), stopped);
    let mut open = subscribe(&service).await.unwrap();
    publish_until_received(&mut publisher, 0, &mut open).await;

    follower.abort();
    let status = next_batch(&mut open).await.unwrap_err();
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status}");
    let status = subscribe(&service).await.err().expect("a status");
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status}");
}
