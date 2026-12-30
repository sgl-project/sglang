// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! KV events over ZMQ, through the bridge and the in-memory server, to a
//! prefix query.

#[path = "common/net.rs"]
mod test_net;
#[path = "common/zmq.rs"]
mod test_zmq;

use std::time::Duration;

use rmpv::Value;
use sgl_kv_indexer::bridge::{run_bridge, BridgeConfig};
use sgl_kv_indexer::pb::TierType;
use sgl_kv_indexer::{
    server_builder, GrpcPrefixIndex, InMemoryKvIndexerBackend, KvIndexerService, PrefixIndex,
    PrefixIndexConfig, PrefixOutcome,
};
use test_net::free_addr;
use test_zmq::{bind_zmq_pub, zmq_multipart};
use zeromq::{PubSocket, SocketSend};

const BLOCK: i64 = 7;

struct Worker {
    publisher: PubSocket,
    index: GrpcPrefixIndex,
    seq: u64,
    marker: i64,
}

impl Worker {
    async fn start() -> Self {
        let addr = free_addr();
        tokio::spawn(
            server_builder()
                .add_service(KvIndexerService::new(InMemoryKvIndexerBackend::new()).into_server())
                .serve(addr),
        );
        let (publisher, event_endpoint) = bind_zmq_pub().await;
        let indexer_endpoint = format!("http://{addr}");
        tokio::spawn(run_bridge(BridgeConfig {
            worker_id: "w1".to_string(),
            worker_address: "http://10.0.0.1:8000".to_string(),
            event_endpoint,
            event_topic: String::new(),
            indexer_endpoint: indexer_endpoint.clone(),
            clear_tiers: vec![TierType::TierHbm as i32],
            cache_spec: None,
            mooncake: None,
        }));
        let index = GrpcPrefixIndex::new(PrefixIndexConfig {
            endpoint: indexer_endpoint,
            query_deadline: Duration::from_secs(2),
            max_inflight: 4,
        })
        .unwrap();
        let mut worker = Self {
            publisher,
            index,
            seq: 0,
            marker: 1000,
        };
        // PUB drops what it sends before the bridge has subscribed.
        while !worker.holds(worker.marker).await {
            worker.send(vec![stored(worker.marker)]).await;
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        worker
    }

    async fn holds(&self, hash: i64) -> bool {
        matches!(
            self.index.match_prefix(vec![hash]).await,
            Ok(PrefixOutcome::Matched { .. })
        )
    }

    async fn send(&mut self, events: Vec<Value>) {
        let batch = Value::Array(vec![Value::from(1.0), Value::Array(events)]);
        let mut payload = Vec::new();
        rmpv::encode::write_value(&mut payload, &batch).unwrap();
        self.publisher
            .send(zmq_multipart(self.seq, payload))
            .await
            .unwrap();
        self.seq += 1;
    }

    /// Whether the indexer holds [`BLOCK`] once `event` is applied.
    async fn holds_block_after(&mut self, event: Value) -> bool {
        self.marker += 1;
        self.send(vec![event, stored(self.marker)]).await;
        let applied = async {
            while !self.holds(self.marker).await {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(10), applied)
            .await
            .expect("batch applied");
        self.holds(BLOCK).await
    }
}

fn event(kind: &str, hash: i64) -> Value {
    Value::Map(vec![
        (Value::from("type"), Value::from(kind)),
        (
            Value::from("block_hashes"),
            Value::Array(vec![Value::from(hash)]),
        ),
        (Value::from("medium"), Value::from("GPU")),
    ])
}

fn stored(hash: i64) -> Value {
    event("BlockStored", hash)
}

fn removed(hash: i64) -> Value {
    event("BlockRemoved", hash)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_block_stored_twice_is_held_until_its_second_removal() {
    let mut worker = Worker::start().await;
    assert!(worker.holds_block_after(stored(BLOCK)).await);
    assert!(worker.holds_block_after(stored(BLOCK)).await);
    assert!(worker.holds_block_after(removed(BLOCK)).await);
    assert!(!worker.holds_block_after(removed(BLOCK)).await);
}

/// The worker has no copy left, so the index must not keep the block.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lost_removal_does_not_leave_a_stale_block() {
    let mut worker = Worker::start().await;
    assert!(worker.holds_block_after(stored(BLOCK)).await);
    worker.seq += 1;
    assert!(worker.holds_block_after(stored(BLOCK)).await);
    assert!(!worker.holds_block_after(removed(BLOCK)).await);
}
