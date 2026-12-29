//! `grpc.health.v1` on the node's first listener, over every DP rank on the
//! node. `inference` is SERVING only while every rank can serve new requests:
//! probed healthy, and neither paused nor blocked by a weight, memory or
//! cache operation. `liveness` is SERVING unless a rank needs a restart: a
//! dead thread, a scheduler that stopped while nothing blocks it, or a rank
//! that does not answer. One check of the base port covers the node; the
//! other ranks are asked over the control fan-out.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures::future::BoxFuture;
use tonic_health::ServingStatus;
use tonic_health::pb::health_server::{Health, HealthServer};
use tonic_health::server::HealthReporter;

use crate::api_server::core::CoreError;
use crate::api_server::core::fanout::{self, ControlTarget, RankId, RankReply, RequestBuilder};
use crate::api_server::handlers::{CoreHandle, RankHealth};
use crate::message::config::DeploymentInfo;
use crate::message::ids::Rid;
use crate::message::io_struct::{ControlRequest, HealthCheckReq};

const INFERENCE_SERVICE: &str = "inference";
const LIVENESS_SERVICE: &str = "liveness";
pub(super) const POLL_INTERVAL: Duration = Duration::from_secs(5);
/// Room past a peer's own probe window for the call itself; arbitrary.
const PEER_DEADLINE_MARGIN: Duration = Duration::from_secs(5);

/// The DP ranks of the node's other listeners when the gRPC listener on
/// `local_port` is the node's first (port offset 0); `None` on every other listener.
pub(crate) fn node_peer_ranks(
    deployment_info: &DeploymentInfo,
    local_port: u16,
) -> Option<Vec<RankId>> {
    let listeners = &deployment_info.node_listeners;
    let first = listeners
        .iter()
        .find(|listener| listener.port_offset == 0)?;
    if first.grpc_port != Some(local_port) {
        return None;
    }
    Some(
        listeners
            .iter()
            .filter(|listener| listener.port_offset != 0)
            .map(|listener| listener.dp_rank)
            .collect(),
    )
}

/// The node's health services. Both start NOT_SERVING and follow a poll of
/// every rank each `interval`; once a drain begins, `inference` turns
/// NOT_SERVING at once and `liveness` keeps its last status, as an orderly
/// drain needs no restart. `peers` are the node's other listeners, as
/// control targets.
pub(super) async fn health_service(
    core: CoreHandle,
    peers: Vec<Arc<dyn ControlTarget>>,
    timeout: Duration,
    interval: Duration,
) -> HealthServer<impl Health> {
    let (reporter, service) = tonic_health::server::health_reporter();
    for name in [INFERENCE_SERVICE, LIVENESS_SERVICE] {
        reporter
            .set_service_status(name, ServingStatus::NotServing)
            .await;
    }
    // Cancelled with the api runtime on shutdown.
    tokio::spawn(report(core, peers, reporter, timeout, interval));
    service
}

async fn report(
    core: CoreHandle,
    peers: Vec<Arc<dyn ControlTarget>>,
    reporter: HealthReporter,
    timeout: Duration,
    interval: Duration,
) {
    let peers: Vec<Arc<dyn ControlTarget>> = peers
        .into_iter()
        .map(|peer| {
            Arc::new(Bounded {
                peer,
                deadline: timeout + PEER_DEADLINE_MARGIN,
            }) as Arc<dyn ControlTarget>
        })
        .collect();
    let poll = async {
        let mut inference = Service::new(INFERENCE_SERVICE);
        let mut liveness = Service::new(LIVENESS_SERVICE);
        loop {
            let ranks = node_health(&core, &peers, timeout).await;
            let not_ready = failures(&ranks, RankHealth::is_ready);
            inference.set(&reporter, not_ready).await;
            let not_live = failures(&ranks, RankHealth::is_live);
            liveness.set(&reporter, not_live).await;
            tokio::time::sleep(interval).await;
        }
    };
    tokio::select! {
        _ = poll => {}
        () = core.drain_began() => {}
    }
    reporter
        .set_service_status(INFERENCE_SERVICE, ServingStatus::NotServing)
        .await;
}

/// One service's status, set and logged only when it changes.
struct Service {
    name: &'static str,
    serving: Option<bool>,
}

impl Service {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            serving: None,
        }
    }

    async fn set(&mut self, reporter: &HealthReporter, failures: Vec<String>) {
        let serving = failures.is_empty();
        if self.serving == Some(serving) {
            return;
        }
        self.serving = Some(serving);
        let status = if serving {
            tracing::info!(
                service = self.name,
                "every DP rank on this node passes; SERVING"
            );
            ServingStatus::Serving
        } else {
            tracing::warn!(service = self.name, ?failures, "NOT_SERVING");
            ServingStatus::NotServing
        };
        reporter.set_service_status(self.name, status).await;
    }
}

/// Every rank on the node's health, this one first, or why a rank did not
/// answer.
async fn node_health(
    core: &CoreHandle,
    peers: &[Arc<dyn ControlTarget>],
    timeout: Duration,
) -> Vec<(RankId, Result<RankHealth, CoreError>)> {
    let own = async {
        let health = core.probe_rank(timeout).await?;
        rmp_serde::to_vec(&health)
            .map(Bytes::from)
            .map_err(|error| CoreError::Internal(error.to_string()))
    };
    let build =
        || ControlRequest::HealthCheckReq(HealthCheckReq::new(Rid::new_health_check().to_string()));
    fanout::fan_out(core.dp_rank(), own, peers, &build)
        .await
        .into_replies()
        .into_iter()
        .map(|RankReply { rank, outcome }| {
            let health = outcome.and_then(|bytes| {
                rmp_serde::from_slice::<RankHealth>(&bytes)
                    .map_err(|error| CoreError::InvalidResponse(error.to_string()))
            });
            (rank, health)
        })
        .collect()
}

/// One reason per rank that fails `passes`; a rank that did not answer fails.
fn failures(
    ranks: &[(RankId, Result<RankHealth, CoreError>)],
    passes: fn(RankHealth) -> bool,
) -> Vec<String> {
    ranks
        .iter()
        .filter_map(|(rank, health)| match health {
            Ok(health) if passes(*health) => None,
            Ok(health) => Some(format!("DP rank {rank}: {health:?}")),
            Err(error) => Some(format!("DP rank {rank}: {error}")),
        })
        .collect()
}

/// A peer whose reply is bounded by `deadline`: the control relay waits on a
/// response indefinitely, and a wedged listener must count as unhealthy.
struct Bounded {
    peer: Arc<dyn ControlTarget>,
    deadline: Duration,
}

impl ControlTarget for Bounded {
    fn ranks(&self) -> &[RankId] {
        self.peer.ranks()
    }

    fn control<'a>(&'a self, build: &'a RequestBuilder<'a>) -> BoxFuture<'a, Vec<RankReply>> {
        Box::pin(async move {
            match tokio::time::timeout(self.deadline, self.peer.control(build)).await {
                Ok(replies) => replies,
                Err(_) => self
                    .ranks()
                    .iter()
                    .map(|&rank| RankReply {
                        rank,
                        outcome: Err(CoreError::DeadlineExceeded(format!(
                            "no answer within {:?}",
                            self.deadline
                        ))),
                    })
                    .collect(),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::atomic::Ordering;

    use tokio_stream::wrappers::TcpListenerStream;
    use tonic::transport::{Channel, Endpoint, Server};
    use tonic_health::pb::HealthCheckRequest;
    use tonic_health::pb::health_check_response::ServingStatus as Status;
    use tonic_health::pb::health_client::HealthClient;

    use super::*;
    use crate::api_server::core::fanout::testing::DummyTarget;
    use crate::api_server::core::{HealthStatus, peer_endpoints};
    use crate::api_server::handlers::{CoreConfig, CoreMetadata};
    use crate::message::config::{ApiKeys, NodeRustListener, RustServerEndpoint, ServerArgs};
    use crate::tokenizer_manager::from_scheduler::ActivityCounter;
    use crate::tokenizer_manager::wiring::{AbortSource, TmEvent};

    /// One DP rank whose heartbeat moves, as a busy scheduler's does, until
    /// `heartbeat` is aborted.
    struct Rank {
        core: CoreHandle,
        heartbeat: tokio::task::JoinHandle<()>,
        _intake: flume::Receiver<TmEvent>,
        _abort: flume::Receiver<AbortSource>,
    }

    fn rank(startup_ready: bool, peer_endpoints: Vec<Arc<dyn ControlTarget>>) -> Rank {
        let (intake_tx, intake) = flume::unbounded();
        let (abort_tx, abort) = flume::unbounded();
        let activity = ActivityCounter::default();
        let core = CoreHandle::new(
            intake_tx,
            abort_tx,
            CoreConfig {
                response_capacity: 8,
                response_activity: activity.clone(),
                startup_ready,
                is_disaggregation: false,
                mm_limits: Default::default(),
                multimodal: false,
                peer_endpoints,
                metadata: CoreMetadata::from(&ServerArgs::default()),
                metrics: None,
                request_log: None,
                generate_validator: None,
                abort_hook: None,
                thread_panics: Default::default(),
            },
        );
        let heartbeat = tokio::spawn(async move {
            loop {
                activity.fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        });
        Rank {
            core,
            heartbeat,
            _intake: intake,
            _abort: abort,
        }
    }

    /// Another rank's listener, as the `/internal/peer` route reaches it. A
    /// health check is answered as `forward_control_req` answers it, with a
    /// test-sized probe window instead of `SGLANG_HEALTH_CHECK_TIMEOUT`.
    struct Listener {
        ranks: [RankId; 1],
        core: CoreHandle,
    }

    const PEER_WINDOW: Duration = Duration::from_secs(1);

    impl ControlTarget for Listener {
        fn ranks(&self) -> &[RankId] {
            &self.ranks
        }

        fn control<'a>(&'a self, build: &'a RequestBuilder<'a>) -> BoxFuture<'a, Vec<RankReply>> {
            Box::pin(async move {
                let request = build();
                let outcome = if HealthCheckReq::is_tag(request.tag()) {
                    self.core
                        .probe_rank(PEER_WINDOW)
                        .await
                        .map(|health| Bytes::from(rmp_serde::to_vec(&health).unwrap()))
                } else {
                    self.core
                        .forward_control_req(request.encode().unwrap())
                        .await
                };
                vec![RankReply {
                    rank: self.ranks[0],
                    outcome,
                }]
            })
        }
    }

    async fn health_client(
        core: CoreHandle,
        peers: Vec<Arc<dyn ControlTarget>>,
        timeout: Duration,
        interval: Duration,
    ) -> HealthClient<Channel> {
        let service = health_service(core, peers, timeout, interval).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr: SocketAddr = listener.local_addr().unwrap();
        tokio::spawn(
            Server::builder()
                .add_service(service)
                .serve_with_incoming(TcpListenerStream::new(listener)),
        );
        let channel = Endpoint::from_shared(format!("http://{addr}"))
            .unwrap()
            .connect_lazy();
        HealthClient::new(channel)
    }

    async fn status(client: &mut HealthClient<Channel>, service: &str) -> Status {
        let request = HealthCheckRequest {
            service: service.into(),
        };
        client.check(request).await.unwrap().into_inner().status()
    }

    async fn wait_for(client: &mut HealthClient<Channel>, service: &str, want: Status) {
        for _ in 0..500 {
            if status(client, service).await == want {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("{service} never became {want:?}");
    }

    /// `inference` is SERVING only while this rank and every peer answer
    /// healthy; a peer whose scheduler stops fails `liveness` too.
    #[tokio::test]
    async fn inference_serves_only_while_every_rank_on_the_node_is_healthy() {
        let own = rank(false, Vec::new());
        let peer = rank(true, Vec::new());
        let peers: Vec<Arc<dyn ControlTarget>> = vec![Arc::new(Listener {
            ranks: [1],
            core: peer.core.clone(),
        })];
        let mut client = health_client(
            own.core.clone(),
            peers,
            Duration::from_secs(1),
            Duration::from_millis(10),
        )
        .await;

        // This rank is still warming up, which needs no restart.
        wait_for(&mut client, LIVENESS_SERVICE, Status::Serving).await;
        assert_eq!(
            status(&mut client, INFERENCE_SERVICE).await,
            Status::NotServing
        );
        own.core.mark_ready();
        wait_for(&mut client, INFERENCE_SERVICE, Status::Serving).await;
        // The peer's scheduler stops producing output.
        peer.heartbeat.abort();
        wait_for(&mut client, INFERENCE_SERVICE, Status::NotServing).await;
        wait_for(&mut client, LIVENESS_SERVICE, Status::NotServing).await;
    }

    /// A peer that cannot be reached, or whose listener never answers, is
    /// neither ready nor live, rather than holding the poll.
    #[tokio::test]
    async fn a_peer_that_does_not_answer_is_unhealthy() {
        let own = rank(true, Vec::new());
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let unreachable = format!("http://{}", closed.local_addr().unwrap());
        drop(closed);
        let wedged = DummyTarget::delayed(&[2], Duration::from_secs(3600), |_| {
            Ok(Bytes::from(
                rmp_serde::to_vec(&RankHealth::Probed(HealthStatus::Healthy)).unwrap(),
            ))
        });
        let info = DeploymentInfo {
            rust_server_endpoints: vec![RustServerEndpoint {
                dp_rank: 1,
                endpoint: unreachable,
                tls_endpoint: None,
                peer_token: None,
            }],
            ..Default::default()
        };
        let unreachable = peer_endpoints(&info, 0, &ApiKeys::default())
            .unwrap()
            .remove(0);
        for peer in [unreachable, wedged] {
            let peers = vec![Arc::new(Bounded {
                peer,
                deadline: Duration::from_millis(50),
            }) as Arc<dyn ControlTarget>];
            let ranks = node_health(&own.core, &peers, Duration::from_secs(1)).await;
            assert_eq!(failures(&ranks, RankHealth::is_ready).len(), 1, "{ranks:?}");
            assert_eq!(failures(&ranks, RankHealth::is_live).len(), 1, "{ranks:?}");
        }
    }

    /// A pause on any rank makes the node not ready at once, without waiting
    /// out the probe window its paused scheduler would leave unanswered, and
    /// leaves it live however long it lasts.
    #[tokio::test]
    async fn a_paused_rank_is_not_ready_but_live() {
        let own = rank(true, Vec::new());
        let peer = rank(true, Vec::new());
        let peers: Vec<Arc<dyn ControlTarget>> = vec![Arc::new(Listener {
            ranks: [1],
            core: peer.core.clone(),
        })];
        let window = Duration::from_secs(3600);
        for paused in [&own.core, &peer.core] {
            paused.set_paused_for_test(true);
            let ranks = tokio::time::timeout(
                Duration::from_secs(5),
                node_health(&own.core, &peers, window),
            )
            .await
            .expect("a paused rank answers at once");
            assert_eq!(failures(&ranks, RankHealth::is_ready).len(), 1, "{ranks:?}");
            assert!(
                failures(&ranks, RankHealth::is_live).is_empty(),
                "{ranks:?}"
            );
            paused.set_paused_for_test(false);
        }
    }

    /// A drain turns `inference` off at once rather than at the next poll,
    /// and leaves `liveness` SERVING: an orderly drain needs no restart.
    #[tokio::test]
    async fn drain_turns_inference_off_and_leaves_liveness_on() {
        let own = rank(true, Vec::new());
        let mut client = health_client(
            own.core.clone(),
            Vec::new(),
            Duration::from_secs(1),
            Duration::from_secs(3600),
        )
        .await;
        wait_for(&mut client, INFERENCE_SERVICE, Status::Serving).await;
        wait_for(&mut client, LIVENESS_SERVICE, Status::Serving).await;
        own.core.begin_drain(false);
        wait_for(&mut client, INFERENCE_SERVICE, Status::NotServing).await;
        assert_eq!(status(&mut client, LIVENESS_SERVICE).await, Status::Serving);
    }

    /// Only the node's first listener polls, and only its own node's ranks:
    /// the control peers span the whole deployment.
    #[tokio::test]
    async fn the_first_listener_polls_only_its_own_nodes_ranks() {
        let listener = |port_offset: u16, dp_rank| NodeRustListener {
            port_offset,
            dp_rank,
            http_port: 30000 + port_offset,
            grpc_port: Some(31000 + port_offset),
        };
        let deployment_info = DeploymentInfo {
            node_listeners: vec![listener(0, 4), listener(1, 5)],
            ..Default::default()
        };
        assert_eq!(node_peer_ranks(&deployment_info, 31001), None);
        let ranks = node_peer_ranks(&deployment_info, 31000).unwrap();
        assert_eq!(ranks, [5]);

        let reply = |_| Ok(Bytes::new());
        let deployment: Vec<_> = [0, 1, 2, 3, 5, 6, 7]
            .map(|rank| DummyTarget::replying(&[rank], reply))
            .into();
        let own = rank(true, deployment);
        let node: Vec<RankId> = own
            .core
            .peers_among(&ranks)
            .iter()
            .flat_map(|peer| peer.ranks().to_vec())
            .collect();
        assert_eq!(node, [5]);
    }
}
