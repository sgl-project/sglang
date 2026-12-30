//! Tonic listener lifecycle for the native Rust frontend.
//!
//! The pre-bound socket, shared API runtime, and shutdown shape build on Rain
//! Jiang's multi-protocol prototype in `sgl-project/sglang#36923`. The listener
//! mounts the `api.v1` adapter on the transport-neutral
//! [`crate::api_server::handlers::CoreHandle`] contract.

use std::sync::Arc;

use sglang_api_types::api::v1::kv_events_server::KvEventsServer;
use sglang_api_types::api::v1::sglang_service_server::SglangServiceServer;
use tokio_stream::wrappers::TcpListenerStream;

use super::auth;
use super::health;
use super::kv_events::{KvEventRelay, KvEventsService};
use super::service::GrpcService;
use crate::api_server::core::fanout::RankId;
use crate::api_server::handlers::{CoreHandle, health_check_timeout};
use crate::message::config::ApiKeys;

/// Tonic's 4 MiB default is too small for large token or multimodal request
/// bodies; keep the limit the Python-backed gRPC server established.
const DEFAULT_GRPC_MAX_MESSAGE_SIZE: usize = 64 * 1024 * 1024;

fn max_message_size() -> usize {
    match std::env::var("SGLANG_TONIC_PAYLOAD") {
        Ok(raw) => match raw.parse::<usize>() {
            Ok(bytes) if bytes > 0 => {
                tracing::info!(
                    bytes,
                    "using SGLANG_TONIC_PAYLOAD override for gRPC max message size"
                );
                bytes
            }
            _ => {
                tracing::warn!(
                    value = %raw,
                    default = DEFAULT_GRPC_MAX_MESSAGE_SIZE,
                    "ignoring invalid SGLANG_TONIC_PAYLOAD; using default"
                );
                DEFAULT_GRPC_MAX_MESSAGE_SIZE
            }
        },
        Err(_) => DEFAULT_GRPC_MAX_MESSAGE_SIZE,
    }
}

/// Serve the already-constructed adapter on a pre-bound listener until a
/// graceful drain of `core` ends or the runtime-wide shutdown signal fires.
///
/// Once a drain ends with no request left in flight, Tonic's graceful
/// shutdown stops accepting and lets the open connections finish, for up to
/// [`GRACEFUL_CLOSE_TIMEOUT`](crate::api_server::handlers::GRACEFUL_CLOSE_TIMEOUT).
/// Selecting away from the serve future (shutdown, a forced drain, or that
/// deadline) stops accepting without waiting indefinitely for unfinished
/// streams. Once both transport futures return, the owner drops their shared
/// API runtime, which cancels Tonic's active connection tasks within the
/// frontend's bounded thread-join deadline.
pub(crate) async fn serve(
    listener: std::net::TcpListener,
    service: GrpcService,
    keys: &ApiKeys,
    // The node's other DP ranks, set on the node's first listener, which then
    // serves `grpc.health.v1`.
    node_peer_ranks: Option<Vec<RankId>>,
    kv_event_relay: Option<KvEventRelay>,
    core: CoreHandle,
    shutdown: flume::Receiver<()>,
) {
    let addr = listener.local_addr().ok();
    let listener = match tokio::net::TcpListener::from_std(listener) {
        Ok(listener) => listener,
        Err(error) => {
            tracing::error!(%error, "failed to adopt pre-bound gRPC listener");
            return;
        }
    };
    let incoming = TcpListenerStream::new(listener);
    let health = match node_peer_ranks {
        Some(ranks) => Some(
            health::health_service(
                core.clone(),
                core.peers_among(&ranks),
                health_check_timeout(),
                health::POLL_INTERVAL,
            )
            .await,
        ),
        None => None,
    };
    let max_message_size = max_message_size();
    let service = SglangServiceServer::new(service)
        .max_decoding_message_size(max_message_size)
        .max_encoding_message_size(max_message_size);
    let (stop_kv_events, kv_events_stopped) = tokio::sync::watch::channel(false);
    let kv_events = KvEventsServer::new(KvEventsService::new(kv_event_relay, kv_events_stopped))
        .max_decoding_message_size(max_message_size)
        .max_encoding_message_size(max_message_size);
    let routes = tonic::service::Routes::new(service)
        .add_service(kv_events)
        .into_axum_router()
        .layer(axum::middleware::from_fn_with_state(
            Arc::new(keys.clone()),
            auth::check,
        ));
    let serve = tonic::transport::Server::builder()
        .add_routes(routes.into())
        .add_optional_service(health)
        .serve_with_incoming_shutdown(incoming, {
            let core = core.clone();
            async move {
                core.drain_ended().await;
                // KV event streams never end by themselves.
                let _ = stop_kv_events.send(true);
            }
        });

    if let Some(addr) = addr {
        tracing::info!(%addr, "gRPC server listening");
    }
    tokio::select! {
        result = serve => {
            if let Err(error) = result {
                tracing::error!(%error, "gRPC serve exited");
            }
        }
        // The HTTP listener logs why.
        () = core.drain_close_deadline() => {}
        _ = shutdown.recv_async() => {
            tracing::info!("shutdown: stopping gRPC accepts; API runtime teardown cancels in-flight RPCs");
        }
    }
}
