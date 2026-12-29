//! `--plaintext-listener-routes probe`: once the `--ssl-port` listener serves
//! every route to authenticated clients, the plaintext listener serves a peer
//! on another host only what must stay reachable without a client
//! certificate: health probes and metrics scrapes (the paths the API key does
//! not cover either), the PD bootstrap registry other engines register with,
//! and the DP relay and weight-update coordinator routes, which check their
//! own launch-secret token. Every other route answers 403 there.
//!
//! A peer on this host keeps every route: loopback, or the listener's own
//! address (a connection to a local address comes from the host itself).
//! These are the engine's own processes and the operators logged in to it.

use std::net::{IpAddr, SocketAddr};

use axum::Json;
use axum::Router;
use axum::extract::{ConnectInfo, Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use super::auth::is_probe_path;
use super::connections::{AcceptedOn, ListenerKind};
use crate::api_server::core::{FORWARD_PEER_PATH, WEIGHT_UPDATE_COORDINATOR_PATH};
use crate::api_server::disaggregation::bootstrap as pd_bootstrap;

#[derive(Clone, Copy, Debug)]
struct Policy {
    /// The TLS listener's port, which the refusal names.
    tls_port: u16,
    /// This listener serves the PD bootstrap registry.
    pd_bootstrap: bool,
}

/// Restrict `app`'s plaintext listener as the module docs describe.
/// `tls_port` is this listener's TLS twin, which the 403 names.
pub(super) fn apply(app: Router, tls_port: u16, pd_bootstrap: bool) -> Router {
    app.layer(axum::middleware::from_fn_with_state(
        Policy {
            tls_port,
            pd_bootstrap,
        },
        check,
    ))
}

async fn check(State(policy): State<Policy>, request: Request, next: Next) -> Response {
    let accepted_on = request.extensions().get::<AcceptedOn>().copied();
    let peer = request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ConnectInfo(peer)| *peer);
    if allowed(&policy, accepted_on, peer, request.uri().path()) {
        return next.run(request).await;
    }
    (
        StatusCode::FORBIDDEN,
        Json(serde_json::json!({
            "error": format!(
                "this route is served only over TLS with a client certificate, on port {}",
                policy.tls_port
            )
        })),
    )
        .into_response()
}

/// Whether the request may run. A connection whose listener or peer is
/// unknown is refused.
fn allowed(
    policy: &Policy,
    accepted_on: Option<AcceptedOn>,
    peer: Option<SocketAddr>,
    path: &str,
) -> bool {
    let (Some(accepted_on), Some(peer)) = (accepted_on, peer) else {
        return false;
    };
    accepted_on.kind == ListenerKind::Tls
        || is_same_host(peer.ip(), accepted_on.local_addr.ip())
        || is_probe_path(path)
        || path == FORWARD_PEER_PATH
        || path == WEIGHT_UPDATE_COORDINATOR_PATH
        || (policy.pd_bootstrap && pd_bootstrap::ROUTE_PATHS.contains(&path))
}

fn is_same_host(peer: IpAddr, local: IpAddr) -> bool {
    let peer = peer.to_canonical();
    peer.is_loopback() || peer == local.to_canonical()
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::routing::{get, post, put};
    use tower::ServiceExt;

    use super::*;

    const TLS_PORT: u16 = 31000;

    fn app(pd_bootstrap: bool) -> Router {
        let ok = || async { StatusCode::OK };
        let router = Router::new()
            .route("/generate", post(ok))
            .route("/health_generate", get(ok))
            .route("/metrics", get(ok))
            .route(FORWARD_PEER_PATH, post(ok))
            .route(WEIGHT_UPDATE_COORDINATOR_PATH, post(ok))
            .route(pd_bootstrap::ROUTE_PATHS[0], put(ok));
        apply(router, TLS_PORT, pd_bootstrap)
    }

    async fn send(
        app: &Router,
        method: &str,
        path: &str,
        accepted_on: Option<AcceptedOn>,
        peer: &str,
    ) -> Response {
        let mut request = Request::builder()
            .method(method)
            .uri(path)
            .body(Body::empty())
            .unwrap();
        request
            .extensions_mut()
            .insert(ConnectInfo::<SocketAddr>(peer.parse().unwrap()));
        if let Some(accepted_on) = accepted_on {
            request.extensions_mut().insert(accepted_on);
        }
        app.clone().oneshot(request).await.unwrap()
    }

    async fn status(
        app: &Router,
        method: &str,
        path: &str,
        accepted_on: Option<AcceptedOn>,
        peer: &str,
    ) -> StatusCode {
        send(app, method, path, accepted_on, peer).await.status()
    }

    fn on(kind: ListenerKind, local: &str) -> Option<AcceptedOn> {
        Some(AcceptedOn {
            kind,
            local_addr: local.parse().unwrap(),
        })
    }

    /// A peer on another host reaches `/generate` only through the TLS
    /// listener; on the plaintext one it gets the 403 naming the TLS port.
    #[tokio::test]
    async fn remote_generate_needs_the_tls_listener() {
        let app = app(false);
        let plaintext = on(ListenerKind::Plaintext, "10.0.0.2:30000");
        let tls = on(ListenerKind::Tls, "10.0.0.2:31000");
        let response = send(&app, "POST", "/generate", plaintext, "10.0.0.9:5000").await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(
            String::from_utf8_lossy(&body).contains("port 31000"),
            "the refusal names the TLS port: {body:?}"
        );
        assert_eq!(
            status(&app, "POST", "/generate", tls, "10.0.0.9:5000").await,
            StatusCode::OK
        );
    }

    /// The same host keeps every route on the plaintext listener: loopback,
    /// IPv4-mapped loopback, and a connection from the listener's own address.
    #[tokio::test]
    async fn same_host_peers_keep_every_route() {
        let app = app(false);
        for (local, peer) in [
            ("[::1]:30000", "[::1]:5000"),
            ("[::ffff:127.0.0.1]:30000", "[::ffff:127.0.0.1]:5000"),
            ("[2001:db8::2]:30000", "[2001:db8::2]:5000"),
        ] {
            let plaintext = on(ListenerKind::Plaintext, local);
            assert_eq!(
                status(&app, "POST", "/generate", plaintext, peer).await,
                StatusCode::OK,
                "{peer} -> {local}"
            );
        }
    }

    /// A remote peer keeps the probes, the scrape and the token-checked DP
    /// relay and coordinator routes on the plaintext listener, and the PD bootstrap registry only
    /// where this listener serves it.
    #[tokio::test]
    async fn remote_peers_keep_probes_relay_and_bootstrap() {
        let plaintext = on(ListenerKind::Plaintext, "10.0.0.2:30000");
        let peer = "10.0.0.9:5000";
        for pd_bootstrap in [false, true] {
            let app = app(pd_bootstrap);
            assert_eq!(
                status(&app, "GET", "/health_generate", plaintext, peer).await,
                StatusCode::OK
            );
            assert_eq!(
                status(&app, "GET", "/metrics", plaintext, peer).await,
                StatusCode::OK
            );
            for path in [FORWARD_PEER_PATH, WEIGHT_UPDATE_COORDINATOR_PATH] {
                assert_eq!(
                    status(&app, "POST", path, plaintext, peer).await,
                    StatusCode::OK,
                    "{path}"
                );
            }
            let expected = if pd_bootstrap {
                StatusCode::OK
            } else {
                StatusCode::FORBIDDEN
            };
            assert_eq!(
                status(&app, "PUT", pd_bootstrap::ROUTE_PATHS[0], plaintext, peer).await,
                expected
            );
        }
    }

    /// A request without the listener extension is refused, not waved through.
    #[tokio::test]
    async fn an_unknown_listener_is_refused() {
        assert_eq!(
            status(&app(false), "POST", "/generate", None, "[::1]:5000").await,
            StatusCode::FORBIDDEN
        );
    }
}
