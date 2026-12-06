// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! TLS on both HTTP edges, over real sockets: the router's HTTPS listener
//! ([`TlsListener`]) and its requests to an `https://` worker that requires a
//! client certificate ([`WorkerTls`]), first as library calls and then through
//! the binary.
//!
//! The certificates and keys in `tests/fixtures/tls` are test-only;
//! `generate.sh` there recreates them.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use axum::http::{HeaderMap, StatusCode, Version};
use axum::routing::{get, post};
use axum::{Json, Router};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::WebPkiClientVerifier;
use serde_json::json;
use sgl_router::health::circuit_breaker::CircuitBreaker;
use sgl_router::proxy::Proxy;
use sgl_router::tls::{load_server_config, TlsListener, WorkerTls};
use sgl_router::workers::introspect::{worker_client, WorkerIntrospector};
use sgl_router::workers::WireProtocol;
use tokio::net::{TcpListener, TcpStream};

/// Shorter than the listener's handshake timeout, so a request queued behind a
/// stalled handshake would fail rather than wait it out.
const TIMEOUT: Duration = Duration::from_secs(5);

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tls")
        .join(name)
}

/// Serve `app` over TLS on an ephemeral port through the listener `main.rs`
/// uses. Returns the socket address; the accept loop ends with the test runtime.
async fn serve_tls(config: Arc<rustls::ServerConfig>, app: Router) -> String {
    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap().to_string();
    tokio::spawn(async move { axum::serve(TlsListener::new(tcp, config), app).await });
    addr
}

/// Trust in the fixture CA, with or without the fixture client certificate.
fn worker_tls(with_identity: bool) -> WorkerTls {
    let (cert, key) = (fixture("client.pem"), fixture("client.key"));
    let identity = with_identity.then_some((cert.as_path(), key.as_path()));
    WorkerTls::load(identity, &[fixture("ca.pem")]).unwrap()
}

fn client(tls: &WorkerTls) -> reqwest::Client {
    tls.apply(reqwest::Client::builder())
        .timeout(TIMEOUT)
        .build()
        .unwrap()
}

#[tokio::test]
async fn https_listener_serves_h2_and_http1_past_a_stalled_handshake() {
    let config = load_server_config(&fixture("server.pem"), &fixture("server.key")).unwrap();
    // No provider is installed in tests, and a `fips` build must not fall back to ring.
    assert_eq!(config.fips(), cfg!(feature = "fips"));
    let app = Router::new().route("/healthz", get(|| async { "ok" }));
    let addr = serve_tls(config, app).await;
    let healthz = format!("https://{addr}/healthz");

    // Accepted first, and never starts its handshake.
    let _stalled = TcpStream::connect(&addr).await.unwrap();

    let trusting = worker_tls(false);
    let response = client(&trusting).get(&healthz).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.version(), Version::HTTP_2);

    let http1 = trusting
        .apply(reqwest::Client::builder())
        .http1_only()
        .build()
        .unwrap();
    let response = http1.get(&healthz).send().await.unwrap();
    assert_eq!(response.version(), Version::HTTP_11);

    // The fixture CA is not a public root, so a default client refuses the listener.
    let untrusting = client(&WorkerTls::default());
    assert!(untrusting.get(&healthz).send().await.is_err());
}

/// A worker that completes the handshake only for clients presenting a
/// certificate signed by the fixture CA.
async fn spawn_mtls_worker() -> String {
    let pem = |name| CertificateDer::from_pem_file(fixture(name)).unwrap();
    let mut client_roots = rustls::RootCertStore::empty();
    client_roots.add(pem("ca.pem")).unwrap();
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let verifier =
        WebPkiClientVerifier::builder_with_provider(Arc::new(client_roots), provider.clone())
            .build()
            .unwrap();
    let config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_client_cert_verifier(verifier)
        .with_single_cert(
            vec![pem("server.pem")],
            PrivateKeyDer::from_pem_file(fixture("server.key")).unwrap(),
        )
        .unwrap();
    let info = || async { Json(json!({"served_model_name": "tls-worker"})) };
    let app = Router::new()
        .route("/server_info", get(info))
        .route("/model_info", get(info))
        .route(
            "/v1/chat/completions",
            post(|| async { Json(json!({"ok": true})) }),
        );
    format!("https://{}", serve_tls(Arc::new(config), app).await)
}

#[tokio::test]
async fn worker_tls_reaches_an_mtls_worker_for_introspection_and_forwarding() {
    let url = spawn_mtls_worker().await;
    let tls = worker_tls(true);

    let introspector = WorkerIntrospector::with_client(worker_client(TIMEOUT, None, &tls));
    let info = introspector.fetch(&url).await;
    assert_eq!(info.served_model_name.as_deref(), Some("tls-worker"));

    let proxy = Proxy::new_with_worker_tls(TIMEOUT, &tls).unwrap();
    let response = proxy
        .forward_json_to(
            &url,
            WireProtocol::Http1,
            &CircuitBreaker::new(),
            "/v1/chat/completions",
            &HeaderMap::new(),
            bytes::Bytes::from_static(b"{}"),
            None,
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let server_info = format!("{url}/server_info");
    // Trusting the CA is not enough: the worker demands a client certificate.
    let anonymous = client(&worker_tls(false));
    assert!(anonymous.get(&server_info).send().await.is_err());
    // And presenting one does not stand in for verifying the worker.
    let (cert, key) = (fixture("client.pem"), fixture("client.key"));
    let untrusting = WorkerTls::load(Some((&cert, &key)), &[]).unwrap();
    assert!(client(&untrusting).get(&server_info).send().await.is_err());
}

#[test]
fn unusable_tls_material_is_rejected_when_loaded() {
    let (server_cert, server_key) = (fixture("server.pem"), fixture("server.key"));
    let (client_cert, client_key) = (fixture("client.pem"), fixture("client.key"));

    // A key that belongs to a different certificate.
    assert!(WorkerTls::load(Some((&client_cert, &server_key)), &[]).is_err());
    assert!(load_server_config(&server_cert, &client_key).is_err());
    // A CA bundle that holds no certificate.
    assert!(WorkerTls::load(None, &[client_key]).is_err());
    // A certificate file that holds no certificate either.
    let err = load_server_config(&server_key, &server_key).unwrap_err();
    assert!(
        format!("{err:#}").contains("contains no certificate"),
        "got: {err:#}"
    );
}

/// The tests above call the library directly. This one launches the binary with
/// all five flags, because `main.rs` is what hands the listener configuration to
/// `axum::serve` and the worker settings to the registration and proxy clients.
#[tokio::test]
async fn binary_serves_https_and_reaches_an_mtls_worker() {
    let worker = spawn_mtls_worker().await;
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut router = tokio::process::Command::new(env!("CARGO_BIN_EXE_sgl-router"))
        .args(["--model-id", "tls-worker", "--host", "127.0.0.1"])
        .args(["--port", &port.to_string(), "--worker-urls", &worker])
        .arg("--tokenizer-path")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_tokenizer.json"))
        .arg("--tls-cert-path")
        .arg(fixture("server.pem"))
        .arg("--tls-key-path")
        .arg(fixture("server.key"))
        .arg("--ca-cert-paths")
        .arg(fixture("ca.pem"))
        .arg("--client-cert-path")
        .arg(fixture("client.pem"))
        .arg("--client-key-path")
        .arg(fixture("client.key"))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let base = format!("https://127.0.0.1:{port}");
    let client = client(&worker_tls(false));

    // `/readyz` succeeds once the worker is registered, and registration reads
    // the worker's `/server_info`, which it serves only to the client certificate.
    tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            assert!(router.try_wait().unwrap().is_none(), "the router exited");
            let ready = client.get(format!("{base}/readyz")).send().await;
            if ready.is_ok_and(|response| response.status().is_success()) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("the router never became ready over HTTPS");

    let response = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "tls-worker", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}
