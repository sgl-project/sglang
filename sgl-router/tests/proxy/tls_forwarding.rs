// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Live TLS tests for the router's HTTP-to-worker paths. The PEM keys in
//! `tests/fixtures/tls` are deliberately public, test-only credentials.

use axum::{
    http::{StatusCode, Version},
    routing::{get, post},
    Json, Router,
};
use rustls::{
    pki_types::{CertificateDer, PrivateKeyDer},
    server::WebPkiClientVerifier,
    RootCertStore,
};
use sgl_router::{
    config::{ClientIdentityConfig, WorkerTlsConfig},
    health::circuit_breaker::CircuitBreaker,
    proxy::Proxy,
    state::kv_events::fetch_event_config,
    workers::{
        introspect::{worker_client_with_tls, WorkerIntrospector},
        WireProtocol,
    },
};
use std::{
    fs::File,
    io::{self, BufReader},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::{net::TcpListener, task::JoinHandle};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tls")
        .join(name)
}

fn read_certificates(path: &Path) -> Vec<CertificateDer<'static>> {
    rustls_pemfile::certs(&mut BufReader::new(File::open(path).unwrap()))
        .collect::<Result<_, _>>()
        .unwrap()
}

fn read_private_key(path: &Path) -> PrivateKeyDer<'static> {
    rustls_pemfile::private_key(&mut BufReader::new(File::open(path).unwrap()))
        .unwrap()
        .expect("test fixture contains a private key")
}

fn mtls_server_config() -> axum_server::tls_rustls::RustlsConfig {
    let mut client_roots = RootCertStore::empty();
    for certificate in read_certificates(&fixture("ca.pem")) {
        client_roots.add(certificate).unwrap();
    }
    let verifier = WebPkiClientVerifier::builder(Arc::new(client_roots))
        .build()
        .unwrap();
    // Match the router's provider policy: a FIPS-feature test must not use ring.
    #[cfg(feature = "fips")]
    let provider = Arc::new(rustls::crypto::default_fips_provider());
    #[cfg(not(feature = "fips"))]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut server_config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_client_cert_verifier(verifier)
        .with_single_cert(
            read_certificates(&fixture("server-cert.pem")),
            read_private_key(&fixture("server-key.pem")),
        )
        .unwrap();
    // `RustlsConfig::from_config` intentionally does not choose HTTP protocols.
    server_config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    axum_server::tls_rustls::RustlsConfig::from_config(Arc::new(server_config))
}

async fn spawn_mtls_worker() -> (String, axum_server::Handle, JoinHandle<io::Result<()>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let listener = listener.into_std().unwrap();
    let app = Router::new()
        .route(
            "/server_info",
            get(|| async {
                Json(serde_json::json!({
                    "served_model_name": "tls-worker",
                    "kv_events": {
                        "publisher": "zmq",
                        "endpoint_host": "127.0.0.1",
                        "endpoint_port_base": 5557,
                        "topic": "kv",
                        "block_size": 64,
                        "dp_size": 1
                    }
                }))
            }),
        )
        .route(
            "/model_info",
            get(|| async { Json(serde_json::json!({"served_model_name": "tls-worker"})) }),
        )
        .route(
            "/v1/chat/completions",
            post(|request: axum::extract::Request| async move {
                let is_http2 = request.version() == Version::HTTP_2;
                let status = if is_http2 {
                    StatusCode::OK
                } else {
                    StatusCode::HTTP_VERSION_NOT_SUPPORTED
                };
                (status, Json(serde_json::json!({"ok": is_http2})))
            }),
        );
    let handle = axum_server::Handle::new();
    let server = axum_server::from_tcp_rustls(listener, mtls_server_config())
        .unwrap()
        .handle(handle.clone());
    let task = tokio::spawn(server.serve(app.into_make_service()));
    (
        format!("https://localhost:{}", address.port()),
        handle,
        task,
    )
}

fn valid_worker_tls() -> WorkerTlsConfig {
    WorkerTlsConfig {
        client_identity: Some(ClientIdentityConfig {
            cert_path: fixture("client-cert.pem"),
            key_path: fixture("client-key.pem"),
        }),
        // Includes the issuing CA and a second unrelated root: both PEM blocks
        // must parse, while only the issuing CA validates this server.
        ca_cert_paths: vec![fixture("ca-bundle.pem")],
    }
}

#[tokio::test]
async fn worker_tls_is_shared_by_introspection_and_proxy_and_enforces_peer_identity() {
    let (url, handle, server_task) = spawn_mtls_worker().await;
    let tls = valid_worker_tls();

    let worker_client = worker_client_with_tls(Duration::from_secs(2), None, &tls).unwrap();
    let introspector = WorkerIntrospector::with_client(worker_client.clone());
    let info = introspector.fetch(&url).await;
    assert_eq!(info.served_model_name.as_deref(), Some("tls-worker"));
    let event_config = fetch_event_config(&url, &worker_client)
        .await
        .expect("KV-event discovery should use the shared TLS-configured client")
        .expect("the TLS worker advertises KV events");
    assert_eq!(event_config.port_base, 5557);

    let proxy = Proxy::new_with_worker_tls(Duration::from_secs(2), &tls).unwrap();
    let response = proxy
        .forward_json_to(
            &url,
            WireProtocol::Http1,
            &CircuitBreaker::new(),
            "/v1/chat/completions",
            &axum::http::HeaderMap::new(),
            bytes::Bytes::from_static(b"{}"),
            None,
        )
        .await
        .expect("valid mTLS identity and CA should reach the worker");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        http_body_util::BodyExt::collect(response.into_body())
            .await
            .unwrap()
            .to_bytes()
            .as_ref(),
        br#"{"ok":true}"#
    );

    let no_identity = WorkerTlsConfig {
        client_identity: None,
        ca_cert_paths: vec![fixture("ca-bundle.pem")],
    };
    let no_identity_client =
        worker_client_with_tls(Duration::from_secs(2), None, &no_identity).unwrap();
    assert!(
        no_identity_client
            .get(format!("{url}/server_info"))
            .send()
            .await
            .is_err(),
        "the worker must reject a client that omits its required certificate"
    );

    let wrong_ca = WorkerTlsConfig {
        client_identity: valid_worker_tls().client_identity,
        ca_cert_paths: vec![fixture("other-ca.pem")],
    };
    let wrong_ca_client = worker_client_with_tls(Duration::from_secs(2), None, &wrong_ca).unwrap();
    assert!(
        wrong_ca_client
            .get(format!("{url}/server_info"))
            .send()
            .await
            .is_err(),
        "a valid client identity must not bypass server-chain verification"
    );

    let mismatch = worker_client
        .get(format!(
            "https://127.0.0.1:{}/server_info",
            url.rsplit(':').next().unwrap()
        ))
        .send()
        .await;
    assert!(
        mismatch.is_err(),
        "a trusted certificate with the wrong hostname must still be rejected"
    );

    let mismatched_identity = WorkerTlsConfig {
        client_identity: Some(ClientIdentityConfig {
            cert_path: fixture("client-cert.pem"),
            key_path: fixture("server-key.pem"),
        }),
        ca_cert_paths: vec![fixture("ca.pem")],
    };
    let mismatched_identity_rejected =
        match worker_client_with_tls(Duration::from_secs(2), None, &mismatched_identity) {
            Err(_) => true,
            Ok(client) => client
                .get(format!("{url}/server_info"))
                .send()
                .await
                .is_err(),
        };
    assert!(
        mismatched_identity_rejected,
        "a mismatched certificate and private key must be rejected before or during TLS handshake"
    );

    drop(proxy);
    drop(introspector);
    drop(worker_client);
    drop(no_identity_client);
    drop(wrong_ca_client);
    handle.graceful_shutdown(None);
    tokio::time::timeout(Duration::from_secs(2), server_task)
        .await
        .expect("test worker should drain after clients are dropped")
        .unwrap()
        .unwrap();
}
