// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! TLS on the router's two HTTP edges.
//!
//! - Inbound: `--tls-cert-path` / `--tls-key-path` serve HTTPS on `--port`
//!   ([`load_server_config`], [`TlsListener`]).
//! - Outbound: `--ca-cert-paths` and `--client-cert-path` / `--client-key-path`
//!   are the trust roots and client identity for `https://` workers ([`WorkerTls`]).
//!
//! All PEM files are read once, by [`crate::config::Cli::into_config`], so a bad
//! path or a mismatched key stops startup instead of failing requests later.
//! Native gRPC and router-to-router snapshot fetches stay cleartext.

use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{ensure, Context, Result};
use axum::serve::Listener;
use rustls::crypto::CryptoProvider;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinSet;
use tokio_rustls::server::TlsStream;
use tokio_rustls::TlsAcceptor;

/// How long a client may take to complete the TLS handshake.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Trust roots and client identity for the router's HTTP requests to workers.
/// The default trusts only the built-in public roots and presents no certificate.
#[derive(Debug, Clone, Default)]
pub struct WorkerTls {
    identity: Option<reqwest::Identity>,
    roots: Vec<reqwest::Certificate>,
}

impl WorkerTls {
    /// Read `identity_paths`, a `(certificate chain, private key)` pair of PEM
    /// files, and the PEM bundles in `ca_paths`, which are trusted in addition to
    /// the built-in roots. Fails on an unreadable or empty file, and on material no
    /// client can be built from, such as a key that does not match its certificate.
    pub fn load(identity_paths: Option<(&Path, &Path)>, ca_paths: &[PathBuf]) -> Result<Self> {
        let identity = identity_paths
            .map(|(cert, key)| {
                let mut pem = read(cert)?;
                pem.push(b'\n');
                pem.extend(read(key)?);
                reqwest::Identity::from_pem(&pem).with_context(|| {
                    format!(
                        "parse client certificate {} and key {}",
                        cert.display(),
                        key.display()
                    )
                })
            })
            .transpose()?;
        let mut roots = Vec::new();
        for path in ca_paths {
            let certs = reqwest::Certificate::from_pem_bundle(&read(path)?)
                .with_context(|| format!("parse CA bundle {}", path.display()))?;
            ensure!(
                !certs.is_empty(),
                "CA bundle {} contains no certificate",
                path.display()
            );
            roots.extend(certs);
        }
        let tls = Self { identity, roots };
        if tls.identity.is_some() || !tls.roots.is_empty() {
            // Every later client applies the same material, so building one here
            // is what lets those builds stay infallible.
            tls.apply(reqwest::Client::builder()).build().with_context(
                || match identity_paths {
                    Some((cert, key)) => format!(
                        "build an HTTP client with client certificate {} and key {}",
                        cert.display(),
                        key.display()
                    ),
                    None => "build an HTTP client with the CA certificates".to_owned(),
                },
            )?;
        }
        Ok(tls)
    }

    /// Add the trust roots and client identity to a client under construction.
    /// Certificate-chain and hostname verification stay on.
    pub fn apply(&self, mut builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
        if let Some(identity) = &self.identity {
            builder = builder.identity(identity.clone());
        }
        for root in &self.roots {
            builder = builder.add_root_certificate(root.clone());
        }
        builder
    }
}

fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).with_context(|| format!("read {}", path.display()))
}

/// Build the HTTPS listener's TLS configuration from a PEM certificate chain and
/// private key. Clients are not asked for a certificate; ALPN offers HTTP/2 and
/// HTTP/1.1, the two protocols the cleartext listener serves.
pub fn load_server_config(cert: &Path, key: &Path) -> Result<Arc<rustls::ServerConfig>> {
    let chain: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(cert)
        .and_then(Iterator::collect)
        .with_context(|| format!("read TLS certificate {}", cert.display()))?;
    ensure!(
        !chain.is_empty(),
        "TLS certificate {} contains no certificate",
        cert.display()
    );
    let private_key = PrivateKeyDer::from_pem_file(key)
        .with_context(|| format!("read a private key from {}", key.display()))?;
    let mut config = rustls::ServerConfig::builder_with_provider(crypto_provider())
        .with_safe_default_protocol_versions()
        .context("select TLS protocol versions")?
        .with_no_client_auth()
        .with_single_cert(chain, private_key)
        .with_context(|| {
            format!(
                "TLS certificate {} and key {} are not a usable pair",
                cert.display(),
                key.display()
            )
        })?;
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(Arc::new(config))
}

/// The process-wide provider when one is installed (`--features fips` installs
/// aws-lc-rs's FIPS module in `main`), otherwise ring. This is the rule reqwest
/// applies, so both HTTP edges use the same cryptography. A `fips` build has no
/// ring fallback: with nothing installed, as in tests, it still takes the FIPS
/// module, so the listener cannot quietly end up on other cryptography.
fn crypto_provider() -> Arc<CryptoProvider> {
    CryptoProvider::get_default().cloned().unwrap_or_else(|| {
        #[cfg(feature = "fips")]
        let fallback = rustls::crypto::default_fips_provider();
        #[cfg(not(feature = "fips"))]
        let fallback = rustls::crypto::ring::default_provider();
        Arc::new(fallback)
    })
}

/// A TCP listener that completes the TLS handshake before handing a connection
/// to `axum::serve`, so HTTPS runs through the same serve and graceful-drain
/// path as cleartext.
pub struct TlsListener {
    tcp: TcpListener,
    acceptor: TlsAcceptor,
    /// Handshakes in progress. They run off the accept loop so that a client
    /// which connects and then stalls cannot hold up the connections behind it.
    handshakes: JoinSet<Option<(TlsStream<TcpStream>, SocketAddr)>>,
}

impl TlsListener {
    pub fn new(tcp: TcpListener, config: Arc<rustls::ServerConfig>) -> Self {
        Self {
            tcp,
            acceptor: TlsAcceptor::from(config),
            handshakes: JoinSet::new(),
        }
    }
}

impl Listener for TlsListener {
    type Io = TlsStream<TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            tokio::select! {
                (stream, peer) = Listener::accept(&mut self.tcp) => {
                    let acceptor = self.acceptor.clone();
                    self.handshakes.spawn(async move {
                        match tokio::time::timeout(HANDSHAKE_TIMEOUT, acceptor.accept(stream)).await {
                            Ok(Ok(stream)) => Some((stream, peer)),
                            Ok(Err(error)) => {
                                tracing::debug!(%peer, %error, "TLS handshake failed");
                                None
                            }
                            Err(_) => {
                                tracing::debug!(%peer, "TLS handshake timed out");
                                None
                            }
                        }
                    });
                }
                // With no handshake in progress this yields `None`, which leaves
                // the select waiting on the next TCP connection alone.
                Some(done) = self.handshakes.join_next() => {
                    if let Ok(Some(connection)) = done {
                        return connection;
                    }
                }
            }
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.tcp.local_addr()
    }
}
