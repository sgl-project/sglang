//! The HTTP listener's accept loop. The default protocol is HTTP/1.1; with
//! `--enable-http2` (`ServerArgs::http2`) a connection that opens with the
//! HTTP/2 preface is served as HTTP/2 over cleartext (h2c, prior knowledge)
//! on the same port. With TLS, the listener negotiates HTTP/2 using ALPN.

use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::extract::ConnectInfo;
use axum::serve::Listener;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto;
use hyper_util::server::graceful::{GracefulShutdown, Watcher};
use hyper_util::service::TowerToHyperService;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{Semaphore, watch};
use tokio_rustls::TlsAcceptor;
use tower::Layer;

use crate::message::config::Http2Config;

// Granian's `HTTP2Settings` defaults, which Python's `--enable-http2` server
// runs with past the two settings its flags set.
const INITIAL_STREAM_WINDOW_SIZE: u32 = 1024 * 1024;
const MAX_FRAME_SIZE: u32 = 16 * 1024;
const MAX_HEADER_LIST_SIZE: u32 = 16 * 1024 * 1024;
const MAX_SEND_BUF_SIZE: usize = 400 * 1024;
// A stalled handshake cannot hold up accepts or consume an unbounded number
// of connection tasks. Established connections do not use these permits.
const MAX_PENDING_HANDSHAKES: usize = 256;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// The connection builder: HTTP/1.1 only, or also HTTP/2 with `http2`'s
/// settings and Granian's defaults for the rest (no adaptive window, no
/// keep-alive pings). Like `axum::serve`'s, it has no timer, so HTTP/1.1 has
/// no header-read timeout and idle keep-alive connections stay open.
fn builder(http2: Option<&Http2Config>) -> auto::Builder<TokioExecutor> {
    let mut builder = auto::Builder::new(TokioExecutor::new());
    let Some(http2) = http2 else {
        return builder.http1_only();
    };
    builder
        .http2()
        .max_concurrent_streams(http2.max_concurrent_streams)
        .initial_connection_window_size(http2.initial_connection_window_size)
        .initial_stream_window_size(INITIAL_STREAM_WINDOW_SIZE)
        .max_frame_size(MAX_FRAME_SIZE)
        .max_header_list_size(MAX_HEADER_LIST_SIZE)
        .max_send_buf_size(MAX_SEND_BUF_SIZE)
        .adaptive_window(false)
        .keep_alive_interval(None);
    builder
}

/// Serve `app` on `listener` until `signal` resolves, then stop accepting,
/// let the open connections finish their requests (idle ones close at once),
/// and return once every connection closed, as `axum::serve`'s graceful
/// shutdown does. Each request carries the peer's `ConnectInfo<SocketAddr>`.
///
/// `listener` handles accept errors as `axum::serve` does: one that failed
/// before it was accepted is skipped, anything else (out of file descriptors,
/// say) is logged and retried after a second. The retry runs inside the
/// accept future, so `signal` cuts it short.
pub(super) async fn serve(
    mut listener: impl Listener<Addr = SocketAddr>,
    app: Router,
    http2: Option<&Http2Config>,
    tls: Option<TlsAcceptor>,
    signal: impl Future<Output = ()>,
) {
    let builder = builder(http2);
    let graceful = GracefulShutdown::new();
    let mut signal = std::pin::pin!(signal);
    let pending_handshakes = Arc::new(Semaphore::new(MAX_PENDING_HANDSHAKES));
    // Dropping the sender cancels pending handshakes on graceful or forced
    // shutdown. Completed handshakes follow the normal HTTP drain instead.
    let (stop_handshakes, handshake_stop) = watch::channel(());
    loop {
        let (stream, peer) = tokio::select! {
            accepted = listener.accept() => accepted,
            () = &mut signal => break,
        };
        let watcher = graceful.watcher();
        let builder = builder.clone();
        let app = app.clone();
        if let Some(acceptor) = tls.clone() {
            let Ok(permit) = pending_handshakes.clone().try_acquire_owned() else {
                continue;
            };
            let mut stop = handshake_stop.clone();
            tokio::spawn(async move {
                let handshake = tokio::time::timeout(HANDSHAKE_TIMEOUT, acceptor.accept(stream));
                let result = tokio::select! {
                    result = handshake => result,
                    _ = stop.changed() => return,
                };
                drop(permit);
                match result {
                    Ok(Ok(stream)) => serve_connection(stream, peer, app, builder, watcher).await,
                    Ok(Err(error)) => tracing::trace!(%peer, %error, "TLS handshake failed"),
                    Err(_) => tracing::trace!(%peer, "TLS handshake timed out"),
                }
            });
        } else {
            tokio::spawn(serve_connection(stream, peer, app, builder, watcher));
        }
    }
    drop(stop_handshakes);
    drop(listener);
    graceful.shutdown().await;
}

async fn serve_connection(
    stream: impl AsyncRead + AsyncWrite + Send + Unpin + 'static,
    peer: SocketAddr,
    app: Router,
    builder: auto::Builder<TokioExecutor>,
    watcher: Watcher,
) {
    let service = TowerToHyperService::new(axum::Extension(ConnectInfo(peer)).layer(app));
    let connection = builder.serve_connection(TokioIo::new(stream), service);
    if let Err(error) = watcher.watch(connection).await {
        tracing::trace!(%peer, "connection ended with an error: {error:#}");
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    use tokio::sync::{Notify, oneshot};
    use tokio_rustls::TlsConnector;
    use tokio_rustls::rustls::pki_types::ServerName;
    use tokio_rustls::rustls::{ClientConfig, RootCertStore, crypto};

    use crate::api_server::http::tls;
    use crate::message::config::ServerArgs;

    use super::*;

    /// A listener whose accept failed and is waiting out its retry delay.
    struct BackingOff(Arc<Notify>);

    impl Listener for BackingOff {
        type Io = tokio::net::TcpStream;
        type Addr = SocketAddr;

        async fn accept(&mut self) -> (Self::Io, Self::Addr) {
            self.0.notify_one();
            std::future::pending().await
        }

        fn local_addr(&self) -> std::io::Result<Self::Addr> {
            unimplemented!()
        }
    }

    /// A drain that arrives during an accept-error retry delay stops the
    /// listener at once rather than after the delay.
    #[tokio::test]
    async fn drain_cuts_an_accept_error_retry_short() {
        let backing_off = Arc::new(Notify::new());
        let signal = {
            let backing_off = backing_off.clone();
            async move { backing_off.notified().await }
        };
        let serve = serve(BackingOff(backing_off), Router::new(), None, None, signal);
        tokio::time::timeout(Duration::from_secs(5), serve)
            .await
            .expect("the drain waited out the accept retry");
    }

    fn tls_args(
        directory: &tempfile::TempDir,
        pair: &rcgen::CertifiedKey<rcgen::KeyPair>,
    ) -> ServerArgs {
        let cert = directory.path().join("cert.pem");
        let key = directory.path().join("key.pem");
        std::fs::write(&cert, pair.cert.pem()).unwrap();
        std::fs::write(&key, pair.signing_key.serialize_pem()).unwrap();
        ServerArgs {
            ssl_certfile: Some(cert.to_str().unwrap().into()),
            ssl_keyfile: Some(key.to_str().unwrap().into()),
            ..ServerArgs::default()
        }
    }

    #[test]
    fn tls_requires_a_valid_certificate_and_key() {
        let directory = tempfile::tempdir().unwrap();
        let pair = rcgen::generate_simple_self_signed(["localhost".into()]).unwrap();
        let mut args = tls_args(&directory, &pair);
        let key_path = args.ssl_keyfile.take().unwrap();
        assert!(tls::load(&args).err().unwrap().contains("set together"));
        args.ssl_keyfile = Some(key_path.clone());
        assert!(tls::load(&args).unwrap().is_some());

        args.deployment_info.dp_size = 2;
        assert!(tls::load(&args).err().unwrap().contains("one DP rank"));
        args.deployment_info.dp_size = 1;

        let other = rcgen::KeyPair::generate().unwrap();
        std::fs::write(&key_path, other.serialize_pem()).unwrap();
        assert!(tls::load(&args).err().unwrap().contains("invalid"));

        std::fs::write(&key_path, b"not a PEM file").unwrap();
        assert!(tls::load(&args).err().unwrap().contains("--ssl-keyfile"));
    }

    #[tokio::test]
    async fn https_serves_a_verified_request_and_drains_with_a_stalled_handshake() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let directory = tempfile::tempdir().unwrap();
            let pair = rcgen::generate_simple_self_signed(["localhost".into()]).unwrap();
            let mut args = tls_args(&directory, &pair);
            let http2 = Http2Config {
                max_concurrent_streams: 32,
                initial_connection_window_size: 128 * 1024,
            };
            args.http2 = Some(http2.clone());
            let app = Router::new().route("/health", axum::routing::get(|| async { "ready" }));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let (stop, stopped) = oneshot::channel();
            let acceptor = tls::load(&args).unwrap();
            let server = tokio::spawn(async move {
                serve(listener, app, Some(&http2), acceptor, async {
                    let _ = stopped.await;
                })
                .await;
            });

            // Leave one TCP connection open without sending a ClientHello.
            let mut stalled = TcpStream::connect(addr).await.unwrap();
            let mut roots = RootCertStore::empty();
            roots.add(pair.cert.der().clone()).unwrap();
            let mut client =
                ClientConfig::builder_with_provider(Arc::new(crypto::ring::default_provider()))
                    .with_safe_default_protocol_versions()
                    .unwrap()
                    .with_root_certificates(roots)
                    .with_no_client_auth();
            client.alpn_protocols = vec![b"http/1.1".to_vec()];
            let http1 = TlsConnector::from(Arc::new(client.clone()));
            let mut stream = http1
                .connect(
                    ServerName::try_from("localhost").unwrap(),
                    TcpStream::connect(addr).await.unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(stream.get_ref().1.alpn_protocol(), Some(&b"http/1.1"[..]));
            stream
                .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).await.unwrap();
            assert!(response.starts_with("HTTP/1.1 200 OK"));
            assert!(response.ends_with("ready"));

            client.alpn_protocols = vec![b"h2".to_vec()];
            let http2 = TlsConnector::from(Arc::new(client));
            let stream = http2
                .connect(
                    ServerName::try_from("localhost").unwrap(),
                    TcpStream::connect(addr).await.unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(stream.get_ref().1.alpn_protocol(), Some(&b"h2"[..]));
            let (mut sender, connection) = h2::client::handshake(stream).await.unwrap();
            let connection = tokio::spawn(connection);
            let request = http::Request::get("https://localhost/health")
                .body(())
                .unwrap();
            let (response, _) = sender.send_request(request, true).unwrap();
            assert_eq!(response.await.unwrap().status(), http::StatusCode::OK);
            drop(sender);

            stop.send(()).unwrap();
            server.await.unwrap();
            connection.await.unwrap().unwrap();
            assert_eq!(stalled.read(&mut [0]).await.unwrap(), 0);
        })
        .await
        .expect("HTTPS serving or draining stalled");
    }
}
