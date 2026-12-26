//! The `--ssl-port` listener's TLS, beside the plaintext `--port`. Every
//! connection is TLS 1.3. `--ssl-client-auth none` requests no client
//! certificate. With `required`, a client must present a certificate that
//! chains to `--ssl-ca-certs` and carries one of
//! `--ssl-allowed-client-identities`, as a [`ClientIdentityExtractor`] reads
//! them; anything else fails the handshake. With `--enable-ssl-refresh`, the
//! server re-reads its certificate and key on the next handshake after either
//! file changes, so certificates rotated in place keep serving.
//!
//! The single entry `*` accepts any certificate that chains to
//! `--ssl-ca-certs` without reading its identities, and startup warns that the
//! CA is then the only check. It is for a private CA that signs nothing but
//! the serving fleet: with a company-wide CA it admits any holder of a
//! certificate.
//!
//! [`client_config`] is the same certificate's client side, for an embedding
//! package's calls to peer engines' TLS listeners.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::SystemTime;

use rustls::client::danger::HandshakeSignatureValid;
use rustls::client::{ResolvesClientCert, Resumption};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, UnixTime};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::server::{ClientHello, ResolvesServerCert, WebPkiClientVerifier};
use rustls::sign::CertifiedKey;
use rustls::{
    CertificateError, ClientConfig, DigitallySignedStruct, DistinguishedName, RootCertStore,
    ServerConfig, SignatureScheme,
};
use x509_parser::extensions::GeneralName;

use crate::message::config::{ANY_CLIENT_IDENTITY, TlsClientAuth, TlsConfig};

/// Names the identities of a TLS client certificate that already chained to
/// `--ssl-ca-certs`; the client is accepted when one of them is in
/// `--ssl-allowed-client-identities`. A model package installs its own with
/// `Server::start_with_extensions`; the default is [`UriSanIdentities`].
pub trait ClientIdentityExtractor: Send + Sync + std::fmt::Debug {
    /// The identities `leaf`, the client's end-entity certificate (DER),
    /// carries; empty when it carries none this extractor reads.
    fn identities(&self, leaf: &[u8]) -> Vec<String>;
}

/// The default [`ClientIdentityExtractor`]: each URI subject alternative name,
/// without its query (`spiffe://td/ns/a`, `scheme://authority/path?k=v` reads
/// as `scheme://authority/path`). A certificate that does not parse, or has
/// no URI SAN, carries no identity.
#[derive(Debug)]
pub struct UriSanIdentities;

impl ClientIdentityExtractor for UriSanIdentities {
    fn identities(&self, leaf: &[u8]) -> Vec<String> {
        let Ok((_, cert)) = x509_parser::parse_x509_certificate(leaf) else {
            return Vec::new();
        };
        let Ok(Some(san)) = cert.subject_alternative_name() else {
            return Vec::new();
        };
        san.value
            .general_names
            .iter()
            .filter_map(|name| match name {
                GeneralName::URI(uri) => {
                    Some(uri.split_once('?').map_or(*uri, |(identity, _)| identity))
                }
                _ => None,
            })
            .map(str::to_owned)
            .collect()
    }
}

/// The TLS listener's server configuration. Fails on a certificate, key or CA
/// file that does not load, so a bad setup stops startup.
pub(crate) fn server_config(
    tls: &TlsConfig,
    http2: bool,
    extractor: Arc<dyn ClientIdentityExtractor>,
) -> Result<Arc<ServerConfig>, String> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let cert = Arc::new(OwnCert::load(tls, provider.clone())?);
    let builder = ServerConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| format!("TLS 1.3: {e}"))?;
    let builder = match &tls.client_auth {
        None => builder.with_no_client_auth(),
        Some(auth) => {
            builder.with_client_cert_verifier(client_verifier(auth, provider, extractor)?)
        }
    };
    let mut config = builder.with_cert_resolver(cert);
    // A resumed session skips the client certificate check, so a certificate
    // that expired since would keep connecting: issue no tickets (without
    // client auth too, so both modes behave alike).
    config.send_tls13_tickets = 0;
    config.session_storage = Arc::new(rustls::server::NoServerSessionStorage {});
    config.alpn_protocols = if http2 {
        vec![b"h2".to_vec(), b"http/1.1".to_vec()]
    } else {
        vec![b"http/1.1".to_vec()]
    };
    Ok(Arc::new(config))
}

/// `--ssl-client-auth required`'s verifier: the chain check against
/// `--ssl-ca-certs`, then the identity check.
fn client_verifier(
    auth: &TlsClientAuth,
    provider: Arc<CryptoProvider>,
    extractor: Arc<dyn ClientIdentityExtractor>,
) -> Result<Arc<IdentityVerifier>, String> {
    let roots = load_roots(Path::new(&auth.ca_certs))?;
    let chain = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
        .build()
        .map_err(|e| format!("TLS client certificate verifier: {e}"))?;
    let allowed = if auth.allows_any_client() {
        tracing::warn!(
            "--ssl-allowed-client-identities {ANY_CLIENT_IDENTITY:?}: any client certificate \
             that chains to {} is accepted",
            auth.ca_certs
        );
        Allowed::AnyFromCa
    } else {
        Allowed::Identities {
            extractor,
            identities: auth.allowed_client_identities.clone(),
        }
    };
    Ok(Arc::new(IdentityVerifier { chain, allowed }))
}

/// A TLS 1.3 client configuration that presents this server's certificate
/// (`--ssl-certfile` and `--ssl-keyfile`, re-read as the listener re-reads them
/// under `--enable-ssl-refresh`) and accepts a server whose certificate chains
/// to `--ssl-ca-certs` alone and names the host it dials (for an IP address,
/// an IP SAN). It checks no identity of the server, offers ALPN `http/1.1`,
/// and resumes no session, so every connection presents the current
/// certificate. Fails on files that do not load, and without
/// `--ssl-client-auth required`, which alone sets `--ssl-ca-certs`.
pub fn client_config(tls: &TlsConfig) -> Result<ClientConfig, String> {
    let auth = tls.client_auth.as_ref().ok_or(
        "a TLS client to peer engines needs --ssl-ca-certs to verify them, which only \
         --ssl-client-auth required sets",
    )?;
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let cert = Arc::new(OwnCert::load(tls, provider.clone())?);
    let roots = load_roots(Path::new(&auth.ca_certs))?;
    let mut config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| format!("TLS 1.3: {e}"))?
        .with_root_certificates(roots)
        .with_client_cert_resolver(cert);
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    config.resumption = Resumption::disabled();
    Ok(config)
}

fn load_roots(path: &Path) -> Result<RootCertStore, String> {
    let mut roots = RootCertStore::empty();
    for cert in CertificateDer::pem_file_iter(path)
        .map_err(|e| format!("TLS CA certificates {}: {}", path.display(), pem_error(&e)))?
    {
        let cert =
            cert.map_err(|e| format!("TLS CA certificates {}: {}", path.display(), pem_error(&e)))?;
        roots
            .add(cert)
            .map_err(|e| format!("TLS CA certificate in {}: {e}", path.display()))?;
    }
    if roots.is_empty() {
        return Err(format!(
            "TLS CA certificates {}: no certificate",
            path.display()
        ));
    }
    Ok(roots)
}

/// The chain check, then the identity check.
#[derive(Debug)]
struct IdentityVerifier {
    chain: Arc<dyn ClientCertVerifier>,
    allowed: Allowed,
}

/// The clients the identity check accepts, of those that pass the chain check.
#[derive(Debug)]
enum Allowed {
    /// `--ssl-allowed-client-identities '*'`: every one; no identity is read.
    AnyFromCa,
    /// One whose certificate carries one of `identities`, as `extractor`
    /// reads them.
    Identities {
        extractor: Arc<dyn ClientIdentityExtractor>,
        identities: Vec<String>,
    },
}

impl ClientCertVerifier for IdentityVerifier {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        self.chain.root_hint_subjects()
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> Result<ClientCertVerified, rustls::Error> {
        let verified = self
            .chain
            .verify_client_cert(end_entity, intermediates, now)?;
        let (extractor, allowed) = match &self.allowed {
            Allowed::AnyFromCa => return Ok(verified),
            Allowed::Identities {
                extractor,
                identities,
            } => (extractor, identities),
        };
        let identities = extractor.identities(end_entity);
        if identities.iter().any(|identity| allowed.contains(identity)) {
            return Ok(verified);
        }
        tracing::warn!(
            ?identities,
            "TLS client refused: its certificate carries no allowed identity"
        );
        Err(rustls::Error::InvalidCertificate(
            CertificateError::ApplicationVerificationFailure,
        ))
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.chain.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.chain.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.chain.supported_verify_schemes()
    }
}

type Mtimes = (SystemTime, SystemTime);

/// The server's certificate and key, which it serves and, as a client
/// ([`client_config`]), presents: re-read (with `refresh`) on the first
/// handshake after either file's mtime changes.
#[derive(Debug)]
struct OwnCert {
    certfile: PathBuf,
    keyfile: PathBuf,
    refresh: bool,
    provider: Arc<CryptoProvider>,
    state: Mutex<CertState>,
}

#[derive(Debug)]
struct CertState {
    key: Arc<CertifiedKey>,
    loaded: Mtimes,
    /// The mtimes of the last files that failed to load, so a broken file is
    /// reported once rather than on every handshake.
    failed: Option<Mtimes>,
}

impl OwnCert {
    fn load(tls: &TlsConfig, provider: Arc<CryptoProvider>) -> Result<Self, String> {
        let certfile = PathBuf::from(&tls.certfile);
        let keyfile = PathBuf::from(&tls.keyfile);
        let (key, loaded) = load_key(&certfile, &keyfile, &provider)?;
        Ok(Self {
            certfile,
            keyfile,
            refresh: tls.refresh,
            provider,
            state: Mutex::new(CertState {
                key,
                loaded,
                failed: None,
            }),
        })
    }

    fn current(&self) -> Arc<CertifiedKey> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !self.refresh {
            return state.key.clone();
        }
        let mtimes = match mtimes(&self.certfile, &self.keyfile) {
            Ok(mtimes) => mtimes,
            Err(error) => {
                tracing::error!("TLS certificate refresh: {error}; serving the loaded one");
                return state.key.clone();
            }
        };
        if mtimes == state.loaded || Some(mtimes) == state.failed {
            return state.key.clone();
        }
        match load_key(&self.certfile, &self.keyfile, &self.provider) {
            Ok((key, loaded)) => {
                tracing::info!(certfile = %self.certfile.display(), "TLS certificate reloaded");
                *state = CertState {
                    key,
                    loaded,
                    failed: None,
                };
            }
            Err(error) => {
                tracing::error!("TLS certificate refresh: {error}; serving the loaded one");
                state.failed = Some(mtimes);
            }
        }
        state.key.clone()
    }
}

impl ResolvesServerCert for OwnCert {
    fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(self.current())
    }
}

impl ResolvesClientCert for OwnCert {
    fn resolve(
        &self,
        _root_hint_subjects: &[&[u8]],
        _sigschemes: &[SignatureScheme],
    ) -> Option<Arc<CertifiedKey>> {
        Some(self.current())
    }

    fn has_certs(&self) -> bool {
        true
    }
}

fn mtimes(certfile: &Path, keyfile: &Path) -> Result<Mtimes, String> {
    let mtime = |path: &Path| {
        std::fs::metadata(path)
            .and_then(|meta| meta.modified())
            .map_err(|e| format!("{}: {e}", path.display()))
    };
    Ok((mtime(certfile)?, mtime(keyfile)?))
}

/// The key and the mtimes read before the files were, so a write racing the
/// read leaves a newer mtime and the next handshake reads again.
fn load_key(
    certfile: &Path,
    keyfile: &Path,
    provider: &CryptoProvider,
) -> Result<(Arc<CertifiedKey>, Mtimes), String> {
    let loaded = mtimes(certfile, keyfile)?;
    let chain = CertificateDer::pem_file_iter(certfile)
        .and_then(|certs| certs.collect::<Result<Vec<_>, _>>())
        .map_err(|e| format!("TLS certificate {}: {}", certfile.display(), pem_error(&e)))?;
    if chain.is_empty() {
        return Err(format!(
            "TLS certificate {}: no certificate",
            certfile.display()
        ));
    }
    let key = PrivateKeyDer::from_pem_file(keyfile)
        .map_err(|e| format!("TLS key {}: {}", keyfile.display(), pem_error(&e)))?;
    let key = CertifiedKey::from_der(chain, key, provider).map_err(|e| {
        format!(
            "TLS certificate {} and key {}: {e}",
            certfile.display(),
            keyfile.display()
        )
    })?;
    Ok((Arc::new(key), loaded))
}

/// A PEM error as text: `rustls-pki-types` prints the label or line it could
/// not match as a byte array.
fn pem_error(error: &rustls::pki_types::pem::Error) -> String {
    use rustls::pki_types::pem::Error;
    match error {
        Error::MissingSectionEnd { end_marker } => format!(
            "missing its -----END {}----- line",
            String::from_utf8_lossy(end_marker)
        ),
        Error::IllegalSectionStart { line } => {
            format!("illegal section start {:?}", String::from_utf8_lossy(line))
        }
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::net::{Ipv4Addr, SocketAddr};
    use std::time::Duration;

    use axum::routing::get;
    use axum::{Extension, Router};
    use rcgen::{
        BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, Issuer,
        KeyPair, SanType,
    };
    use rustls::pki_types::ServerName;
    use rustls::{ClientConfig, HandshakeKind};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    use tokio_rustls::{TlsAcceptor, TlsConnector};

    use super::*;
    use crate::api_server::http::connections::{self, AcceptedOn};

    const ROUTER: &str = "spiffe://example.org/ns/serving/sa/router";

    /// A CA, the server's certificates and their files, in a directory removed
    /// on drop.
    struct Pki {
        dir: PathBuf,
        ca: Issuer<'static, KeyPair>,
    }

    impl Pki {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("sglang-tls-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&dir).unwrap();
            let key = KeyPair::generate().unwrap();
            let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
            params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
            params.distinguished_name.push(DnType::CommonName, name);
            let ca = params.self_signed(&key).unwrap();
            std::fs::write(dir.join("ca.pem"), ca.pem()).unwrap();
            Self {
                dir,
                ca: Issuer::new(params, key),
            }
        }

        /// A leaf for `sans` (URI SANs, plus 127.0.0.1 for a server), with
        /// subject CN `cn`: its chain and key, and the two as one combined
        /// PEM file.
        fn leaf(
            &self,
            cn: &str,
            uris: &[&str],
            server: bool,
        ) -> (Vec<CertificateDer<'static>>, PrivateKeyDer<'static>, String) {
            let (ips, purpose): (&[Ipv4Addr], _) = if server {
                (&[Ipv4Addr::LOCALHOST], ExtendedKeyUsagePurpose::ServerAuth)
            } else {
                (&[], ExtendedKeyUsagePurpose::ClientAuth)
            };
            self.issue(cn, uris, ips, vec![purpose])
        }

        /// An engine's certificate and key as one PEM: URI SANs `uris`, the
        /// IP SAN `ip`, and both purposes, since an engine serves it and, as
        /// a client, presents it.
        fn engine_pem(&self, cn: &str, uris: &[&str], ip: Ipv4Addr) -> String {
            let purposes = vec![
                ExtendedKeyUsagePurpose::ServerAuth,
                ExtendedKeyUsagePurpose::ClientAuth,
            ];
            self.issue(cn, uris, &[ip], purposes).2
        }

        /// A leaf with subject CN `cn`, URI SANs `uris`, IP SANs `ips` and
        /// the extended key usages `purposes`: its chain and key, and the two
        /// as one combined PEM file.
        fn issue(
            &self,
            cn: &str,
            uris: &[&str],
            ips: &[Ipv4Addr],
            purposes: Vec<ExtendedKeyUsagePurpose>,
        ) -> (Vec<CertificateDer<'static>>, PrivateKeyDer<'static>, String) {
            let key = KeyPair::generate().unwrap();
            let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
            params.distinguished_name.push(DnType::CommonName, cn);
            params.subject_alt_names = uris
                .iter()
                .map(|uri| SanType::URI((*uri).try_into().unwrap()))
                .chain(ips.iter().map(|ip| SanType::IpAddress((*ip).into())))
                .collect();
            params.extended_key_usages = purposes;
            let cert = params.signed_by(&key, &self.ca).unwrap();
            let file = format!("{}{}", cert.pem(), key.serialize_pem());
            let key = PrivateKeyDer::try_from(key.serialize_der()).unwrap();
            (vec![cert.der().clone()], key, file)
        }

        fn path(&self, name: &str) -> String {
            self.dir.join(name).to_str().unwrap().to_owned()
        }

        /// Write the server's PEM, with an mtime `age` past now so a rewrite
        /// within the filesystem's timestamp granularity still reads as new.
        fn write_server_pem(&self, contents: &str, age: Duration) {
            let path = self.dir.join("server.pem");
            std::fs::write(&path, contents).unwrap();
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(SystemTime::now() + age)
                .unwrap();
        }

        /// `--ssl-client-auth required` with the identities `allowed`.
        fn tls_config(&self, allowed: &[&str], refresh: bool) -> TlsConfig {
            TlsConfig {
                port: 1,
                certfile: self.path("server.pem"),
                keyfile: self.path("server.pem"),
                client_auth: Some(TlsClientAuth {
                    ca_certs: self.path("ca.pem"),
                    allowed_client_identities: allowed.iter().map(|id| id.to_string()).collect(),
                }),
                refresh,
            }
        }
    }

    impl Drop for Pki {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// Serve, over TLS with `config`, a `/kind` route naming the listener
    /// kind the request carries.
    async fn serve(config: Arc<ServerConfig>) -> SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new().route(
            "/kind",
            get(|Extension(on): Extension<AcceptedOn>| async move { format!("{:?}", on.kind) }),
        );
        tokio::spawn(connections::serve(
            listener,
            app,
            None,
            Some(TlsAcceptor::from(config)),
            std::future::pending(),
        ));
        addr
    }

    fn client(
        pki: &Pki,
        identity: Option<(Vec<CertificateDer<'static>>, PrivateKeyDer<'static>)>,
        alpn: &[&[u8]],
    ) -> Arc<ClientConfig> {
        let roots = load_roots(&pki.dir.join("ca.pem")).unwrap();
        let builder =
            ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_protocol_versions(&[&rustls::version::TLS13])
                .unwrap()
                .with_root_certificates(roots);
        let mut config = match identity {
            Some((chain, key)) => builder.with_client_auth_cert(chain, key).unwrap(),
            None => builder.with_no_client_auth(),
        };
        config.alpn_protocols = alpn.iter().map(|proto| proto.to_vec()).collect();
        Arc::new(config)
    }

    /// One `GET /kind` over a new connection: the server's leaf certificate,
    /// the negotiated ALPN protocol, and the response; `Err` when the server
    /// refused the connection.
    async fn get_kind(
        addr: SocketAddr,
        client: Arc<ClientConfig>,
    ) -> std::io::Result<(Vec<u8>, Option<Vec<u8>>, String)> {
        let tcp = TcpStream::connect(addr).await?;
        let name = ServerName::IpAddress(Ipv4Addr::LOCALHOST.into());
        let mut tls = TlsConnector::from(client).connect(name, tcp).await?;
        let (_, session) = tls.get_ref();
        let leaf = session.peer_certificates().unwrap()[0].to_vec();
        let alpn = session.alpn_protocol().map(<[u8]>::to_vec);
        tls.write_all(b"GET /kind HTTP/1.1\r\nhost: t\r\nconnection: close\r\n\r\n")
            .await?;
        let mut response = String::new();
        tls.read_to_string(&mut response).await?;
        if response.is_empty() {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        Ok((leaf, alpn, response))
    }

    /// A client whose URI SAN, query and all, names an allowed identity is
    /// served, and its request carries the TLS listener kind. The server
    /// issues no session ticket, so the client's next connection is a full
    /// handshake that presents its certificate again. A suffixed look-alike,
    /// a client without a certificate, and an allowed identity from another
    /// CA are all refused in the handshake.
    #[tokio::test]
    async fn only_allowed_identities_from_the_ca_are_served() {
        let pki = Pki::new("test ca");
        let (_, _, server) = pki.leaf("server", &[], true);
        pki.write_server_pem(&server, Duration::ZERO);
        let config = server_config(
            &pki.tls_config(&[ROUTER], false),
            false,
            Arc::new(UriSanIdentities),
        )
        .unwrap();
        let addr = serve(config).await;

        let router = pki.leaf("router", &[&format!("{ROUTER}?primary=true")], false);
        let resuming = client(&pki, Some((router.0, router.1)), &[]);
        let (_, _, response) = get_kind(addr, resuming.clone()).await.unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(response.ends_with("Tls"), "{response}");
        let again = TlsConnector::from(resuming)
            .connect(
                ServerName::IpAddress(Ipv4Addr::LOCALHOST.into()),
                TcpStream::connect(addr).await.unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            again.get_ref().1.handshake_kind(),
            Some(HandshakeKind::Full)
        );

        let evil = pki.leaf("evil", &[&format!("{ROUTER}_evil")], false);
        let other = Pki::new("other ca");
        let foreign = other.leaf("router", &[ROUTER], false);
        for (what, identity) in [
            ("suffixed identity", Some((evil.0, evil.1))),
            ("no certificate", None),
            ("another CA", Some((foreign.0, foreign.1))),
        ] {
            let refused = get_kind(addr, client(&pki, identity, &[])).await;
            assert!(refused.is_err(), "{what} was served: {refused:?}");
        }
    }

    /// The subject CN, as a package's extractor might read it.
    #[derive(Debug)]
    struct CommonNames;

    impl ClientIdentityExtractor for CommonNames {
        fn identities(&self, leaf: &[u8]) -> Vec<String> {
            let (_, cert) = x509_parser::parse_x509_certificate(leaf).unwrap();
            cert.subject()
                .iter_common_name()
                .map(|cn| format!("cn:{}", cn.as_str().unwrap()))
                .collect()
        }
    }

    /// An installed extractor decides what an identity is: a certificate with
    /// no URI SAN is served on its CN.
    #[tokio::test]
    async fn an_installed_extractor_names_the_identities() {
        let pki = Pki::new("test ca");
        let (_, _, server) = pki.leaf("server", &[], true);
        pki.write_server_pem(&server, Duration::ZERO);
        let config = server_config(
            &pki.tls_config(&["cn:router"], false),
            false,
            Arc::new(CommonNames),
        )
        .unwrap();
        let addr = serve(config).await;
        let router = pki.leaf("router", &[], false);
        assert!(
            get_kind(addr, client(&pki, Some((router.0, router.1)), &[]))
                .await
                .is_ok()
        );
    }

    /// `*` serves any client certificate from the CA, one with no URI SAN
    /// included; a certificate from another CA, or none, is still refused.
    #[tokio::test]
    async fn a_wildcard_serves_any_certificate_from_the_ca() {
        let pki = Pki::new("test ca");
        let (_, _, server) = pki.leaf("server", &[], true);
        pki.write_server_pem(&server, Duration::ZERO);
        let config = server_config(
            &pki.tls_config(&[ANY_CLIENT_IDENTITY], false),
            false,
            Arc::new(UriSanIdentities),
        )
        .unwrap();
        let addr = serve(config).await;
        let bare = pki.leaf("bare", &[], false);
        let (_, _, response) = get_kind(addr, client(&pki, Some((bare.0, bare.1)), &[]))
            .await
            .unwrap();
        assert!(response.ends_with("Tls"), "{response}");

        let other = Pki::new("other ca");
        let foreign = other.leaf("bare", &[], false);
        for (what, identity) in [
            ("another CA", Some((foreign.0, foreign.1))),
            ("no certificate", None),
        ] {
            let refused = get_kind(addr, client(&pki, identity, &[])).await;
            assert!(refused.is_err(), "{what} was served: {refused:?}");
        }
    }

    /// `--ssl-client-auth none` serves a client that presents no certificate.
    #[tokio::test]
    async fn without_client_auth_a_client_needs_no_certificate() {
        let pki = Pki::new("test ca");
        let (_, _, server) = pki.leaf("server", &[], true);
        pki.write_server_pem(&server, Duration::ZERO);
        let tls = TlsConfig {
            client_auth: None,
            ..pki.tls_config(&[], false)
        };
        let addr = serve(server_config(&tls, false, Arc::new(UriSanIdentities)).unwrap()).await;
        let (_, _, response) = get_kind(addr, client(&pki, None, &[])).await.unwrap();
        assert!(response.ends_with("Tls"), "{response}");
    }

    /// ALPN offers h2 only with `--enable-http2`.
    #[tokio::test]
    async fn alpn_offers_h2_only_with_http2() {
        let pki = Pki::new("test ca");
        let (_, _, server) = pki.leaf("server", &[], true);
        pki.write_server_pem(&server, Duration::ZERO);
        let router = pki.leaf("router", &[ROUTER], false);
        let tls = pki.tls_config(&[ROUTER], false);
        for (http2, expected) in [(true, b"h2".as_slice()), (false, b"http/1.1".as_slice())] {
            let config = server_config(&tls, http2, Arc::new(UriSanIdentities)).unwrap();
            let addr = serve(config).await;
            let tcp = TcpStream::connect(addr).await.unwrap();
            let offer = client(
                &pki,
                Some((router.0.clone(), router.1.clone_key())),
                &[b"h2", b"http/1.1"],
            );
            let stream = TlsConnector::from(offer)
                .connect(ServerName::IpAddress(Ipv4Addr::LOCALHOST.into()), tcp)
                .await
                .unwrap();
            assert_eq!(stream.get_ref().1.alpn_protocol(), Some(expected));
        }
    }

    /// With refresh, a rotated certificate is served from the next handshake
    /// on, and a file that no longer loads leaves the last good one serving.
    #[tokio::test]
    async fn refresh_serves_a_rotated_certificate() {
        let pki = Pki::new("test ca");
        let (first, _, first_pem) = pki.leaf("first", &[], true);
        let (second, _, second_pem) = pki.leaf("second", &[], true);
        pki.write_server_pem(&first_pem, Duration::ZERO);
        let config = server_config(
            &pki.tls_config(&[ROUTER], true),
            false,
            Arc::new(UriSanIdentities),
        )
        .unwrap();
        let addr = serve(config).await;
        let router = pki.leaf("router", &[ROUTER], false);
        let served = || async {
            let identity = Some((router.0.clone(), router.1.clone_key()));
            get_kind(addr, client(&pki, identity, &[])).await.unwrap().0
        };

        assert_eq!(served().await, first[0].to_vec());
        pki.write_server_pem(&second_pem, Duration::from_secs(10));
        assert_eq!(served().await, second[0].to_vec());
        pki.write_server_pem("not a certificate", Duration::from_secs(20));
        assert_eq!(served().await, second[0].to_vec());
    }

    /// A [`client_config`] client presents the server's own certificate, which
    /// a peer listener allowing its identity serves, and accepts only a peer
    /// whose certificate names the address it dials.
    #[tokio::test]
    async fn the_client_config_presents_the_own_certificate_and_checks_the_peer_address() {
        const ENGINE: &str = "spiffe://example.org/ns/serving/sa/engine";
        let pki = Pki::new("test ca");
        let own = pki.engine_pem("engine", &[ENGINE], Ipv4Addr::LOCALHOST);
        pki.write_server_pem(&own, Duration::ZERO);
        let tls = pki.tls_config(&[ENGINE], false);
        let client = Arc::new(client_config(&tls).unwrap());
        // Without client auth there is no CA to verify a peer with.
        let no_ca = TlsConfig {
            client_auth: None,
            ..tls.clone()
        };
        assert!(
            client_config(&no_ca)
                .unwrap_err()
                .contains("--ssl-ca-certs")
        );
        let peer = |ip: Ipv4Addr| {
            let path = pki.path("peer.pem");
            std::fs::write(&path, pki.engine_pem("peer", &[], ip)).unwrap();
            let tls = TlsConfig {
                certfile: path.clone(),
                keyfile: path,
                ..tls.clone()
            };
            serve(server_config(&tls, false, Arc::new(UriSanIdentities)).unwrap())
        };

        let addr = peer(Ipv4Addr::LOCALHOST).await;
        let (_, alpn, response) = get_kind(addr, client.clone()).await.unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert_eq!(alpn.as_deref(), Some(b"http/1.1".as_slice()));

        let addr = peer(Ipv4Addr::new(127, 0, 0, 2)).await;
        let refused = get_kind(addr, client).await.unwrap_err();
        assert!(
            matches!(
                refused
                    .get_ref()
                    .and_then(|e| e.downcast_ref::<rustls::Error>()),
                Some(rustls::Error::InvalidCertificate(
                    CertificateError::NotValidForName
                        | CertificateError::NotValidForNameContext { .. }
                ))
            ),
            "{refused:?}"
        );
    }

    /// A drain closes the listener without waiting out the handshake of a
    /// client that connected and never sent its hello.
    #[tokio::test(start_paused = true)]
    async fn a_drain_ends_an_unfinished_handshake() {
        let pki = Pki::new("test ca");
        let (_, _, server) = pki.leaf("server", &[], true);
        pki.write_server_pem(&server, Duration::ZERO);
        let config = server_config(
            &pki.tls_config(&[ROUTER], false),
            false,
            Arc::new(UriSanIdentities),
        )
        .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (drain, drained) = tokio::sync::oneshot::channel::<()>();
        let served = tokio::spawn(connections::serve(
            listener,
            Router::new(),
            None,
            Some(TlsAcceptor::from(config)),
            async move {
                let _ = drained.await;
            },
        ));
        let _silent = TcpStream::connect(addr).await.unwrap();
        // Paused time advances only once the server accepted the connection
        // and waits for its hello.
        tokio::time::sleep(Duration::from_millis(10)).await;
        let start = tokio::time::Instant::now();
        drain.send(()).unwrap();
        served.await.unwrap();
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "{:?}",
            start.elapsed()
        );
    }

    /// A rewrite cut short names the end marker it is missing as text.
    #[test]
    fn a_truncated_certificate_names_its_missing_end_marker() {
        let pki = Pki::new("test ca");
        let (_, _, pem) = pki.leaf("server", &[], true);
        let cut = &pem[..pem.find("-----END CERTIFICATE-----").unwrap()];
        pki.write_server_pem(cut, Duration::ZERO);
        let path = PathBuf::from(pki.path("server.pem"));
        let provider = rustls::crypto::ring::default_provider();
        let error = load_key(&path, &path, &provider).unwrap_err();
        assert!(
            error.ends_with(": missing its -----END CERTIFICATE----- line"),
            "{error}"
        );
    }
}
