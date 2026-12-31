//! The `--ssl-port` listener's TLS, beside the plaintext `--port`. Every
//! connection is TLS 1.3. `--ssl-client-auth none` requests no client
//! certificate. With `required`, a client must present a certificate that
//! chains to `--ssl-ca-certs` and carries one of
//! `--ssl-allowed-client-identities`, as a [`ClientIdentityExtractor`] reads
//! them; anything else fails the handshake. With `--enable-ssl-refresh`, a
//! background task reads the certificate and key files every 10 s and swaps
//! in their pair when their content changed, the key matches the leaf and the
//! leaf is valid now, so certificates rotated in place keep serving; a pair
//! that fails leaves the loaded one serving (see [`OwnCert`]).
//!
//! The single entry `*` accepts any certificate that chains to
//! `--ssl-ca-certs` without reading its identities, and startup warns that the
//! CA is then the only check. It is for a private CA that signs nothing but
//! the serving fleet: with a company-wide CA it admits any holder of a
//! certificate.
//!
//! [`client_config`] is the same certificate's client side, for an embedding
//! package's calls to peer engines' TLS listeners.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, LazyLock, Mutex, PoisonError, Weak};
use std::time::Duration;

use arc_swap::ArcSwap;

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
use sha2::{Digest as _, Sha256};
use x509_parser::certificate::Validity;
use x509_parser::extensions::GeneralName;

use crate::api_server::core::{ExtensionCounter, ExtensionGauge};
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
    let cert = OwnCert::load(tls, provider.clone(), "server")?;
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
/// (`--ssl-certfile` and `--ssl-keyfile`, reloaded as the listener reloads
/// them under `--enable-ssl-refresh`) and accepts a server whose certificate chains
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
    let cert = OwnCert::load(tls, provider.clone(), "client")?;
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

/// How often, with `--enable-ssl-refresh`, the certificate and key files are
/// read for a new pair. A renewed certificate is written well before the old
/// one expires, so 10 s of delay costs nothing, and two small reads every
/// 10 s cost nothing either; a pair caught mid-write (a new certificate with
/// the old key) is read again one interval later.
const RELOAD_INTERVAL: Duration = Duration::from_secs(10);

/// `sglang:frontend_tls_certificate_reloads_total`, by `certfile`, `side`
/// ([`OwnCert::side`]) and `outcome`: `success`, `invalid` (the files do not
/// hold a usable pair) or `read_error`. A failure is counted, and logged,
/// once until it changes.
static RELOADS: LazyLock<&'static ExtensionCounter> = LazyLock::new(|| {
    ExtensionCounter::register(
        "sglang:frontend_tls_certificate_reloads_total",
        "Reloads of the TLS certificate and key files under --enable-ssl-refresh, by outcome.",
    )
});

/// `sglang:frontend_tls_certificate_expiry_timestamp_seconds`, by `certfile`
/// and `side`: the loaded leaf certificate's notAfter, in Unix seconds.
static EXPIRY: LazyLock<&'static ExtensionGauge> = LazyLock::new(|| {
    ExtensionGauge::register(
        "sglang:frontend_tls_certificate_expiry_timestamp_seconds",
        "The notAfter of the loaded TLS leaf certificate, in Unix seconds.",
    )
});

/// The SHA-256 of the certificate file's and the key file's bytes.
type Digest = [[u8; 32]; 2];

/// Reloads of pairs loaded outside a tokio runtime: the listener's, which
/// `runtime::start` loads before the api runtime exists, and
/// [`client_config`]'s, which an embedding package builds at startup.
/// [`start_pending_reloads`] starts them once the api runtime serves.
type PendingReload = Pin<Box<dyn Future<Output = ()> + Send>>;
static PENDING_RELOADS: Mutex<Vec<PendingReload>> = Mutex::new(Vec::new());

/// Start the reloads loaded outside a tokio runtime on this one, the api
/// runtime as it starts serving, which cancels them on shutdown or at the
/// drain's end, as it does the metrics flusher.
pub(crate) fn start_pending_reloads() {
    let pending = std::mem::take(
        &mut *PENDING_RELOADS
            .lock()
            .unwrap_or_else(PoisonError::into_inner),
    );
    for reload in pending {
        tokio::spawn(reload);
    }
}

/// The server's certificate and key, which it serves and, as a client
/// ([`client_config`]), presents. A handshake only clones the loaded pair.
/// With `refresh`, a task ([`reload_every_interval`]) reads both files every
/// [`RELOAD_INTERVAL`] and swaps in their pair when their content changed
/// and holds a valid pair: a renewal written in place, and a fix that changes
/// no byte (a `chmod`) or keeps the mtime, are both picked up. It starts with
/// the load when that runs on a tokio runtime, else when the api runtime
/// starts serving ([`start_pending_reloads`]), and also ends once this is
/// dropped.
#[derive(Debug)]
struct OwnCert {
    certfile: String,
    keyfile: String,
    provider: Arc<CryptoProvider>,
    /// `server` (the TLS listener's) or `client` (`client_config`'s): the
    /// metrics' `side` label, as both load the same files.
    side: &'static str,
    key: ArcSwap<CertifiedKey>,
}

impl OwnCert {
    fn load(
        tls: &TlsConfig,
        provider: Arc<CryptoProvider>,
        side: &'static str,
    ) -> Result<Arc<Self>, String> {
        let (certfile, keyfile) = (Path::new(&tls.certfile), Path::new(&tls.keyfile));
        let files = PairFiles::read(certfile, keyfile)?;
        let pair = load_pair(&files, certfile, keyfile, &provider)?;
        let cert = Arc::new(Self {
            certfile: tls.certfile.clone(),
            keyfile: tls.keyfile.clone(),
            provider,
            side,
            key: ArcSwap::new(pair.key.clone()),
        });
        cert.set_expiry(&pair);
        if tls.refresh {
            for outcome in ["success", "invalid", "read_error"] {
                RELOADS.init_series(&cert.labels(Some(outcome)));
            }
            let reload = Box::pin(reload_every_interval(Arc::downgrade(&cert), files.digest()));
            match tokio::runtime::Handle::try_current() {
                Ok(runtime) => drop(runtime.spawn(reload)),
                Err(_) => PENDING_RELOADS
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(reload),
            }
        }
        Ok(cert)
    }

    /// What the next handshake serves or presents.
    fn current(&self) -> Arc<CertifiedKey> {
        self.key.load_full()
    }

    /// One reload: read both files and swap in their pair when their content
    /// is not `loaded` and holds a pair valid now. A failure is logged and
    /// counted only when it is not `failed`, the one before; the same bad
    /// content is still checked again, as a certificate not valid yet becomes
    /// valid without a change.
    fn reload(&self, loaded: &mut Digest, failed: &mut Option<Failure>) {
        let (certfile, keyfile) = (Path::new(&self.certfile), Path::new(&self.keyfile));
        let (failure, outcome, error) = match PairFiles::read(certfile, keyfile) {
            Err(error) => (Failure::Read(error.clone()), "read_error", error),
            Ok(files) => {
                let digest = files.digest();
                if digest == *loaded {
                    *failed = None;
                    return;
                }
                let pair = load_pair(&files, certfile, keyfile, &self.provider)
                    .and_then(|pair| pair.valid_now().map(|()| pair));
                match pair {
                    Ok(pair) => {
                        self.key.store(pair.key.clone());
                        self.set_expiry(&pair);
                        RELOADS.inc(&self.labels(Some("success")));
                        tracing::info!(certfile = self.certfile, "TLS certificate reloaded");
                        *loaded = digest;
                        *failed = None;
                        return;
                    }
                    Err(error) => (Failure::Invalid(digest), "invalid", error),
                }
            }
        };
        if failed.as_ref() != Some(&failure) {
            RELOADS.inc(&self.labels(Some(outcome)));
            tracing::error!("TLS certificate refresh: {error}; serving the loaded one");
        }
        *failed = Some(failure);
    }

    fn set_expiry(&self, pair: &Pair) {
        EXPIRY.set(
            &self.labels(None),
            pair.validity.not_after.timestamp() as f64,
        );
    }

    /// The metrics' labels: the expiry gauge's, and with `outcome` the
    /// reload counter's.
    fn labels<'a>(&'a self, outcome: Option<&'a str>) -> Vec<(&'static str, &'a str)> {
        let mut labels = vec![("certfile", self.certfile.as_str()), ("side", self.side)];
        labels.extend(outcome.map(|outcome| ("outcome", outcome)));
        labels
    }
}

/// Reload `cert` every [`RELOAD_INTERVAL`] from the content `loaded` until
/// it is dropped. Each reload runs on the blocking pool, as file reads
/// block: a stalled filesystem holds no api worker.
async fn reload_every_interval(cert: Weak<OwnCert>, mut loaded: Digest) {
    let start = tokio::time::Instant::now() + RELOAD_INTERVAL;
    let mut ticks = tokio::time::interval_at(start, RELOAD_INTERVAL);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut failed = None;
    loop {
        ticks.tick().await;
        let Some(cert) = cert.upgrade() else {
            return;
        };
        let reloaded = tokio::task::spawn_blocking(move || {
            cert.reload(&mut loaded, &mut failed);
            (loaded, failed)
        })
        .await;
        match reloaded {
            Ok(state) => (loaded, failed) = state,
            // Cancelled with the runtime, or a panic the hook has reported.
            Err(error) => {
                if error.is_panic() {
                    tracing::error!("TLS certificate refresh stopped: {error}");
                }
                return;
            }
        }
    }
}

/// A failed reload, as far as telling it from the next one goes.
#[derive(Debug, PartialEq)]
enum Failure {
    /// A file did not read, with this error.
    Read(String),
    /// The files, with this content, held no valid pair.
    Invalid(Digest),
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

/// The certificate file's and the key file's bytes, as one read found them.
struct PairFiles {
    cert: Vec<u8>,
    key: Vec<u8>,
}

impl PairFiles {
    fn read(certfile: &Path, keyfile: &Path) -> Result<Self, String> {
        let read = |what: &str, path: &Path| {
            std::fs::read(path).map_err(|e| format!("TLS {what} {}: {e}", path.display()))
        };
        Ok(Self {
            cert: read("certificate", certfile)?,
            key: read("key", keyfile)?,
        })
    }

    fn digest(&self) -> Digest {
        [&self.cert, &self.key].map(|bytes| Sha256::digest(bytes).into())
    }
}

/// A loaded pair and its leaf certificate's validity.
struct Pair {
    key: Arc<CertifiedKey>,
    validity: Validity,
}

impl Pair {
    /// Fails unless the leaf certificate is valid now.
    fn valid_now(&self) -> Result<(), String> {
        if self.validity.is_valid() {
            return Ok(());
        }
        Err(format!(
            "the certificate is valid from {} to {}, not now",
            self.validity.not_before, self.validity.not_after
        ))
    }
}

/// The pair in `files`: a certificate chain (leaf first) and the key that
/// matches the leaf. Startup refuses a pair this fails; a reload also
/// refuses one not valid now ([`Pair::valid_now`]).
fn load_pair(
    files: &PairFiles,
    certfile: &Path,
    keyfile: &Path,
    provider: &CryptoProvider,
) -> Result<Pair, String> {
    let chain = CertificateDer::pem_slice_iter(&files.cert)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("TLS certificate {}: {}", certfile.display(), pem_error(&e)))?;
    let Some(leaf) = chain.first() else {
        return Err(format!(
            "TLS certificate {}: no certificate",
            certfile.display()
        ));
    };
    let validity = x509_parser::parse_x509_certificate(leaf)
        .map_err(|e| format!("TLS certificate {}: {e}", certfile.display()))?
        .1
        .validity()
        .clone();
    let key = PrivateKeyDer::from_pem_slice(&files.key)
        .map_err(|e| format!("TLS key {}: {}", keyfile.display(), pem_error(&e)))?;
    let pair_error = |e: rustls::Error| {
        format!(
            "TLS certificate {} and key {}: {e}",
            certfile.display(),
            keyfile.display()
        )
    };
    let key = provider
        .key_provider
        .load_private_key(key)
        .map_err(pair_error)?;
    let key = CertifiedKey::new(chain, key);
    key.keys_match().map_err(pair_error)?;
    Ok(Pair {
        key: Arc::new(key),
        validity,
    })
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
    use std::path::PathBuf;
    use std::time::{Duration, SystemTime};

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
            self.issue(cn, uris, ips, vec![purpose], |_| {})
        }

        /// A server leaf with subject CN `cn`, valid from `not_before` to
        /// `not_after` (years, on January 1st): its DER and its combined PEM.
        fn server_leaf_valid(
            &self,
            cn: &str,
            not_before: i32,
            not_after: i32,
        ) -> (CertificateDer<'static>, String) {
            let (chain, _, pem) = self.issue(
                cn,
                &[],
                &[Ipv4Addr::LOCALHOST],
                vec![ExtendedKeyUsagePurpose::ServerAuth],
                |params| {
                    params.not_before = rcgen::date_time_ymd(not_before, 1, 1);
                    params.not_after = rcgen::date_time_ymd(not_after, 1, 1);
                },
            );
            (chain[0].clone(), pem)
        }

        /// An engine's certificate and key as one PEM: URI SANs `uris`, the
        /// IP SAN `ip`, and both purposes, since an engine serves it and, as
        /// a client, presents it.
        fn engine_pem(&self, cn: &str, uris: &[&str], ip: Ipv4Addr) -> String {
            let purposes = vec![
                ExtendedKeyUsagePurpose::ServerAuth,
                ExtendedKeyUsagePurpose::ClientAuth,
            ];
            self.issue(cn, uris, &[ip], purposes, |_| {}).2
        }

        /// A leaf with subject CN `cn`, URI SANs `uris`, IP SANs `ips` and
        /// the extended key usages `purposes`, its other parameters as
        /// `customize` leaves them: its chain and key, and the two as one
        /// combined PEM file.
        fn issue(
            &self,
            cn: &str,
            uris: &[&str],
            ips: &[Ipv4Addr],
            purposes: Vec<ExtendedKeyUsagePurpose>,
            customize: impl FnOnce(&mut CertificateParams),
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
            customize(&mut params);
            let cert = params.signed_by(&key, &self.ca).unwrap();
            let file = format!("{}{}", cert.pem(), key.serialize_pem());
            let key = PrivateKeyDer::try_from(key.serialize_der()).unwrap();
            (vec![cert.der().clone()], key, file)
        }

        fn path(&self, name: &str) -> String {
            self.dir.join(name).to_str().unwrap().to_owned()
        }

        /// Write the server's PEM, always with the same mtime, so a reload
        /// can tell a new one only by its content.
        fn write_server_pem(&self, contents: &str) {
            let path = self.dir.join("server.pem");
            std::fs::write(&path, contents).unwrap();
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(1 << 30))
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
        pki.write_server_pem(&server);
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
        pki.write_server_pem(&server);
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
        pki.write_server_pem(&server);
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
        pki.write_server_pem(&server);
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
        pki.write_server_pem(&server);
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

    /// Past the reloader's next tick, on a clock paused meanwhile: it ticks
    /// every [`RELOAD_INTERVAL`] from its start, so the paused clock runs that
    /// tick first, and no time passes. The clock runs between ticks, as a
    /// paused clock jumping ahead mid-handshake would time the handshake out.
    async fn after_a_tick() {
        tokio::time::pause();
        tokio::time::sleep(RELOAD_INTERVAL + Duration::from_millis(1)).await;
        tokio::time::resume();
    }

    /// The reload counter's value for `outcome`.
    fn reloads(cert: &OwnCert, outcome: &str) -> Option<u64> {
        RELOADS.value(&cert.labels(Some(outcome)))
    }

    /// With refresh, a rotated certificate is served over real handshakes
    /// once the reloader ran a tick; a file that no longer loads leaves the
    /// last good one serving.
    #[tokio::test]
    async fn refresh_serves_a_rotated_certificate() {
        let pki = Pki::new("test ca");
        let (first, _, first_pem) = pki.leaf("first", &[], true);
        let (second, _, second_pem) = pki.leaf("second", &[], true);
        pki.write_server_pem(&first_pem);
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
        pki.write_server_pem(&second_pem);
        after_a_tick().await;
        assert_eq!(served().await, second[0].to_vec());
        pki.write_server_pem("not a certificate");
        after_a_tick().await;
        assert_eq!(served().await, second[0].to_vec());
    }

    /// With refresh, new content is served after one tick although the file
    /// keeps its mtime, and the expiry gauge follows the loaded leaf. Without
    /// refresh, the first pair serves on.
    #[tokio::test]
    async fn refresh_reloads_new_content_with_the_same_mtime() {
        let pki = Pki::new("test ca");
        let (first, first_pem) = pki.server_leaf_valid("first", 2000, 2100);
        let (second, second_pem) = pki.server_leaf_valid("second", 2000, 2101);
        pki.write_server_pem(&first_pem);
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let load = |refresh, side| {
            OwnCert::load(&pki.tls_config(&[ROUTER], refresh), provider.clone(), side).unwrap()
        };
        let (refreshed, fixed) = (load(true, "server"), load(false, "client"));
        let expiry = || EXPIRY.value(&refreshed.labels(None));
        // 2100-01-01 and 2101-01-01 in Unix seconds.
        assert_eq!(expiry(), Some(4_102_444_800.0));
        assert_eq!(refreshed.current().cert[0], first);
        assert_eq!(fixed.current().cert[0], first);

        pki.write_server_pem(&second_pem);
        after_a_tick().await;
        assert_eq!(refreshed.current().cert[0], second);
        assert_eq!(expiry(), Some(4_133_980_800.0));
        assert_eq!(reloads(&refreshed, "success"), Some(1));
        assert_eq!(fixed.current().cert[0], first);
    }

    /// A pair loaded outside a tokio runtime, as the listener's and
    /// `client_config`'s are at startup, reloads only once the api runtime
    /// starts serving and starts the pending reloads.
    #[test]
    fn a_pair_loaded_outside_a_runtime_reloads_once_serving_starts() {
        let pki = Pki::new("test ca");
        let (first, first_pem) = pki.server_leaf_valid("first", 2000, 2100);
        let (second, second_pem) = pki.server_leaf_valid("second", 2000, 2100);
        pki.write_server_pem(&first_pem);
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let cert = OwnCert::load(&pki.tls_config(&[ROUTER], true), provider, "client").unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            pki.write_server_pem(&second_pem);
            after_a_tick().await;
            assert_eq!(cert.current().cert[0], first);
            start_pending_reloads();
            after_a_tick().await;
            assert_eq!(cert.current().cert[0], second);
        });
    }

    /// A file that does not load leaves the loaded pair serving, and is
    /// logged and counted once however many ticks find it; the fixed file is
    /// served from the next tick.
    #[tokio::test]
    async fn a_bad_file_is_reported_once_and_the_fix_is_served() {
        let pki = Pki::new("test ca");
        let (first, first_pem) = pki.server_leaf_valid("first", 2000, 2100);
        let (second, second_pem) = pki.server_leaf_valid("second", 2000, 2100);
        pki.write_server_pem(&first_pem);
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let cert = OwnCert::load(&pki.tls_config(&[ROUTER], true), provider, "server").unwrap();
        assert_eq!(cert.current().cert[0], first);

        pki.write_server_pem("not a certificate");
        for _ in 0..3 {
            after_a_tick().await;
            assert_eq!(cert.current().cert[0], first);
        }
        // Counted where it is logged.
        assert_eq!(reloads(&cert, "invalid"), Some(1));

        pki.write_server_pem(&second_pem);
        after_a_tick().await;
        assert_eq!(cert.current().cert[0], second);
        assert_eq!(reloads(&cert, "success"), Some(1));
    }

    /// A reload refuses a certificate with another leaf's key, and a leaf
    /// that expired, and keeps the loaded pair.
    #[tokio::test]
    async fn a_reload_refuses_a_mismatched_or_expired_pair() {
        let pki = Pki::new("test ca");
        let (first, first_pem) = pki.server_leaf_valid("first", 2000, 2100);
        pki.write_server_pem(&first_pem);
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let cert = OwnCert::load(&pki.tls_config(&[ROUTER], true), provider, "server").unwrap();
        assert_eq!(cert.current().cert[0], first);
        let key_at = |pem: &str| {
            pem.find(concat!("-----BEGIN ", "PRIVATE KEY-----"))
                .unwrap()
        };

        let (_, second_pem) = pki.server_leaf_valid("second", 2000, 2100);
        let (_, third_pem) = pki.server_leaf_valid("third", 2000, 2100);
        let mismatched = format!(
            "{}{}",
            &second_pem[..key_at(&second_pem)],
            &third_pem[key_at(&third_pem)..]
        );
        let (_, expired) = pki.server_leaf_valid("expired", 2000, 2001);
        for pem in [mismatched, expired] {
            pki.write_server_pem(&pem);
            after_a_tick().await;
            assert_eq!(cert.current().cert[0], first);
        }
        assert_eq!(reloads(&cert, "invalid"), Some(2));
        assert_eq!(reloads(&cert, "success"), Some(0));
    }

    /// A [`client_config`] client presents the server's own certificate, which
    /// a peer listener allowing its identity serves, and accepts only a peer
    /// whose certificate names the address it dials.
    #[tokio::test]
    async fn the_client_config_presents_the_own_certificate_and_checks_the_peer_address() {
        const ENGINE: &str = "spiffe://example.org/ns/serving/sa/engine";
        let pki = Pki::new("test ca");
        let own = pki.engine_pem("engine", &[ENGINE], Ipv4Addr::LOCALHOST);
        pki.write_server_pem(&own);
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
        pki.write_server_pem(&server);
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
        pki.write_server_pem(cut);
        let path = PathBuf::from(pki.path("server.pem"));
        let provider = rustls::crypto::ring::default_provider();
        let files = PairFiles::read(&path, &path).unwrap();
        let error = load_pair(&files, &path, &path, &provider).err().unwrap();
        assert!(
            error.ends_with(": missing its -----END CERTIFICATE----- line"),
            "{error}"
        );
    }
}
