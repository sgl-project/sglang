//! TLS configuration for the native HTTP listener, loaded before startup.

use std::sync::Arc;

use tokio_rustls::TlsAcceptor;
use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject};
use tokio_rustls::rustls::{ServerConfig, crypto, version};

use crate::message::config::ServerArgs;

pub(crate) fn load(args: &ServerArgs) -> Result<Option<TlsAcceptor>, String> {
    let (cert_path, key_path) = match (&args.ssl_certfile, &args.ssl_keyfile) {
        (None, None) => return Ok(None),
        (Some(cert), Some(key)) => (cert, key),
        _ => return Err("--ssl-certfile and --ssl-keyfile must be set together".into()),
    };
    if args.deployment_info.dp_size > 1 || args.deployment_info.rust_server_endpoints.len() > 1 {
        return Err("Rust-server HTTPS requires one DP rank: inter-rank control uses HTTP".into());
    }
    if args.custom_warmups_pending {
        return Err("Rust-server HTTPS currently cannot be combined with --warmups".into());
    }
    let cert_error = |error| format!("cannot load --ssl-certfile {cert_path:?}: {error}");
    let certs = CertificateDer::pem_file_iter(cert_path)
        .map_err(cert_error)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(cert_error)?;
    let key = PrivateKeyDer::from_pem_file(key_path)
        .map_err(|error| format!("cannot load --ssl-keyfile {key_path:?}: {error}"))?;
    let mut config =
        ServerConfig::builder_with_provider(Arc::new(crypto::ring::default_provider()))
            .with_protocol_versions(&[&version::TLS13, &version::TLS12])
            .expect("ring supports TLS 1.2 and TLS 1.3")
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .map_err(|error| format!("invalid --ssl-certfile or --ssl-keyfile: {error}"))?;
    if args.http2.is_some() {
        config.alpn_protocols.push(b"h2".to_vec());
    }
    config.alpn_protocols.push(b"http/1.1".to_vec());
    Ok(Some(TlsAcceptor::from(Arc::new(config))))
}
