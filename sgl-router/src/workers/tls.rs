// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Shared TLS configuration for router-to-worker HTTP clients.

use anyhow::{ensure, Context, Result};
use reqwest::{Certificate, ClientBuilder, Identity};
use std::{fs, path::Path};

use crate::config::WorkerTlsConfig;

/// Apply the configured worker trust roots and optional client identity to a
/// reqwest builder. Custom CAs are additive; ordinary platform roots and
/// certificate/hostname verification remain enabled.
pub(crate) fn apply_worker_tls(
    mut builder: ClientBuilder,
    config: &WorkerTlsConfig,
) -> Result<ClientBuilder> {
    if let Some(identity) = &config.client_identity {
        let mut pem = read_pem(&identity.cert_path, "worker client certificate")?;
        pem.push(b'\n');
        pem.extend(read_pem(&identity.key_path, "worker client private key")?);
        let identity = Identity::from_pem(&pem)
            .context("parse worker client certificate and private key PEM")?;
        builder = builder.identity(identity);
    }

    for path in &config.ca_cert_paths {
        let pem = read_pem(path, "worker CA bundle")?;
        let certificates = Certificate::from_pem_bundle(&pem)
            .with_context(|| format!("parse worker CA bundle {}", path.display()))?;
        ensure!(
            !certificates.is_empty(),
            "worker CA bundle {} contains no certificates",
            path.display()
        );
        for certificate in certificates {
            builder = builder.add_root_certificate(certificate);
        }
    }
    Ok(builder)
}

fn read_pem(path: &Path, label: &str) -> Result<Vec<u8>> {
    fs::read(path).with_context(|| format!("read {label} {}", path.display()))
}
