// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Resolve sibling routers through a headless Service for KV snapshot bootstrap.

use std::future::Future;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use tokio::net::lookup_host;
use tokio::time::{interval, timeout, MissedTickBehavior};
use tracing::{info, warn};

use super::k8s::{peer_address_family, AddressFamily};
use crate::state::kv_events::PeerRegistry;

const POLL_INTERVAL: Duration = Duration::from_secs(5);
const MAX_FAILURES: u32 = 3;

/// A and AAAA records carry no port. Siblings listen on the same HTTP port.
pub fn spawn(host: String, listen_host: &str, port: u16, peers: Arc<PeerRegistry>) {
    let family = peer_address_family(listen_host);
    let mut own_ips = Vec::new();
    // status.podIPs is comma-separated when injected via the downward API.
    for value in [std::env::var("POD_IP"), std::env::var("POD_IPS")]
        .into_iter()
        .flatten()
    {
        own_ips.extend(
            value
                .split(',')
                .filter_map(|ip| ip.trim().parse::<IpAddr>().ok()),
        );
    }
    if let Ok(ip) = listen_host.parse::<IpAddr>() {
        if !ip.is_unspecified() {
            own_ips.push(ip);
        }
    }
    if own_ips.is_empty() {
        warn!("kv-bootstrap: set POD_IP or POD_IPS to exclude this router from DNS peers");
    }
    info!(%host, port, "kv-bootstrap: watching DNS peers");
    tokio::spawn(async move {
        watch(&host, &peers, || async {
            let addrs = lookup_host((host.as_str(), port)).await?;
            Ok(peer_urls(addrs, family, &own_ips))
        })
        .await;
    });
}

fn peer_urls(
    addrs: impl Iterator<Item = SocketAddr>,
    family: AddressFamily,
    own_ips: &[IpAddr],
) -> Vec<String> {
    let mut urls: Vec<_> = addrs
        .filter(|addr| match family {
            AddressFamily::V4 => addr.is_ipv4(),
            AddressFamily::V6 => addr.is_ipv6(),
            AddressFamily::Any => true,
        })
        .filter(|addr| !own_ips.contains(&addr.ip()))
        .map(|addr| format!("http://{addr}"))
        .collect();
    urls.sort_unstable();
    urls.dedup();
    urls
}

async fn watch<F, Fut>(host: &str, peers: &PeerRegistry, mut resolve: F)
where
    F: FnMut() -> Fut,
    Fut: Future<Output = io::Result<Vec<String>>>,
{
    let mut ticks = interval(POLL_INTERVAL);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut failures = 0_u32;
    loop {
        ticks.tick().await;
        match timeout(POLL_INTERVAL, resolve())
            .await
            .unwrap_or_else(|_| Err(io::ErrorKind::TimedOut.into()))
        {
            Ok(urls) => {
                failures = 0;
                peers.replace(urls);
            }
            Err(error) => {
                failures = failures.saturating_add(1);
                if failures == 1 {
                    warn!(%host, %error, "kv-bootstrap: DNS lookup failed, retrying");
                }
                // A headless Service with no ready replicas may return NXDOMAIN.
                // Let the first fleet boot cold after bounded retries, and stop
                // offering stale peers during an extended resolver outage.
                if failures == MAX_FAILURES {
                    warn!(%host, %error, "kv-bootstrap: DNS unavailable, clearing peers");
                    peers.replace(Vec::new());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::future::{pending, ready};

    #[test]
    fn filters_self_and_unreachable_families_and_stabilizes_dns_order() {
        let own = ["10.1.0.1".parse().unwrap(), "fd00::1".parse().unwrap()];
        let addrs = [
            "[fd00::2]:8090",
            "10.1.0.1:8090",
            "10.1.0.2:8090",
            "[fd00::1]:8090",
            "10.1.0.2:8090",
        ]
        .map(|addr| addr.parse().unwrap());
        let urls = |family| peer_urls(addrs.into_iter(), family, &own);
        assert_eq!(urls(AddressFamily::V4), ["http://10.1.0.2:8090"]);
        assert_eq!(urls(AddressFamily::V6), ["http://[fd00::2]:8090"]);
        assert_eq!(
            urls(AddressFamily::Any),
            ["http://10.1.0.2:8090", "http://[fd00::2]:8090"]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn slow_lookups_do_not_block_initial_cold_start_forever() {
        let peers = PeerRegistry::new();
        let task = watch("routers", &peers, pending);
        tokio::pin!(task);
        for _ in 0..MAX_FAILURES {
            assert!(futures::poll!(&mut task).is_pending());
            assert!(!peers.synced());
            tokio::time::advance(POLL_INTERVAL).await;
        }
        assert!(futures::poll!(&mut task).is_pending());
        assert!(peers.known_to_have_no_peers());
    }

    #[tokio::test(start_paused = true)]
    async fn refresh_preserves_peers_across_transient_failures_and_recovers() {
        let peers = PeerRegistry::new();
        let missing = || Err(io::ErrorKind::NotFound.into());
        let answer = Cell::new(None);
        let task = watch("routers", &peers, || ready(answer.take().unwrap()));
        tokio::pin!(task);
        for (reply, expected) in [
            (Ok(vec!["a".into()]), vec!["a"]),
            (missing(), vec!["a"]),
            (Ok(vec!["b".into()]), vec!["b"]),
            (missing(), vec!["b"]),
            (missing(), vec!["b"]),
            (missing(), vec![]),
            (Ok(vec!["c".into()]), vec!["c"]),
            (Ok(vec![]), vec![]),
        ] {
            answer.set(Some(reply));
            assert!(futures::poll!(&mut task).is_pending());
            assert!(peers.synced());
            assert_eq!(peers.candidates(), expected);
            // Once a sibling has been seen, an empty set can be transient.
            assert!(!peers.known_to_have_no_peers());
            tokio::time::advance(POLL_INTERVAL).await;
        }
    }
}
