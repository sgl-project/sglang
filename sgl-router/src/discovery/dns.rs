// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Discover one worker per address returned by the system resolver.

use super::{DiscoveryEvent, WorkerId, WorkerSpec};
use crate::config::DnsDiscoveryConfig;
use std::{collections::BTreeSet, io, net::SocketAddr, time::Duration};
use tokio::{net::lookup_host, sync::mpsc, task::JoinHandle, time::sleep};

pub(super) fn spawn(cfg: DnsDiscoveryConfig, tx: mpsc::Sender<DiscoveryEvent>) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut known = BTreeSet::new();
        let poll = async {
            loop {
                let answer = lookup_host((cfg.host.as_str(), cfg.port)).await;
                if reconcile(&cfg.host, answer, &mut known, &tx).await.is_err() {
                    break;
                }
                sleep(Duration::from_secs(cfg.refresh_interval_secs)).await;
            }
        };
        tokio::select! {
            _ = poll => {},
            _ = tx.closed() => {},
        }
    })
}

async fn reconcile(
    host: &str,
    answer: io::Result<impl Iterator<Item = SocketAddr>>,
    known: &mut BTreeSet<SocketAddr>,
    tx: &mpsc::Sender<DiscoveryEvent>,
) -> Result<(), mpsc::error::SendError<DiscoveryEvent>> {
    let current: BTreeSet<_> = match answer {
        Ok(addrs) => addrs.collect(),
        Err(error) => {
            tracing::warn!(host, %error, "DNS lookup failed; retaining known workers");
            return Ok(());
        }
    };

    for addr in known.difference(&current) {
        tx.send(DiscoveryEvent::Removed {
            id: WorkerId(format!("http://{addr}")),
        })
        .await?;
    }
    for addr in current.difference(known) {
        let url = format!("http://{addr}");
        tx.send(DiscoveryEvent::Added(WorkerSpec {
            id: WorkerId(url.clone()),
            url,
            ..Default::default()
        }))
        .await?;
    }
    *known = current;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn reconciles_rollout_without_churning_unchanged_workers() {
        let a: SocketAddr = "10.0.0.1:30000".parse().unwrap();
        let b: SocketAddr = "10.0.0.2:30000".parse().unwrap();
        let c: SocketAddr = "[2001:db8::3]:30000".parse().unwrap();
        let host = "workers.test";
        let mut known = BTreeSet::new();
        let (tx, mut rx) = mpsc::channel(8);
        let added = |url: &str| {
            DiscoveryEvent::Added(WorkerSpec {
                id: WorkerId(url.into()),
                url: url.into(),
                ..Default::default()
            })
        };
        let removed = |url: &str| DiscoveryEvent::Removed {
            id: WorkerId(url.into()),
        };

        reconcile(host, Ok([a, b, a].into_iter()), &mut known, &tx)
            .await
            .unwrap();
        assert_eq!(rx.try_recv().unwrap(), added("http://10.0.0.1:30000"));
        assert_eq!(rx.try_recv().unwrap(), added("http://10.0.0.2:30000"));
        reconcile(host, Ok([b, a].into_iter()), &mut known, &tx)
            .await
            .unwrap();
        reconcile(
            host,
            Err::<std::iter::Empty<SocketAddr>, _>(io::ErrorKind::TimedOut.into()),
            &mut known,
            &tx,
        )
        .await
        .unwrap();
        assert!(rx.try_recv().is_err());

        reconcile(host, Ok([b, c].into_iter()), &mut known, &tx)
            .await
            .unwrap();
        assert_eq!(rx.try_recv().unwrap(), removed("http://10.0.0.1:30000"));
        assert_eq!(rx.try_recv().unwrap(), added("http://[2001:db8::3]:30000"));
        reconcile(host, Ok(std::iter::empty()), &mut known, &tx)
            .await
            .unwrap();
        assert_eq!(rx.try_recv().unwrap(), removed("http://10.0.0.2:30000"));
        assert_eq!(
            rx.try_recv().unwrap(),
            removed("http://[2001:db8::3]:30000")
        );
        assert!(rx.try_recv().is_err());
    }
}
