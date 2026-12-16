// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Discover one worker per address returned by the system resolver.

use super::{DiscoveryEvent, WorkerId, WorkerSpec};
use crate::config::DnsDiscoveryConfig;
use std::{collections::BTreeSet, future::Future, io, net::SocketAddr, time::Duration};
use tokio::{
    net::lookup_host,
    sync::mpsc,
    task::JoinHandle,
    time::{sleep, timeout_at, Instant},
};

const STALE_GRACE: Duration = Duration::from_secs(30);

pub(super) fn spawn(cfg: DnsDiscoveryConfig, tx: mpsc::Sender<DiscoveryEvent>) -> JoinHandle<()> {
    tokio::spawn(async move {
        let poll = poll_dns(
            &cfg.host,
            Duration::from_secs(cfg.refresh_interval_secs),
            &tx,
            || lookup_host((cfg.host.as_str(), cfg.port)),
        );
        tokio::select! {
            _ = poll => {},
            _ = tx.closed() => {},
        }
    })
}

async fn poll_dns<I: Iterator<Item = SocketAddr>, F: Future<Output = io::Result<I>>>(
    host: &str,
    interval: Duration,
    tx: &mpsc::Sender<DiscoveryEvent>,
    mut lookup: impl FnMut() -> F,
) -> Result<(), mpsc::error::SendError<DiscoveryEvent>> {
    let mut known = BTreeSet::new();
    let mut expires = None;
    let mut first = true;
    loop {
        let answer = async {
            if !first {
                sleep(interval).await;
            }
            first = false;
            lookup().await
        };
        tokio::pin!(answer);
        // Expire even if the next refresh is far off or the resolver is slow.
        let result = if let Some(deadline) = expires {
            match timeout_at(deadline, &mut answer).await {
                Ok(result) => result,
                Err(_) => {
                    tracing::warn!(host, "DNS grace period expired; removing stale workers");
                    reconcile(BTreeSet::new(), &mut known, tx).await?;
                    expires = None;
                    answer.await
                }
            }
        } else {
            answer.await
        };
        match result {
            Ok(addrs) => {
                expires = None;
                reconcile(addrs.collect(), &mut known, tx).await?;
            }
            Err(error) => {
                tracing::warn!(host, %error, "DNS lookup failed");
                if !known.is_empty() && expires.is_none() {
                    expires = Some(Instant::now() + STALE_GRACE);
                }
            }
        }
    }
}

async fn reconcile(
    current: BTreeSet<SocketAddr>,
    known: &mut BTreeSet<SocketAddr>,
    tx: &mpsc::Sender<DiscoveryEvent>,
) -> Result<(), mpsc::error::SendError<DiscoveryEvent>> {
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

        reconcile([a, b, a].into(), &mut known, &tx).await.unwrap();
        assert_eq!(rx.try_recv().unwrap(), added("http://10.0.0.1:30000"));
        assert_eq!(rx.try_recv().unwrap(), added("http://10.0.0.2:30000"));
        reconcile([b, a].into(), &mut known, &tx).await.unwrap();
        assert!(rx.try_recv().is_err());

        reconcile([b, c].into(), &mut known, &tx).await.unwrap();
        assert_eq!(rx.try_recv().unwrap(), removed("http://10.0.0.1:30000"));
        assert_eq!(rx.try_recv().unwrap(), added("http://[2001:db8::3]:30000"));
        reconcile(BTreeSet::new(), &mut known, &tx).await.unwrap();
        assert_eq!(rx.try_recv().unwrap(), removed("http://10.0.0.2:30000"));
        assert_eq!(
            rx.try_recv().unwrap(),
            removed("http://[2001:db8::3]:30000")
        );
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn expires_once_after_continuous_errors_and_rediscovers_workers() {
        let addr: SocketAddr = "10.0.0.1:30000".parse().unwrap();
        let interval = Duration::from_secs(10);
        let (tx, mut events) = mpsc::channel(8);
        let start = Instant::now();
        let task = tokio::spawn(async move {
            let mut attempts = 0;
            poll_dns("workers.test", interval, &tx, || {
                attempts += 1;
                let attempt = attempts;
                async move {
                    match attempt {
                        1 | 3 | 7 => Ok([addr].into_iter()),
                        6 => {
                            // Keep this lookup in flight across the expiry deadline.
                            sleep(Duration::from_secs(25)).await;
                            Err(io::ErrorKind::NotFound.into())
                        }
                        _ => Err(io::ErrorKind::TimedOut.into()),
                    }
                }
            })
            .await
        });
        let added = events.recv().await.unwrap();
        assert!(matches!(added, DiscoveryEvent::Added(_)));
        // The success at 20s resets the timer; errors at 30s and 40s do
        // not move the deadline. The slow lookup at 50s is still pending.
        assert_eq!(
            timeout_at(start + Duration::from_secs(61), events.recv())
                .await
                .expect("stale workers must expire")
                .unwrap(),
            DiscoveryEvent::Removed {
                id: WorkerId(format!("http://{addr}"))
            }
        );
        assert_eq!(start.elapsed(), Duration::from_secs(60));
        assert_eq!(
            timeout_at(start + Duration::from_secs(86), events.recv())
                .await
                .expect("workers must return after recovery")
                .unwrap(),
            added
        );
        assert_eq!(start.elapsed(), Duration::from_secs(85));
        task.abort();
    }
}
