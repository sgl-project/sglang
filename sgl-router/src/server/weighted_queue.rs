// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, VecDeque},
    fmt,
    sync::{Arc, Mutex},
    time::Duration,
};

use serde::Deserialize;
use tokio::{sync::oneshot, time::Instant};

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum QueueMode {
    Off,
    #[default]
    Request,
    Tenant,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightedQueueConfig {
    pub max_inflight: usize,
    #[serde(default)]
    pub mode: QueueMode,
    #[serde(default)]
    pub backend: Option<crate::server::backend_capacity::BackendCapacityConfig>,
    #[serde(default = "default_requests")]
    pub max_tenants: usize,
    #[serde(default = "default_tenant_requests")]
    pub max_queued_requests_per_tenant: usize,
    #[serde(default = "default_tenant_bytes")]
    pub max_queued_body_bytes_per_tenant: usize,
    #[serde(default = "default_requests")]
    pub max_queued_requests: usize,
    #[serde(default = "default_bytes")]
    pub max_queued_body_bytes: usize,
    #[serde(default = "default_timeout")]
    pub queue_timeout_ms: u64,
}
fn default_tenant_requests() -> usize {
    128
}
fn default_tenant_bytes() -> usize {
    8 * 1024 * 1024
}
impl Default for WeightedQueueConfig {
    fn default() -> Self {
        Self {
            max_inflight: 1,
            mode: QueueMode::Request,
            backend: None,
            max_tenants: default_requests(),
            max_queued_requests_per_tenant: default_tenant_requests(),
            max_queued_body_bytes_per_tenant: default_tenant_bytes(),
            max_queued_requests: default_requests(),
            max_queued_body_bytes: default_bytes(),
            queue_timeout_ms: default_timeout(),
        }
    }
}
fn default_requests() -> usize {
    1024
}
fn default_bytes() -> usize {
    67_108_864
}
fn default_timeout() -> u64 {
    30_000
}

impl WeightedQueueConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_inflight == 0
            || self.max_queued_requests == 0
            || self.max_queued_body_bytes == 0
            || self.queue_timeout_ms == 0
            || self.max_tenants == 0
            || self.max_queued_requests_per_tenant == 0
            || self.max_queued_body_bytes_per_tenant == 0
        {
            return Err("weighted queue limits and timeout must be positive".into());
        }
        if let Some(backend) = &self.backend {
            backend.validate()?;
        }
        if Instant::now()
            .checked_add(Duration::from_millis(self.queue_timeout_ms))
            .is_none()
        {
            return Err("weighted queue timeout exceeds supported duration".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueError {
    Full,
    Timeout,
    Closed,
    InvalidWeight,
    InvalidTenant,
}
impl fmt::Display for QueueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Full => "weighted queue is full",
            Self::Timeout => "weighted queue wait timed out",
            Self::Closed => "weighted queue is closed",
            Self::InvalidTenant => "tenant_id must contain 1 to 128 visible ASCII bytes",
            Self::InvalidWeight => "request weight must be between 1 and 100",
        })
    }
}
impl std::error::Error for QueueError {}

pub enum QueueReadiness {
    Ready,
    Blocked,
    Pending,
}

type ReadyCheck = dyn Fn() -> QueueReadiness + Send + Sync;
type Key = (u128, u128);
type Delivery = (
    oneshot::Sender<Result<QueuePermit, QueueError>>,
    Result<QueuePermit, QueueError>,
);
struct Waiter {
    bytes: usize,
    deadline: Instant,
    sender: oneshot::Sender<Result<QueuePermit, QueueError>>,
    ready: Option<Arc<ReadyCheck>>,
}
struct Tenant {
    waiting: VecDeque<(u128, Waiter)>,
    bytes: usize,
    weight: u8,
    key: Key,
}
#[derive(Default)]
struct State {
    closed: bool,
    inflight: usize,
    bytes: usize,
    progress: u128,
    sequence: u128,
    waiting: BTreeMap<Key, Waiter>,
    tenants: BTreeMap<String, Tenant>,
    eligible: BTreeMap<Key, String>,
    queued: usize,
}
pub struct WeightedQueue {
    config: WeightedQueueConfig,
    state: Mutex<State>,
}
pub struct QueuePermit {
    queue: Option<Arc<WeightedQueue>>,
}
struct Ticket {
    queue: Arc<WeightedQueue>,
    key: Key,
    tenant: Option<String>,
}

impl WeightedQueue {
    pub fn mode(&self) -> QueueMode {
        self.config.mode
    }

    pub fn new(config: WeightedQueueConfig) -> Result<Arc<Self>, String> {
        config.validate()?;
        Ok(Arc::new(Self {
            config,
            state: Mutex::new(State::default()),
        }))
    }

    pub async fn acquire(
        self: &Arc<Self>,
        weight: u8,
        body_bytes: usize,
        deadline: Instant,
    ) -> Result<QueuePermit, QueueError> {
        self.acquire_for(None, weight, body_bytes, deadline).await
    }

    pub async fn acquire_for(
        self: &Arc<Self>,
        tenant: Option<&str>,
        weight: u8,
        body_bytes: usize,
        deadline: Instant,
    ) -> Result<QueuePermit, QueueError> {
        self.acquire_for_when(tenant, weight, body_bytes, deadline, None)
            .await
    }

    pub async fn acquire_for_when(
        self: &Arc<Self>,
        tenant: Option<&str>,
        weight: u8,
        body_bytes: usize,
        deadline: Instant,
        ready: Option<Arc<ReadyCheck>>,
    ) -> Result<QueuePermit, QueueError> {
        let tenant = if self.config.mode == QueueMode::Tenant {
            Some(
                tenant
                    .filter(|id| {
                        !id.is_empty()
                            && id.len() <= 128
                            && id.bytes().all(|b| b.is_ascii_graphic())
                    })
                    .ok_or(QueueError::InvalidTenant)?,
            )
        } else {
            None
        };
        if !(1..=100).contains(&weight) {
            return Err(QueueError::InvalidWeight);
        }
        let now = Instant::now();
        let deadline = deadline.min(
            now.checked_add(Duration::from_millis(self.config.queue_timeout_ms))
                .ok_or(QueueError::Timeout)?,
        );
        let (receiver, ticket, deliveries) = {
            let mut state = self.state.lock().unwrap();
            if state.closed {
                return Err(QueueError::Closed);
            }
            if deadline <= Instant::now() {
                return Err(QueueError::Timeout);
            }
            if self.config.mode == QueueMode::Off {
                return Ok(QueuePermit { queue: None });
            }
            let finish = state
                .progress
                .checked_add(1_000_000u128.div_ceil(u128::from(weight)))
                .ok_or(QueueError::Closed)?;
            if ready.is_none()
                && state.waiting.is_empty()
                && state.eligible.is_empty()
                && state.inflight < self.config.max_inflight
            {
                state.inflight += 1;
                state.progress = finish;
                return Ok(QueuePermit {
                    queue: Some(self.clone()),
                });
            }
            let bytes = state
                .bytes
                .checked_add(body_bytes)
                .ok_or(QueueError::Full)?;
            if state.waiting.len() + state.queued >= self.config.max_queued_requests
                || bytes > self.config.max_queued_body_bytes
            {
                return Err(QueueError::Full);
            }
            let sequence = state.sequence.checked_add(1).ok_or(QueueError::Closed)?;
            state.sequence = sequence;
            let key = (finish, sequence);
            let (sender, receiver) = oneshot::channel();
            let waiter = Waiter {
                bytes: body_bytes,
                deadline,
                sender,
                ready,
            };
            if let Some(id) = tenant {
                if let Some(entry) = state.tenants.get_mut(id) {
                    if entry.waiting.len() >= self.config.max_queued_requests_per_tenant
                        || entry
                            .bytes
                            .checked_add(body_bytes)
                            .is_none_or(|n| n > self.config.max_queued_body_bytes_per_tenant)
                    {
                        return Err(QueueError::Full);
                    }
                    entry.bytes += body_bytes;
                    entry.weight = weight;
                    entry.waiting.push_back((sequence, waiter));
                } else {
                    if state.tenants.len() >= self.config.max_tenants
                        || body_bytes > self.config.max_queued_body_bytes_per_tenant
                    {
                        return Err(QueueError::Full);
                    }
                    state.eligible.insert(key, id.to_owned());
                    state.tenants.insert(
                        id.to_owned(),
                        Tenant {
                            waiting: VecDeque::from([(sequence, waiter)]),
                            bytes: body_bytes,
                            weight,
                            key,
                        },
                    );
                }
                state.queued += 1;
            } else {
                state.waiting.insert(key, waiter);
            }
            state.bytes = bytes;
            (
                receiver,
                Ticket {
                    queue: self.clone(),
                    key,
                    tenant: tenant.map(str::to_owned),
                },
                self.pump(&mut state),
            )
        };
        Self::deliver(deliveries);
        let result = tokio::select! {
            biased;
            result = receiver => result.unwrap_or(Err(QueueError::Closed)),
            _ = tokio::time::sleep_until(deadline) => Err(QueueError::Timeout),
        };
        drop(ticket);
        result
    }

    // Claim capacity under the lock; deliver permits only after releasing it.
    fn pump(self: &Arc<Self>, state: &mut State) -> Vec<Delivery> {
        let mut deliveries = Vec::new();
        while !state.closed && state.inflight < self.config.max_inflight {
            let now = Instant::now();
            // A successful callback reserves capacity, so the selected waiter must be granted.
            let available = |waiter: &Waiter| {
                if waiter.sender.is_closed() {
                    Some(Ok(Some(QueueError::Closed)))
                } else if waiter.deadline <= now {
                    Some(Ok(Some(QueueError::Timeout)))
                } else {
                    match waiter
                        .ready
                        .as_ref()
                        .map_or(QueueReadiness::Ready, |ready| ready())
                    {
                        QueueReadiness::Ready => Some(Ok(None)),
                        QueueReadiness::Blocked => None,
                        // Selection is still running for the next eligible request.
                        // Preserve its turn without claiming capacity or virtual time.
                        QueueReadiness::Pending => Some(Err(())),
                    }
                }
            };
            let (finish, waiter, error) = if self.config.mode == QueueMode::Tenant {
                let Some((key, id, error)) = state.eligible.iter().find_map(|(key, id)| {
                    available(&state.tenants[id].waiting.front().unwrap().1)
                        .map(|error| (*key, id.clone(), error))
                }) else {
                    break;
                };
                let Ok(error) = error else {
                    break;
                };
                state.eligible.remove(&key);
                let entry = state.tenants.get_mut(&id).unwrap();
                let (_, waiter) = entry.waiting.pop_front().unwrap();
                entry.bytes -= waiter.bytes;
                state.queued -= 1;
                if let Some((sequence, _)) = entry.waiting.front() {
                    // Keep backlogged work on its tenant's finish sequence. Rebasing to
                    // global progress would erase its share after a blocked dispatch.
                    let next = if error.is_some() {
                        key.0
                    } else {
                        key.0
                            .saturating_add(1_000_000u128.div_ceil(u128::from(entry.weight)))
                    };
                    entry.key = (next, *sequence);
                    state.eligible.insert(entry.key, id);
                } else {
                    state.tenants.remove(&id);
                }
                (key.0, waiter, error)
            } else {
                let Some((key, error)) = state
                    .waiting
                    .iter()
                    .find_map(|(key, waiter)| available(waiter).map(|error| (*key, error)))
                else {
                    break;
                };
                let Ok(error) = error else {
                    break;
                };
                let waiter = state.waiting.remove(&key).unwrap();
                (key.0, waiter, error)
            };
            state.bytes -= waiter.bytes;
            if let Some(error) = error {
                deliveries.push((waiter.sender, Err(error)));
                continue;
            }
            state.progress = state.progress.max(finish);
            state.inflight += 1;
            deliveries.push((
                waiter.sender,
                Ok(QueuePermit {
                    queue: Some(self.clone()),
                }),
            ));
        }
        deliveries
    }

    fn deliver(mut deliveries: Vec<Delivery>) {
        while let Some((sender, result)) = deliveries.pop() {
            if let Err(Ok(mut permit)) = sender.send(result) {
                // Disarm before releasing so cancelled deliveries do not recurse.
                let queue = permit.queue.take().unwrap();
                deliveries.extend(queue.release());
            }
        }
    }

    fn release(self: &Arc<Self>) -> Vec<Delivery> {
        let mut state = self.state.lock().unwrap();
        state.inflight -= 1;
        self.pump(&mut state)
    }

    pub fn refresh_dispatch(self: &Arc<Self>) {
        let deliveries = {
            let mut state = self.state.lock().unwrap();
            self.pump(&mut state)
        };
        Self::deliver(deliveries);
    }

    pub fn is_closed(&self) -> bool {
        self.state.lock().unwrap().closed
    }

    pub fn close(&self) {
        let waiting = {
            let mut state = self.state.lock().unwrap();
            state.closed = true;
            state.bytes = 0;
            state.eligible.clear();
            state.queued = 0;
            let mut waiting: Vec<_> = std::mem::take(&mut state.waiting).into_values().collect();
            for (_, tenant) in std::mem::take(&mut state.tenants) {
                waiting.extend(tenant.waiting.into_iter().map(|(_, waiter)| waiter));
            }
            waiting
        };
        for waiter in waiting {
            let _ = waiter.sender.send(Err(QueueError::Closed));
        }
    }
}
impl Drop for Ticket {
    fn drop(&mut self) {
        let mut state = self.queue.state.lock().unwrap();
        if let Some(id) = &self.tenant {
            if let Some(entry) = state.tenants.get_mut(id) {
                if let Some(index) = entry.waiting.iter().position(|(seq, _)| *seq == self.key.1) {
                    let (_, waiter) = entry.waiting.remove(index).unwrap();
                    entry.bytes -= waiter.bytes;
                    let old_key = entry.key;
                    let next_key = entry.waiting.front().map(|(seq, _)| (old_key.0, *seq));
                    if let Some(key) = next_key {
                        entry.key = key;
                    }
                    state.bytes -= waiter.bytes;
                    state.queued -= 1;
                    if index == 0 {
                        state.eligible.remove(&old_key);
                        if let Some(key) = next_key {
                            state.eligible.insert(key, id.clone());
                        }
                    }
                    if next_key.is_none() {
                        state.tenants.remove(id);
                    }
                }
            }
        } else if let Some(waiter) = state.waiting.remove(&self.key) {
            state.bytes -= waiter.bytes;
        }
        let deliveries = self.queue.pump(&mut state);
        drop(state);
        WeightedQueue::deliver(deliveries);
    }
}
impl Drop for QueuePermit {
    fn drop(&mut self) {
        if let Some(queue) = self.queue.take() {
            WeightedQueue::deliver(queue.release());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::poll;

    fn queue(capacity: usize) -> Arc<WeightedQueue> {
        WeightedQueue::new(WeightedQueueConfig {
            max_inflight: capacity,
            max_queued_requests: 16,
            max_queued_body_bytes: 16,
            queue_timeout_ms: 30_000,
            ..Default::default()
        })
        .unwrap()
    }
    fn deadline() -> Instant {
        Instant::now() + Duration::from_secs(60)
    }

    #[test]
    fn configuration_defaults_and_validation() {
        let config: WeightedQueueConfig = serde_json::from_str(r#"{"max_inflight":2}"#).unwrap();
        assert_eq!(config.mode, QueueMode::Request);
        assert_eq!(config.max_tenants, 1024);
        assert_eq!(config.max_queued_requests_per_tenant, 128);
        assert_eq!(config.max_queued_body_bytes_per_tenant, 8 * 1024 * 1024);
        assert_eq!(config.max_queued_requests, 1024);
        assert_eq!(config.max_queued_body_bytes, 67_108_864);
        assert_eq!(config.queue_timeout_ms, 30_000);
        assert!(config.validate().is_ok());
        assert!(
            serde_json::from_str::<WeightedQueueConfig>(r#"{"max_inflight":2,"unknown":1}"#)
                .is_err()
        );
        assert!(serde_json::from_str::<WeightedQueueConfig>("{}").is_err());
        assert!(WeightedQueueConfig {
            max_inflight: 0,
            ..config
        }
        .validate()
        .is_err());
    }

    #[tokio::test]
    async fn weighted_order_and_new_arrivals_use_current_progress() {
        let q = queue(1);
        let held = q.acquire(1, 1, deadline()).await.unwrap();
        let mut low = Box::pin(q.acquire(1, 1, deadline()));
        let mut middle = Box::pin(q.acquire(2, 1, deadline()));
        let mut high = Box::pin(q.acquire(4, 1, deadline()));
        assert!(poll!(&mut low).is_pending());
        assert!(poll!(&mut middle).is_pending());
        assert!(poll!(&mut high).is_pending());
        drop(held);
        let high = high.await.unwrap();
        assert!(poll!(&mut middle).is_pending());
        let mut newcomer = Box::pin(q.acquire(100, 1, deadline()));
        assert!(poll!(&mut newcomer).is_pending());
        drop(high);
        let newcomer = newcomer.await.unwrap();
        drop(newcomer);
        let mut held = middle.await.unwrap();
        // Repeated high-weight arrivals eventually finish behind the old request.
        for _ in 0..100 {
            let mut next = Box::pin(q.acquire(100, 1, deadline()));
            assert!(poll!(&mut next).is_pending());
            drop(held);
            if let std::task::Poll::Ready(permit) = poll!(&mut low) {
                drop(permit.unwrap());
                drop(next.await.unwrap());
                return;
            }
            held = next.await.unwrap();
        }
        panic!("old request did not receive a permit");
    }

    #[tokio::test]
    async fn equal_weights_are_fifo_and_cancellation_reclaims_budget() {
        let q = queue(1);
        let held = q.acquire(1, 1, deadline()).await.unwrap();
        let mut first = Box::pin(q.acquire(2, 10, deadline()));
        let mut second = Box::pin(q.acquire(2, 6, deadline()));
        assert!(poll!(&mut first).is_pending());
        assert!(poll!(&mut second).is_pending());
        assert!(matches!(
            q.acquire(1, 1, deadline()).await,
            Err(QueueError::Full)
        ));
        drop(held);
        let first = first.await.unwrap();
        assert!(poll!(&mut second).is_pending());
        drop(second);
        assert_eq!(q.state.lock().unwrap().bytes, 0);
        drop(first);
        assert_eq!(q.state.lock().unwrap().inflight, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn timeout_close_and_invalid_weight() {
        let q = queue(1);
        assert!(matches!(
            q.acquire(0, 1, deadline()).await,
            Err(QueueError::InvalidWeight)
        ));
        let held = q.acquire(1, 1, deadline()).await.unwrap();
        assert!(matches!(
            q.acquire(1, 1, deadline()).await,
            Err(QueueError::Timeout)
        ));
        assert_eq!(q.state.lock().unwrap().bytes, 0);
        let mut waiter = Box::pin(q.acquire(1, 1, deadline()));
        assert!(poll!(&mut waiter).is_pending());
        q.close();
        assert!(matches!(waiter.await, Err(QueueError::Closed)));
        assert!(matches!(
            q.acquire(1, 1, deadline()).await,
            Err(QueueError::Closed)
        ));
        drop(held);
        assert_eq!(q.state.lock().unwrap().inflight, 0);
    }

    #[tokio::test]
    async fn cancelled_delivery_releases_claimed_capacity() {
        let q = queue(1);
        let mut held = q.acquire(1, 1, deadline()).await.unwrap();
        let mut waiter = Box::pin(q.acquire(1, 1, deadline()));
        assert!(poll!(&mut waiter).is_pending());
        // Reproduce cancellation between claiming capacity and sending the permit.
        let deliveries = {
            let mut state = q.state.lock().unwrap();
            state.inflight -= 1;
            q.pump(&mut state)
        };
        held.queue.take();
        drop(held);
        drop(waiter);
        WeightedQueue::deliver(deliveries);
        assert_eq!(q.state.lock().unwrap().inflight, 0);
        let permit = q.acquire(1, 1, deadline()).await.unwrap();
        drop(permit);
    }

    #[tokio::test(start_paused = true)]
    async fn request_limit_and_expired_waiter_cannot_claim_capacity() {
        let q = WeightedQueue::new(WeightedQueueConfig {
            max_inflight: 1,
            max_queued_requests: 1,
            max_queued_body_bytes: 16,
            queue_timeout_ms: 30_000,
            ..Default::default()
        })
        .unwrap();
        let held = q.acquire(1, 1, deadline()).await.unwrap();
        let mut waiter = Box::pin(q.acquire(1, 1, Instant::now() + Duration::from_secs(1)));
        assert!(poll!(&mut waiter).is_pending());
        assert!(matches!(
            q.acquire(1, 0, deadline()).await,
            Err(QueueError::Full)
        ));
        tokio::time::advance(Duration::from_secs(2)).await;
        drop(held);
        assert!(matches!(waiter.await, Err(QueueError::Timeout)));
        assert_eq!(q.state.lock().unwrap().inflight, 0);
        assert_eq!(q.state.lock().unwrap().bytes, 0);
    }

    #[tokio::test]
    async fn close_after_claim_preserves_existing_grant() {
        let q = queue(1);
        let mut held = q.acquire(1, 1, deadline()).await.unwrap();
        let mut waiter = Box::pin(q.acquire(1, 1, deadline()));
        assert!(poll!(&mut waiter).is_pending());
        let deliveries = q.release();
        held.queue.take();
        q.close();
        WeightedQueue::deliver(deliveries);
        drop(waiter.await.unwrap());
        assert_eq!(q.state.lock().unwrap().inflight, 0);
    }

    #[tokio::test]
    async fn concurrent_capacity_never_overshoots() {
        let q = queue(3);
        let mut tasks = Vec::new();
        for _ in 0..16 {
            let q = q.clone();
            tasks.push(tokio::spawn(async move {
                let permit = q.acquire(1, 1, deadline()).await.unwrap();
                assert!(q.state.lock().unwrap().inflight <= 3);
                tokio::task::yield_now().await;
                drop(permit);
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
        assert_eq!(q.state.lock().unwrap().inflight, 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn public_acquire_cancellation_preserves_all_capacity() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let q = WeightedQueue::new(WeightedQueueConfig {
            max_inflight: 4,
            max_queued_requests: 64,
            max_queued_body_bytes: 64,
            queue_timeout_ms: 30_000,
            ..Default::default()
        })
        .unwrap();
        let active = Arc::new(AtomicUsize::new(0));
        let mut held = Vec::new();
        for _ in 0..4 {
            held.push(q.acquire(1, 0, deadline()).await.unwrap());
        }
        let mut waiters = Vec::new();
        for weight in 1..=48 {
            let queue = q.clone();
            let active = active.clone();
            let mut waiter = Box::pin(async move {
                let permit = queue.acquire(weight, 1, deadline()).await.unwrap();
                assert!(active.fetch_add(1, Ordering::SeqCst) < 4);
                tokio::task::yield_now().await;
                active.fetch_sub(1, Ordering::SeqCst);
                drop(permit);
            });
            assert!(poll!(&mut waiter).is_pending());
            waiters.push(waiter);
        }
        let mut tasks = Vec::new();
        for (index, waiter) in waiters.into_iter().enumerate() {
            if index % 2 == 0 {
                drop(waiter);
            } else {
                tasks.push(tokio::spawn(waiter));
            }
        }
        drop(held);
        for task in tasks {
            task.await.unwrap();
        }
        assert_eq!(active.load(Ordering::SeqCst), 0);
        let mut recovered = Vec::new();
        for _ in 0..4 {
            recovered.push(
                tokio::time::timeout(Duration::from_secs(5), q.acquire(1, 0, deadline()))
                    .await
                    .unwrap()
                    .unwrap(),
            );
        }
        let mut fifth = Box::pin(q.acquire(1, 0, deadline()));
        assert!(poll!(&mut fifth).is_pending());
        drop(fifth);
        drop(recovered);
    }

    fn tenant_queue() -> Arc<WeightedQueue> {
        WeightedQueue::new(WeightedQueueConfig {
            mode: QueueMode::Tenant,
            max_inflight: 1,
            ..Default::default()
        })
        .unwrap()
    }

    #[tokio::test]
    async fn tenant_backlog_does_not_multiply_share() {
        let q = tenant_queue();
        let held = q.acquire_for(Some("held"), 1, 0, deadline()).await.unwrap();
        let mut backlog = Vec::new();
        for _ in 0..100 {
            let mut waiter = Box::pin(q.acquire_for(Some("A"), 1, 1, deadline()));
            assert!(poll!(&mut waiter).is_pending());
            backlog.push(waiter);
        }
        let mut b = Box::pin(q.acquire_for(Some("B"), 1, 1, deadline()));
        assert!(poll!(&mut b).is_pending());
        drop(held);
        let a = backlog.remove(0).await.unwrap();
        assert!(poll!(&mut b).is_pending());
        drop(a);
        let b = b.await.unwrap();
        assert!(poll!(&mut backlog[0]).is_pending());
        drop(backlog);
        drop(b);
        assert!(q.state.lock().unwrap().tenants.is_empty());
    }

    #[tokio::test]
    async fn active_tenants_receive_four_to_one_service() {
        let q = tenant_queue();
        let held = q.acquire_for(Some("held"), 1, 0, deadline()).await.unwrap();
        let mut a = VecDeque::new();
        let mut b = VecDeque::new();
        for _ in 0..120 {
            let mut waiter = Box::pin(q.acquire_for(Some("A"), 4, 0, deadline()));
            assert!(poll!(&mut waiter).is_pending());
            a.push_back(waiter);
            let mut waiter = Box::pin(q.acquire_for(Some("B"), 1, 0, deadline()));
            assert!(poll!(&mut waiter).is_pending());
            b.push_back(waiter);
        }
        drop(held);
        let mut served = [0usize; 2];
        for _ in 0..100 {
            let permit = if let std::task::Poll::Ready(result) = poll!(a.front_mut().unwrap()) {
                a.pop_front();
                served[0] += 1;
                result.unwrap()
            } else if let std::task::Poll::Ready(result) = poll!(b.front_mut().unwrap()) {
                b.pop_front();
                served[1] += 1;
                result.unwrap()
            } else {
                panic!("no tenant received the free slot");
            };
            drop(permit);
        }
        assert_eq!(served, [80, 20]);
        drop(a);
        drop(b);
        assert_eq!(q.state.lock().unwrap().bytes, 0);
    }

    #[tokio::test]
    async fn tenant_fifo_survives_weight_changes_and_head_cancellation() {
        let q = tenant_queue();
        let held = q.acquire_for(Some("held"), 1, 0, deadline()).await.unwrap();
        let mut cancelled = Box::pin(q.acquire_for(Some("same"), 1, 1, deadline()));
        let mut first = Box::pin(q.acquire_for(Some("same"), 100, 2, deadline()));
        let mut second = Box::pin(q.acquire_for(Some("same"), 2, 3, deadline()));
        assert!(poll!(&mut cancelled).is_pending());
        assert!(poll!(&mut first).is_pending());
        assert!(poll!(&mut second).is_pending());
        assert_eq!(q.state.lock().unwrap().tenants.len(), 1);
        drop(cancelled);
        drop(held);
        let first = first.await.unwrap();
        assert!(poll!(&mut second).is_pending());
        drop(first);
        drop(second.await.unwrap());
        let state = q.state.lock().unwrap();
        assert_eq!(state.bytes, 0);
        assert_eq!(state.queued, 0);
        assert!(state.tenants.is_empty());
        assert!(state.eligible.is_empty());
    }

    #[tokio::test]
    async fn idle_tenant_reactivation_uses_current_virtual_time() {
        let q = tenant_queue();
        drop(
            q.acquire_for(Some("idle"), 100, 0, deadline())
                .await
                .unwrap(),
        );
        for _ in 0..10 {
            drop(q.acquire_for(Some("busy"), 1, 0, deadline()).await.unwrap());
        }
        let held = q.acquire_for(Some("held"), 1, 0, deadline()).await.unwrap();
        let mut busy = Box::pin(q.acquire_for(Some("busy"), 1, 0, deadline()));
        let mut idle = Box::pin(q.acquire_for(Some("idle"), 1, 0, deadline()));
        assert!(poll!(&mut busy).is_pending());
        assert!(poll!(&mut idle).is_pending());
        drop(held);
        let busy = busy.await.unwrap();
        assert!(poll!(&mut idle).is_pending());
        drop(busy);
        drop(idle.await.unwrap());
    }

    #[tokio::test]
    async fn tenant_quotas_reclaim_on_last_cancellation_and_close() {
        let q = WeightedQueue::new(WeightedQueueConfig {
            mode: QueueMode::Tenant,
            max_tenants: 2,
            max_queued_requests_per_tenant: 1,
            max_queued_body_bytes_per_tenant: 2,
            ..Default::default()
        })
        .unwrap();
        let held = q.acquire_for(Some("held"), 1, 0, deadline()).await.unwrap();
        let mut a = Box::pin(q.acquire_for(Some("A"), 1, 2, deadline()));
        assert!(poll!(&mut a).is_pending());
        assert!(matches!(
            q.acquire_for(Some("A"), 1, 0, deadline()).await,
            Err(QueueError::Full)
        ));
        let mut b = Box::pin(q.acquire_for(Some("B"), 1, 1, deadline()));
        assert!(poll!(&mut b).is_pending());
        assert!(matches!(
            q.acquire_for(Some("C"), 1, 0, deadline()).await,
            Err(QueueError::Full)
        ));
        drop(a);
        let mut c = Box::pin(q.acquire_for(Some("C"), 1, 2, deadline()));
        assert!(poll!(&mut c).is_pending());
        q.close();
        drop(held);
        assert!(matches!(b.await, Err(QueueError::Closed)));
        assert!(matches!(c.await, Err(QueueError::Closed)));
        let state = q.state.lock().unwrap();
        assert_eq!(state.bytes, 0);
        assert_eq!(state.queued, 0);
        assert!(state.tenants.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn tenant_timeout_and_capacity_restore_reclaim_all_budgets() {
        let q = tenant_queue();
        let held = q.acquire_for(Some("held"), 1, 0, deadline()).await.unwrap();
        let mut expired =
            Box::pin(q.acquire_for(Some("A"), 1, 1, Instant::now() + Duration::from_secs(1)));
        let mut valid = Box::pin(q.acquire_for(Some("A"), 1, 2, deadline()));
        assert!(poll!(&mut expired).is_pending());
        assert!(poll!(&mut valid).is_pending());
        tokio::time::advance(Duration::from_secs(2)).await;
        drop(held);
        assert!(matches!(expired.await, Err(QueueError::Timeout)));
        drop(valid.await.unwrap());
        let state = q.state.lock().unwrap();
        assert_eq!(state.inflight, 0);
        assert_eq!(state.bytes, 0);
        assert!(state.tenants.is_empty());
    }

    #[tokio::test]
    async fn tenant_identity_is_validated_and_off_bypasses_capacity() {
        let q = tenant_queue();
        for id in [
            None,
            Some(""),
            Some("has space"),
            Some("非ASCII"),
            Some("line\n"),
        ] {
            assert!(matches!(
                q.acquire_for(id, 1, 0, deadline()).await,
                Err(QueueError::InvalidTenant)
            ));
        }
        let long = "a".repeat(129);
        assert!(matches!(
            q.acquire_for(Some(&long), 1, 0, deadline()).await,
            Err(QueueError::InvalidTenant)
        ));
        let q = WeightedQueue::new(WeightedQueueConfig {
            mode: QueueMode::Off,
            ..Default::default()
        })
        .unwrap();
        let a = q.acquire(1, usize::MAX, deadline()).await.unwrap();
        let b = q.acquire(1, usize::MAX, deadline()).await.unwrap();
        assert_eq!(q.state.lock().unwrap().inflight, 0);
        drop((a, b));
    }

    #[tokio::test]
    async fn pending_selection_preserves_turn_ahead_of_ready_waiters() {
        use std::sync::atomic::{AtomicBool, Ordering};
        for mode in [QueueMode::Tenant, QueueMode::Request] {
            let q = WeightedQueue::new(WeightedQueueConfig {
                mode,
                ..Default::default()
            })
            .unwrap();
            let selected = Arc::new(AtomicBool::new(false));
            let pending: Arc<ReadyCheck> = {
                let selected = selected.clone();
                Arc::new(move || {
                    if selected.load(Ordering::SeqCst) {
                        QueueReadiness::Ready
                    } else {
                        QueueReadiness::Pending
                    }
                })
            };
            let mut high =
                Box::pin(q.acquire_for_when(Some("high"), 4, 0, deadline(), Some(pending)));
            assert!(poll!(&mut high).is_pending());
            let mut low = Box::pin(q.acquire_for_when(
                Some("low"),
                1,
                0,
                deadline(),
                Some(Arc::new(|| QueueReadiness::Ready)),
            ));
            assert!(poll!(&mut low).is_pending());
            q.refresh_dispatch();
            assert!(poll!(&mut low).is_pending());
            assert_eq!(q.state.lock().unwrap().progress, 0);
            assert_eq!(q.state.lock().unwrap().inflight, 0);
            selected.store(true, Ordering::SeqCst);
            q.refresh_dispatch();
            let high = high.await.unwrap();
            assert!(poll!(&mut low).is_pending());
            assert_eq!(q.state.lock().unwrap().progress, 250_000);
            drop(high);
            drop(low.await.unwrap());
            assert_eq!(q.state.lock().unwrap().inflight, 0);
        }
    }

    #[tokio::test]
    async fn backend_blocked_requests_preserve_virtual_time_and_weight_order() {
        use std::sync::atomic::{AtomicBool, Ordering};
        for mode in [QueueMode::Tenant, QueueMode::Request] {
            let q = WeightedQueue::new(WeightedQueueConfig {
                mode,
                ..Default::default()
            })
            .unwrap();
            let ready = Arc::new(AtomicBool::new(false));
            let check: Arc<ReadyCheck> = {
                let ready = ready.clone();
                Arc::new(move || {
                    if ready.load(Ordering::SeqCst) {
                        QueueReadiness::Ready
                    } else {
                        QueueReadiness::Blocked
                    }
                })
            };
            let mut low =
                Box::pin(q.acquire_for_when(Some("low"), 1, 1, deadline(), Some(check.clone())));
            assert!(poll!(&mut low).is_pending());
            assert_eq!(q.state.lock().unwrap().progress, 0);
            let mut high =
                Box::pin(q.acquire_for_when(Some("high"), 4, 1, deadline(), Some(check)));
            assert!(poll!(&mut high).is_pending());
            assert_eq!(q.state.lock().unwrap().progress, 0);
            ready.store(true, Ordering::SeqCst);
            q.refresh_dispatch();
            let high = high.await.unwrap();
            assert!(poll!(&mut low).is_pending());
            assert_eq!(q.state.lock().unwrap().progress, 250_000);
            drop(high);
            drop(low.await.unwrap());
        }
    }

    #[tokio::test]
    async fn backend_blocked_tenant_head_allows_other_tenants_but_preserves_fifo() {
        let q = tenant_queue();
        let mut blocked = Box::pin(q.acquire_for_when(
            Some("A"),
            100,
            1,
            deadline(),
            Some(Arc::new(|| QueueReadiness::Blocked)),
        ));
        let mut behind = Box::pin(q.acquire_for(Some("A"), 100, 1, deadline()));
        assert!(poll!(&mut blocked).is_pending());
        assert!(poll!(&mut behind).is_pending());
        let b = q.acquire_for(Some("B"), 1, 1, deadline()).await.unwrap();
        assert!(poll!(&mut behind).is_pending());
        drop(b);
        assert!(poll!(&mut behind).is_pending());
        drop(blocked);
        drop(behind.await.unwrap());
        assert_eq!(q.state.lock().unwrap().queued, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn backend_expired_cancelled_and_rejected_waiters_never_reserve() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let q = WeightedQueue::new(WeightedQueueConfig {
            mode: QueueMode::Tenant,
            max_queued_requests_per_tenant: 1,
            ..Default::default()
        })
        .unwrap();
        let held = q.acquire_for(Some("held"), 1, 0, deadline()).await.unwrap();
        let initial_progress = q.state.lock().unwrap().progress;
        let reservations = Arc::new(AtomicUsize::new(0));
        let reserve: Arc<ReadyCheck> = {
            let reservations = reservations.clone();
            Arc::new(move || {
                reservations.fetch_add(1, Ordering::SeqCst);
                QueueReadiness::Ready
            })
        };
        let mut expired = Box::pin(q.acquire_for_when(
            Some("A"),
            1,
            1,
            Instant::now() + Duration::from_secs(1),
            Some(reserve.clone()),
        ));
        let mut cancelled =
            Box::pin(q.acquire_for_when(Some("B"), 1, 1, deadline(), Some(reserve.clone())));
        assert!(poll!(&mut expired).is_pending());
        assert!(poll!(&mut cancelled).is_pending());
        assert!(matches!(
            q.acquire_for_when(Some("A"), 1, 1, deadline(), Some(reserve))
                .await,
            Err(QueueError::Full)
        ));
        drop(cancelled);
        tokio::time::advance(Duration::from_secs(2)).await;
        drop(held);
        assert!(matches!(expired.await, Err(QueueError::Timeout)));
        assert_eq!(reservations.load(Ordering::SeqCst), 0);
        assert_eq!(q.state.lock().unwrap().progress, initial_progress);
        assert_eq!(q.state.lock().unwrap().bytes, 0);
        q.close();
        assert!(q.is_closed());
    }
}
