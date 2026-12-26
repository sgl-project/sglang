//! Bounded replay for opted-in Decode calls. The producer owns the core call;
//! a subscription only advances a fenced cursor over published frames.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::StreamExt;
use prost::Message;
use sglang_api_types::api::v1 as api;
use sglang_api_types::api::v1::generate_stream_item::Item;
use tokio::sync::{Notify, watch};
use tonic::Status;
use uuid::Uuid;

use super::service::ResponseStream;

const ERROR_BYTES: usize = 256;

#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub executions: usize,
    pub frames_per_execution: usize,
    pub bytes_per_execution: usize,
    pub total_bytes: usize,
    pub disconnect_lease: Duration,
    pub terminal_retention: Duration,
    pub execution_timeout: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            executions: 32,
            frames_per_execution: 4096,
            bytes_per_execution: 4 * 1024 * 1024,
            total_bytes: 64 * 1024 * 1024,
            disconnect_lease: Duration::from_secs(30),
            terminal_retention: Duration::from_secs(30),
            execution_timeout: Duration::from_secs(600),
        }
    }
}

impl Limits {
    pub(crate) fn from_env() -> Result<Option<Self>, String> {
        if !crate::utils::environ::env_bool("SGLANG_GRPC_DECODE_RESUME", false) {
            return Ok(None);
        }
        let defaults = Self::default();
        let seconds = |name, value: Duration| {
            limit(name, value.as_secs() as usize, 1, 86_400)
                .map(|seconds| Duration::from_secs(seconds as u64))
        };
        let limits = Self {
            executions: limit(
                "SGLANG_GRPC_RESUME_MAX_EXECUTIONS",
                defaults.executions,
                1,
                4096,
            )?,
            frames_per_execution: limit(
                "SGLANG_GRPC_RESUME_MAX_FRAMES",
                defaults.frames_per_execution,
                2,
                65_536,
            )?,
            bytes_per_execution: limit(
                "SGLANG_GRPC_RESUME_MAX_BYTES",
                defaults.bytes_per_execution,
                ERROR_BYTES + 1,
                1 << 30,
            )?,
            total_bytes: limit(
                "SGLANG_GRPC_RESUME_TOTAL_BYTES",
                defaults.total_bytes,
                ERROR_BYTES + 1,
                1 << 30,
            )?,
            disconnect_lease: seconds("SGLANG_GRPC_RESUME_LEASE_SECS", defaults.disconnect_lease)?,
            terminal_retention: seconds(
                "SGLANG_GRPC_RESUME_TERMINAL_SECS",
                defaults.terminal_retention,
            )?,
            execution_timeout: seconds(
                "SGLANG_GRPC_RESUME_EXECUTION_SECS",
                defaults.execution_timeout,
            )?,
        };
        if limits.total_bytes <= limits.executions * ERROR_BYTES {
            return Err(
                "SGLANG_GRPC_RESUME_TOTAL_BYTES must leave room for terminal errors".into(),
            );
        }
        Ok(Some(limits))
    }
}

fn limit(name: &str, default: usize, min: usize, max: usize) -> Result<usize, String> {
    match std::env::var(name) {
        Ok(raw) => raw
            .parse()
            .ok()
            .filter(|value| (min..=max).contains(value))
            .ok_or_else(|| format!("{name} must be an integer in {min}..={max}")),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(format!("{name}: {error}")),
    }
}

pub(crate) struct RetainedGenerations {
    instance_id: String,
    dp_rank: u32,
    pool_id: Uuid,
    limits: Limits,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    executions: HashMap<Uuid, Execution>,
    occupied_slots: usize,
    bytes: usize,
    closed: bool,
}

struct Execution {
    changed: Arc<Notify>,
    stop: watch::Sender<bool>,
    // Zero until admission succeeds and the first subscriber is installed.
    fence: u64,
    acknowledged: u64,
    published: u64,
    offered: u64,
    finished: bool,
    expires_at: Option<Instant>,
    frames: VecDeque<Frame>,
    bytes: usize,
}

struct Frame {
    item: api::GenerateStreamItem,
    bytes: usize,
}

impl Execution {
    fn new() -> Self {
        Self {
            changed: Arc::new(Notify::new()),
            stop: watch::Sender::new(false),
            fence: 0,
            acknowledged: 0,
            published: 0,
            offered: 0,
            finished: false,
            expires_at: None,
            frames: VecDeque::new(),
            bytes: 0,
        }
    }

    fn tombstone(&self) -> bool {
        self.finished && self.acknowledged == self.published
    }

    fn expired(&self, now: Instant) -> bool {
        self.expires_at.is_some_and(|deadline| deadline <= now)
    }

    fn append(&mut self, item: api::GenerateStreamItem, bytes: usize, total_bytes: &mut usize) {
        self.published = item.sequence;
        self.frames.push_back(Frame { item, bytes });
        self.bytes += bytes;
        *total_bytes += bytes;
        self.changed.notify_waiters();
    }

    fn finish(&mut self, retention: Duration) {
        self.finished = true;
        let deadline = Instant::now() + retention;
        self.expires_at = Some(
            self.expires_at
                .map_or(deadline, |existing| existing.min(deadline)),
        );
    }
}

impl State {
    fn remove(&mut self, id: Uuid) {
        if let Some(removed) = self.executions.remove(&id) {
            self.bytes -= removed.bytes;
            if !removed.tombstone() {
                self.occupied_slots -= 1;
            }
            removed.stop.send_replace(true);
            removed.changed.notify_waiters();
        }
    }

    fn remove_if_expired(&mut self, id: Uuid) {
        if self
            .executions
            .get(&id)
            .is_some_and(|e| e.expired(Instant::now()))
        {
            self.remove(id);
        }
    }

    fn reap(&mut self) {
        let now = Instant::now();
        let expired: Vec<_> = self
            .executions
            .iter()
            .filter_map(|(id, execution)| execution.expired(now).then_some(*id))
            .collect();
        for id in expired {
            self.remove(id);
        }
    }
}

impl RetainedGenerations {
    pub(super) fn new(instance_id: String, dp_rank: u32, limits: Limits) -> Self {
        Self {
            instance_id,
            dp_rank,
            pool_id: Uuid::new_v4(),
            limits,
            state: Mutex::default(),
        }
    }

    pub(super) fn capacity(&self, draining: bool) -> api::DecodeReplayCapacity {
        let state = self.state.lock().unwrap();
        let available_slots = if draining || state.closed {
            0
        } else if state.occupied_slots == 0 {
            self.limits.executions
        } else {
            // reserve() reaps expired entries before counting occupied slots.
            // Observe the same budget without cancelling or extending any lease.
            let now = Instant::now();
            let occupied = state
                .executions
                .values()
                .filter(|e| !e.tombstone() && !e.expired(now))
                .count();
            self.limits.executions - occupied
        };
        api::DecodeReplayCapacity {
            pool_id: self.pool_id.to_string(),
            available_slots: available_slots as u32,
        }
    }

    #[cfg(test)]
    pub(crate) fn detached_at(&self, handle: &api::GenerationHandle) -> Option<u64> {
        let id = Uuid::parse_str(&handle.id).unwrap();
        let state = self.state.lock().unwrap();
        let entry = state.executions.get(&id)?;
        entry
            .expires_at
            .filter(|_| !entry.finished)
            .map(|_| entry.published)
    }

    #[cfg(test)]
    pub(crate) fn replay_capacity(&self, handle: &api::GenerationHandle) -> usize {
        let id = Uuid::parse_str(&handle.id).unwrap();
        self.state.lock().unwrap().executions[&id].frames.capacity()
    }

    pub(super) async fn reap_periodically(&self) {
        let mut interval = tokio::time::interval(Duration::from_millis(250));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            self.state.lock().unwrap().reap();
        }
    }

    pub(super) fn close(&self) {
        let mut state = self.state.lock().unwrap();
        state.closed = true;
        for entry in state.executions.drain().map(|(_, entry)| entry) {
            entry.stop.send_replace(true);
            entry.changed.notify_waiters();
        }
        state.bytes = 0;
        state.occupied_slots = 0;
    }

    pub(super) fn reserve(self: &Arc<Self>) -> Result<Reservation, Status> {
        let mut state = self.state.lock().unwrap();
        state.reap();
        if state.closed {
            return Err(Status::unavailable("the Decode listener is stopping"));
        }
        if state.occupied_slots == self.limits.executions {
            return Err(Status::resource_exhausted(
                "resumable generation slots are full",
            ));
        }
        // ACKed terminals small enough for idempotent retries have their own
        // bounded allowance, independent of active admission slots.
        if state.executions.len() >= 2 * self.limits.executions
            && let Some(oldest) = state
                .executions
                .iter()
                .filter(|(_, entry)| entry.tombstone())
                .min_by_key(|(_, entry)| entry.expires_at)
                .map(|(id, _)| *id)
        {
            state.remove(oldest);
        }
        let id = Uuid::new_v4();
        state.executions.insert(id, Execution::new());
        state.occupied_slots += 1;
        Ok(Reservation {
            store: self.clone(),
            id,
            pending: true,
        })
    }

    pub(super) fn resume(
        self: &Arc<Self>,
        request: api::ResumeGenerateRequest,
    ) -> Result<ResponseStream<api::GenerateStreamItem>, Status> {
        let (id, handle) = parse_handle(request.handle.as_ref())?;
        let mut state = self.state.lock().unwrap();
        let entry = self.lookup(&mut state, id, handle)?;
        if request.after_seq != entry.acknowledged {
            let mut status =
                Status::failed_precondition("cursor differs from the confirmed cursor");
            status.metadata_mut().insert(
                "sglang-acknowledged-through",
                entry
                    .acknowledged
                    .to_string()
                    .parse()
                    .expect("decimal u64 metadata"),
            );
            return Err(status);
        }
        let subscription = self.attach(entry, id)?;
        tracing::debug!(
            rank = self.dp_rank,
            fence = subscription.fence,
            sequence = subscription.cursor,
            replay_bytes = state.bytes,
            slots = state.occupied_slots,
            "resumed Decode subscription"
        );
        Ok(subscription.into_stream())
    }

    pub(super) fn ack(&self, request: api::AckGenerationRequest) -> Result<u64, Status> {
        let (id, handle, fence) = parse_lease(request.lease.as_ref())?;
        let mut state = self.state.lock().unwrap();
        let entry = self.lookup(&mut state, id, handle)?;
        check_fence(entry, fence)?;
        let through = request.through_seq;
        if through <= entry.acknowledged {
            return Ok(entry.acknowledged);
        }
        if through > entry.offered {
            return Err(Status::out_of_range(
                "the subscription has not been offered that frame",
            ));
        }
        let before = entry.bytes;
        while entry
            .frames
            .front()
            .is_some_and(|frame| frame.item.sequence <= through)
        {
            entry.bytes -= entry.frames.pop_front().unwrap().bytes;
        }
        entry.acknowledged = through;
        let released = before - entry.bytes;
        let tombstone = entry.tombstone();
        if tombstone {
            entry.frames = VecDeque::new();
            entry.expires_at = Some(Instant::now() + self.limits.terminal_retention);
            state.occupied_slots -= 1;
        }
        state.bytes -= released;
        if tombstone {
            tracing::debug!(
                rank = self.dp_rank,
                fence,
                sequence = through,
                replay_bytes = state.bytes,
                slots = state.occupied_slots,
                "acknowledged retained Decode terminal"
            );
        }
        Ok(through)
    }

    pub(super) fn abort(&self, lease: &api::GenerationLease) -> Result<bool, Status> {
        let (id, handle, fence) = parse_lease(Some(lease))?;
        let mut state = self.state.lock().unwrap();
        let entry = self.lookup(&mut state, id, handle)?;
        check_fence(entry, fence)?;
        if entry.finished {
            return Ok(false);
        }
        self.fail_locked(&mut state, id, 499, "CANCELLED", "generation cancelled");
        Ok(true)
    }

    fn lookup<'a>(
        &self,
        state: &'a mut State,
        id: Uuid,
        handle: &api::GenerationHandle,
    ) -> Result<&'a mut Execution, Status> {
        state.remove_if_expired(id);
        let entry = state
            .executions
            .get_mut(&id)
            .filter(|entry| entry.fence != 0)
            .ok_or_else(missing)?;
        if handle.instance_id != self.instance_id || handle.dp_rank != self.dp_rank {
            return Err(Status::failed_precondition(
                "generation belongs to a different owner",
            ));
        }
        Ok(entry)
    }

    fn attach(self: &Arc<Self>, entry: &mut Execution, id: Uuid) -> Result<Subscription, Status> {
        entry.fence = entry
            .fence
            .checked_add(1)
            .ok_or_else(|| Status::resource_exhausted("subscription fences exhausted"))?;
        entry.offered = entry.acknowledged;
        if !entry.finished {
            entry.expires_at = None;
        }
        entry.changed.notify_waiters();
        Ok(Subscription {
            store: self.clone(),
            id,
            fence: entry.fence,
            cursor: entry.acknowledged,
            changed: entry.changed.clone(),
        })
    }

    fn publish(&self, id: Uuid, mut item: api::GenerateStreamItem) -> bool {
        let mut state = self.state.lock().unwrap();
        state.remove_if_expired(id);
        let State {
            executions, bytes, ..
        } = &mut *state;
        let Some(entry) = executions.get_mut(&id).filter(|entry| !entry.finished) else {
            return false;
        };
        item.sequence = entry.published + 1;
        let len = item.encoded_len();
        if entry.frames.len() >= self.limits.frames_per_execution - 1
            || entry.bytes.saturating_add(len) > self.limits.bytes_per_execution - ERROR_BYTES
            || bytes.saturating_add(len)
                > self.limits.total_bytes - ERROR_BYTES * self.limits.executions
        {
            self.fail_locked(
                &mut state,
                id,
                429,
                "REPLAY_LIMIT",
                "generation replay capacity exhausted",
            );
            return false;
        }
        let terminal = match &item.item {
            Some(Item::Error(_)) => true,
            Some(Item::Frame(frame)) => frame
                .meta_info
                .as_ref()
                .is_some_and(|meta| meta.finish_reason.is_some()),
            _ => {
                self.fail_locked(
                    &mut state,
                    id,
                    500,
                    "RESPONSE_TRUNCATED",
                    "invalid generation stream item",
                );
                return false;
            }
        };
        entry.append(item, len, bytes);
        if terminal {
            entry.finish(self.limits.terminal_retention);
        }
        !terminal
    }

    // Called while holding the registry lock to order a fenced cancellation
    // or limit failure against a concurrently published terminal frame.
    fn fail_locked(&self, state: &mut State, id: Uuid, code: u32, reason: &str, message: &str) {
        state.remove_if_expired(id);
        let Some(entry) = state
            .executions
            .get_mut(&id)
            .filter(|entry| !entry.finished)
        else {
            return;
        };
        let item = api::GenerateStreamItem {
            sequence: entry.published + 1,
            item: Some(Item::Error(api::GenerateStreamError {
                index: None,
                error: Some(api::ErrorBody {
                    message: message.into(),
                    code,
                    r#type: Some(reason.into()),
                    retryable: Some(false),
                }),
            })),
        };
        let bytes = item.encoded_len();
        debug_assert!(bytes <= ERROR_BYTES);
        entry.append(item, bytes, &mut state.bytes);
        entry.finish(self.limits.terminal_retention);
        entry.stop.send_replace(true);
    }
}

fn missing() -> Status {
    Status::not_found("generation handle is unknown or has expired")
}

fn parse_handle(
    handle: Option<&api::GenerationHandle>,
) -> Result<(Uuid, &api::GenerationHandle), Status> {
    let handle = handle.ok_or_else(|| Status::invalid_argument("generation handle is required"))?;
    let id = Uuid::parse_str(&handle.id).map_err(|_| missing())?;
    Ok((id, handle))
}

fn parse_lease(
    lease: Option<&api::GenerationLease>,
) -> Result<(Uuid, &api::GenerationHandle, u64), Status> {
    let lease = lease.ok_or_else(|| Status::invalid_argument("generation lease is required"))?;
    let (id, handle) = parse_handle(lease.handle.as_ref())?;
    Ok((id, handle, lease.fence))
}

fn check_fence(entry: &Execution, fence: u64) -> Result<(), Status> {
    if entry.fence != fence {
        return Err(Status::aborted("generation subscription has been replaced"));
    }
    Ok(())
}

pub(super) struct Reservation {
    store: Arc<RetainedGenerations>,
    id: Uuid,
    pending: bool,
}

impl Reservation {
    pub(super) fn start(
        mut self,
        source: ResponseStream<api::GenerateStreamItem>,
    ) -> Result<ResponseStream<api::GenerateStreamItem>, Status> {
        let (subscription, stop) = {
            let mut state = self.store.state.lock().unwrap();
            let entry = state
                .executions
                .get_mut(&self.id)
                .ok_or_else(|| Status::unavailable("the Decode listener is stopping"))?;
            (self.store.attach(entry, self.id)?, entry.stop.subscribe())
        };
        let producer = Producer {
            store: self.store.clone(),
            id: self.id,
        };
        tokio::spawn(producer.run(source, stop));
        self.pending = false;
        Ok(subscription.into_stream())
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.pending {
            self.store.state.lock().unwrap().remove(self.id);
        }
    }
}

struct Producer {
    store: Arc<RetainedGenerations>,
    id: Uuid,
}

impl Producer {
    async fn run(
        self,
        mut source: ResponseStream<api::GenerateStreamItem>,
        mut stop: watch::Receiver<bool>,
    ) {
        let deadline = tokio::time::sleep(self.store.limits.execution_timeout);
        tokio::pin!(deadline);
        loop {
            let event = tokio::select! {
                biased;
                _ = stop.wait_for(|stop| *stop) => return,
                _ = &mut deadline => {
                    self.timeout();
                    return;
                }
                event = source.next() => event,
            };
            match event {
                Some(Ok(item)) => {
                    if !self.store.publish(self.id, item) {
                        return;
                    }
                }
                Some(Err(status)) if status.code() == tonic::Code::DeadlineExceeded => {
                    self.timeout();
                    return;
                }
                _ => return,
            }
        }
    }

    fn timeout(&self) {
        let mut state = self.store.state.lock().unwrap();
        self.store.fail_locked(
            &mut state,
            self.id,
            504,
            "DEADLINE_EXCEEDED",
            "generation timed out",
        );
    }
}

impl Drop for Producer {
    fn drop(&mut self) {
        let mut state = self.store.state.lock().unwrap();
        self.store.fail_locked(
            &mut state,
            self.id,
            500,
            "RESPONSE_TRUNCATED",
            "generation ended without a terminal frame",
        );
    }
}

struct Subscription {
    store: Arc<RetainedGenerations>,
    id: Uuid,
    fence: u64,
    cursor: u64,
    changed: Arc<Notify>,
}

impl Subscription {
    fn into_stream(mut self) -> ResponseStream<api::GenerateStreamItem> {
        Box::pin(async_stream::try_stream! {
            yield api::GenerateStreamItem {
                sequence: 0,
                item: Some(Item::Attached(api::GenerationAttached {
                    lease: Some(api::GenerationLease {
                        handle: Some(api::GenerationHandle {
                            id: self.id.to_string(),
                            instance_id: self.store.instance_id.clone(),
                            dp_rank: self.store.dp_rank,
                        }),
                        fence: self.fence,
                    }),
                    acknowledged_through: self.cursor,
                })),
            };
            while let Some(item) = self.next().await? {
                yield item;
            }
        })
    }

    async fn next(&mut self) -> Result<Option<api::GenerateStreamItem>, Status> {
        loop {
            let changed = self.changed.notified();
            {
                let mut state = self.store.state.lock().unwrap();
                state.remove_if_expired(self.id);
                let entry = state.executions.get_mut(&self.id).ok_or_else(missing)?;
                check_fence(entry, self.fence)?;
                let offset = (self.cursor - entry.acknowledged) as usize;
                if let Some(frame) = entry.frames.get(offset) {
                    self.cursor = frame.item.sequence;
                    entry.offered = self.cursor;
                    return Ok(Some(frame.item.clone()));
                }
                if entry.finished {
                    return Ok(None);
                }
            }
            changed.await;
        }
    }
}

impl Drop for Subscription {
    fn drop(&mut self) {
        let mut state = self.store.state.lock().unwrap();
        if let Some(entry) = state.executions.get_mut(&self.id)
            && entry.fence == self.fence
            && !entry.finished
        {
            entry.expires_at = Some(Instant::now() + self.store.limits.disconnect_lease);
            let sequence = entry.acknowledged;
            tracing::debug!(
                rank = self.store.dp_rank,
                fence = self.fence,
                sequence,
                replay_bytes = state.bytes,
                slots = state.occupied_slots,
                "detached Decode subscription"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grpc_resume_capacity_tracks_expiry_without_reaping_and_stops_on_drain() {
        let pool = Arc::new(RetainedGenerations::new(
            "boot".into(),
            0,
            Limits {
                executions: 1,
                ..Limits::default()
            },
        ));
        let first = pool.reserve().unwrap();
        assert_eq!(pool.capacity(false).available_slots, 0);
        pool.state
            .lock()
            .unwrap()
            .executions
            .get_mut(&first.id)
            .unwrap()
            .expires_at = Some(Instant::now());
        assert_eq!(pool.capacity(false).available_slots, 1);
        assert!(
            !*pool.state.lock().unwrap().executions[&first.id]
                .stop
                .borrow()
        );
        let next = pool.reserve().unwrap();
        assert!(
            !pool
                .state
                .lock()
                .unwrap()
                .executions
                .contains_key(&first.id)
        );
        drop(next);
        assert_eq!(pool.capacity(false).available_slots, 1);
        assert_eq!(pool.capacity(true).available_slots, 0);
        pool.close();
        assert_eq!(pool.capacity(false).available_slots, 0);
    }
}
