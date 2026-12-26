// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Authenticated, point-to-point hint delivery. Only registered peers can receive work.

use crate::{policy, protocol::*, OrchestrationConfig};
use bytes::Bytes;
use ring::hmac;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use zeromq::{RouterSocket, Socket, SocketRecv, SocketSend, ZmqMessage};

const HEARTBEAT_EXPIRY: Duration = Duration::from_secs(5);

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(super) struct Transport {
    socket: RouterSocket,
    secret: hmac::Key,
    peers: BTreeMap<Bytes, (Registration, Instant)>,
    max_bytes: usize,
    max_peers: usize,
}

impl Transport {
    pub async fn bind(config: &OrchestrationConfig) -> anyhow::Result<Self> {
        let mut socket = RouterSocket::new();
        socket.bind(&config.hint_endpoint).await?;
        Ok(Self {
            socket,
            secret: hmac::Key::new(hmac::HMAC_SHA256, config.hint_secret.as_bytes()),
            peers: BTreeMap::new(),
            max_bytes: config.max_engine_bytes,
            max_peers: config.max_workers.saturating_mul(2),
        })
    }

    pub fn registered(&self) -> impl Iterator<Item = &Registration> {
        self.peers
            .values()
            .filter(|(_, at)| at.elapsed() < HEARTBEAT_EXPIRY)
            .map(|(reg, _)| reg)
    }

    pub fn select(
        &self,
        domain: &Domain,
        action: Hint,
        worker: &str,
        requirements: &Requirements,
    ) -> Option<Bytes> {
        self.peers
            .iter()
            .filter(|(_, (reg, at))| {
                at.elapsed() < HEARTBEAT_EXPIRY
                    && &reg.domain == domain
                    && reg.actions.contains(&action)
                    && policy::supports(requirements, reg)
            })
            .min_by_key(|(_, (reg, _))| (reg.role, !reg.workers.iter().any(|url| url == worker)))
            .map(|(peer, _)| peer.clone())
    }

    pub async fn receive(&mut self) -> Option<(Bytes, String, Update)> {
        let msg = match self.socket.recv().await {
            Ok(msg) => msg,
            Err(error) => {
                tracing::warn!(%error, "KV receiver disconnected");
                return None;
            }
        };
        let [peer, signature, payload]: [Bytes; 3] = msg.into_vec().try_into().ok()?;
        if payload.len() > self.max_bytes {
            return None;
        }
        let signed = [&peer[..], &payload[..]].concat();
        hmac::verify(&self.secret, &signed, &signature).ok()?;
        match serde_json::from_slice(&payload).ok()? {
            Incoming::Register(reg) => {
                self.peers
                    .retain(|_, (_, at)| at.elapsed() < HEARTBEAT_EXPIRY);
                if (!self.peers.contains_key(&peer) && self.peers.len() >= self.max_peers)
                    || reg.backend.is_empty()
                    || reg.domain.tenant.is_empty()
                    || reg.domain.pool.is_empty()
                    || reg.workers.is_empty()
                    || reg.actions.is_empty()
                    || validate_compatibility(&reg.domain.compatibility(None)).is_err()
                {
                    return None;
                }
                self.peers.insert(peer, (*reg, Instant::now()));
                None
            }
            Incoming::Reply { id, update } if !update.status.pending() => Some((peer, id, update)),
            _ => None,
        }
    }

    pub async fn send(&mut self, peer: Bytes, hint: &Delivery<'_>) -> anyhow::Result<()> {
        let data = serde_json::to_vec(hint)?;
        anyhow::ensure!(data.len() <= self.max_bytes, "hint exceeds wire budget");
        let mut mac = hmac::Context::with_key(&self.secret);
        mac.update(&peer);
        mac.update(&data);
        let mut msg = ZmqMessage::from(peer);
        msg.push_back(Bytes::copy_from_slice(mac.sign().as_ref()));
        msg.push_back(data.into());
        self.socket.send(msg).await?;
        Ok(())
    }
}
