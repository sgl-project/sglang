// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The SUB side of one connection to a KV event publisher.

use std::io;
use std::time::Duration;

use omq_tokio::options::ReconnectPolicy;
use omq_tokio::{Error, Message, MonitorEvent, Options, Result, Socket, SocketType};

/// How long [`EventSocket::connect`] keeps dialing. Arbitrary.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// Pause between two dials. Arbitrary.
const REDIAL_INTERVAL: Duration = Duration::from_millis(100);
/// Batches held for a consumer that is behind; one can be megabytes. Arbitrary.
const RECV_HWM: u32 = 16;

/// A SUB socket that ends with its connection.
///
/// A SUB socket orders messages per connection only. One that redials by
/// itself would mix the unread batches of a publisher with those of its
/// successor, so the caller connects anew after [`Self::recv`] failed.
pub struct EventSocket {
    socket: Socket,
    generation: u64,
}

impl EventSocket {
    /// Subscribe to `topic` (a prefix; empty receives everything) and dial
    /// `endpoint` until it answers. Fails at once if the name does not resolve.
    pub async fn connect(endpoint: &str, topic: &str) -> Result<Self> {
        tokio::time::timeout(CONNECT_TIMEOUT, async {
            loop {
                if let Some(socket) = dial(endpoint, topic).await? {
                    return Ok(Self {
                        socket,
                        generation: 0,
                    });
                }
                tokio::time::sleep(REDIAL_INTERVAL).await;
            }
        })
        .await
        .unwrap_or(Err(Error::Timeout))
    }

    /// The next message. Fails once the connection is gone and everything it
    /// delivered was returned. Cancel safe.
    pub async fn recv(&mut self) -> Result<Message> {
        loop {
            tokio::select! {
                biased;
                message = self.socket.recv() => return message,
                changed = self.socket.connections_changed(self.generation) => {
                    let changed = changed?;
                    if self.socket.connections().await?.is_empty() {
                        return self.socket.try_recv().map_err(|_| connection_lost());
                    }
                    self.generation = changed;
                }
            }
        }
    }
}

/// `None` if the publisher does not answer.
async fn dial(endpoint: &str, topic: &str) -> Result<Option<Socket>> {
    let options = Options::default()
        .reconnect(ReconnectPolicy::Disabled)
        .recv_hwm(RECV_HWM);
    let socket = Socket::new(SocketType::Sub, options);
    socket.subscribe(topic.to_owned()).await?;
    let mut events = socket.monitor();
    socket.connect(endpoint).await?;
    loop {
        match events.recv().await {
            Ok(MonitorEvent::HandshakeSucceeded { .. }) => return Ok(Some(socket)),
            Ok(MonitorEvent::ConnectStopped { .. } | MonitorEvent::HandshakeFailed { .. }) => {
                return Ok(None)
            }
            Ok(_) => {}
            Err(_) => return Err(Error::Closed),
        }
    }
}

fn connection_lost() -> Error {
    io::Error::new(io::ErrorKind::ConnectionReset, "publisher connection lost").into()
}
