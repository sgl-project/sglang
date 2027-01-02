// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use bytes::Bytes;
use zeromq::{Endpoint, PubSocket, Socket, ZmqMessage};

pub fn zmq_multipart(seq: u64, payload: Vec<u8>) -> ZmqMessage {
    let mut msg = ZmqMessage::from(Bytes::new());
    msg.push_back(Bytes::copy_from_slice(&seq.to_be_bytes()));
    msg.push_back(Bytes::from(payload));
    msg
}

pub async fn bind_zmq_pub() -> (PubSocket, String) {
    let mut pub_sock = PubSocket::new();
    let ep = pub_sock
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("bind ZMQ pub");
    let port = match ep {
        Endpoint::Tcp(_, port) => port,
        other => panic!("unexpected ZMQ endpoint: {other:?}"),
    };
    (pub_sock, format!("tcp://127.0.0.1:{port}"))
}
