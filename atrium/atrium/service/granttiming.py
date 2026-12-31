# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in transport timestamps for native-poster diagnostics; installed only by the service entry point.

The service retains fixed rows from ADMIT until CTX_FREE. Each PLAN is stamped separately just before encoding
and send, including every fanout destination. The request id is the protocol id already used by request logs.
"""

import logging
import os
import struct

from atrium.metrics.granttrace import recorder
from atrium.service import protocol as P

LOG = logging.getLogger("atrium.grant_trace")


class ServiceTrace:
    def __init__(self, svc, send, send_raw, directory=None, emit=None):
        self.svc, self.original_send, self.receive = svc, send, svc.receive
        self.send_raw = send_raw
        self.rec = recorder(-1, directory)
        self.emit = emit or (lambda line: print(line, flush=True))
        mono, real, *_ = self.rec.info()
        self.emit(f"GRANT_TRACE_ANCHOR stage=-1 pid={os.getpid()} mono_ns={mono} real_ns={real}")
        svc.receive = self.received

    def received(self, ident, msg, now):
        self.rec.service_receive(msg)
        out = self.receive(ident, msg, now)
        if msg.get("t") == P.CTX_FREE:
            self.rec.drop(msg["req"])
        return out

    def send(self, outs):
        for name, msg in outs:
            payload = self.rec.service_send(msg)
            if payload is None:
                self.original_send(((name, msg),))
            else:
                self.send_raw(name, b"ATGT\x01\x00\x00\x00" + payload + P.encode(msg))
                admit, sender_mono, sender_real, received, sent, mono, real = struct.unpack("<7q", payload)
                member = self.svc.parts.get(name)
                stage = (member.instance or {}).get("member", 0) if member is not None else -1
                self.emit(f"GRANT_TRACE_SERVICE req={msg['req']} stage={stage} target={name} "
                          f"admit_ns={admit} service_rx_ns={received} service_tx_ns={sent} "
                          f"sender_mono_ns={sender_mono} sender_real_ns={sender_real} "
                          f"service_mono_ns={mono} service_real_ns={real}")
