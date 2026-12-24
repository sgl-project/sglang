#!/usr/bin/env python3
"""Minimal demo: call a codec backend's conversion directly."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo python/

from sglang.srt.disaggregation.codec import (
    BlockDescriptor, ComponentId, Direction, ExecutionDevice,
    resolve_codec_backend, unpack_header, verify_payload,
)
from sglang.srt.disaggregation.codec.backends.mock import TestCodecBackend

# ① 拿后端（生产里是同事注册的 cuda_e4m3）
backend = resolve_codec_backend(1, Direction.EXPORT, ExecutionDevice.CPU)

# ② 描述这一帧：哪一层、哪个组件、哪个 token 块、多少字节
desc = BlockDescriptor(layer_id=3, component=ComponentId.MLA_KV,
                       position_start=7680, position_end=8192, valid_len=512,
                       epoch=1, codec_id=1)
payload_bytes = 512 * 512 * 2          # 0.5 MiB（512-token 尾块）

# ③ 声明导出计划（生产里框架会校验 upper == 计划字节）
spec = type("S", (), {"bytes": payload_bytes, "page_granularity": 64})()
plan = backend.plan_export(spec, desc, None)

# ④ 准备源/目标，调转换
src = bytes([0x5A]) * payload_bytes
payload_view = bytearray(payload_bytes)
handle = backend.export_async(src, plan, memoryview(payload_view), None)
assert handle.wait(5) and handle.error() is None
print("conversion done:", handle.payload_bytes, "bytes written")

# ⑤ 手工封头验证（生产里由框架 pack_header 完成）
from sglang.srt.disaggregation.codec import pack_envelope
env = pack_envelope(desc, bytes(payload_view))
d, n, ck, _ = unpack_header(memoryview(env))
verify_payload(memoryview(env), n, ck)
print("envelope ok:", d.layer_id, d.position_start, d.position_end, n)
