# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Private member ballots use reusable CPU tensor frames, not object collectives.

MessagePack preserves the control values, including tuple generations and integer keys. Waiting happens in the
native collective; encoding still needs the GIL. Frames bound scratch space, not message size: every member takes
the same number of chunks from the lengths in the first frame. One worker owns this transport per process.
"""
import struct

import msgpack

FRAME_BYTES = 4096
_LENGTH = struct.Struct("<Q")


def _tuple(value):
    if isinstance(value, tuple):
        return msgpack.ExtType(1, _pack(list(value)))
    raise TypeError(f"unsupported member ballot value: {type(value).__name__}")


def _pack(value):
    return msgpack.packb(value, use_bin_type=True, strict_types=True, default=_tuple)


def _unpack(value):
    return msgpack.unpackb(
        value, raw=False, strict_map_key=False,
        ext_hook=lambda code, data: tuple(_unpack(data)) if code == 1 else msgpack.ExtType(code, data))


class TensorExchange:
    def __init__(self, group, members):
        import torch
        import torch.distributed as dist

        self.group, self.dist, self.members = group, dist, members
        self.source = bytearray(FRAME_BYTES)
        self.targets = [bytearray(FRAME_BYTES) for _ in range(members)]
        self.tensor = torch.frombuffer(self.source, dtype=torch.uint8)
        self.outputs = [torch.frombuffer(target, dtype=torch.uint8) for target in self.targets]

    def __call__(self, value):
        if value is None:
            # The common acknowledgement follows local result publication on every worker.
            self.dist.barrier(group=self.group)
            return [None] * self.members
        payload = _pack(value)
        _LENGTH.pack_into(self.source, 0, len(payload))
        width = FRAME_BYTES - _LENGTH.size
        self.source[_LENGTH.size:_LENGTH.size + min(width, len(payload))] = payload[:width]
        self.dist.all_gather(self.outputs, self.tensor, group=self.group)
        sizes = [_LENGTH.unpack_from(target)[0] for target in self.targets]
        received = [bytearray(target[_LENGTH.size:_LENGTH.size + min(size, width)])
                    for size, target in zip(sizes, self.targets)]
        for offset in range(width, max(sizes), width):
            part = payload[offset:offset + width]
            self.source[_LENGTH.size:_LENGTH.size + len(part)] = part
            self.dist.all_gather(self.outputs, self.tensor, group=self.group)
            for size, data, target in zip(sizes, received, self.targets):
                data.extend(target[_LENGTH.size:_LENGTH.size + max(0, min(width, size - offset))])
        return [_unpack(data) for data in received]
