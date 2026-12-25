# SPDX-License-Identifier: Apache-2.0
"""Size-prefixed MessagePack data exchanged using tensor collectives."""

import torch
import torch.distributed as dist

from sglang.srt.utils.media_wire import MediaDecoder, encode_media


def _device(group):
    if dist.get_backend(group) == "gloo":
        return torch.device("cpu")
    return torch.accelerator.current_accelerator()


def gather_values(output, value, group, dst=None):
    device = _device(group)
    data = encode_media(value)
    size = torch.tensor([len(data)], dtype=torch.int64, device=device)
    sizes = [torch.empty_like(size) for _ in range(dist.get_world_size(group))]
    dist.all_gather(sizes, size, group=group)
    lengths = torch.cat(sizes).tolist()
    buf = torch.zeros(max(lengths), dtype=torch.uint8, device=device)
    buf[: len(data)].copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))
    received = [torch.empty_like(buf) for _ in sizes] if output is not None else None
    if dst is None:
        dist.all_gather(received, buf, group=group)
    else:
        dist.gather(buf, received, dst=dst, group=group)
    if output is not None:
        output[:] = [
            MediaDecoder().decode(frame[:n].cpu().numpy())
            for frame, n in zip(received, lengths)
        ]


def gather_errors(group, value):
    output = [None] * group.world_size
    gather_values(output, value, group.cpu_group)
    return output
