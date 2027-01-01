"""Byte-exact CP head packing, scratch reuse, and completion failure checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.nixl.transport import NixlTransport
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=40, stage="base-b", runner_config="1-gpu-small-amd")


class _SliceSender(SimpleNamespace):
    _dcp_pack_sources = NixlKVManager._dcp_pack_sources
    _transfer_copies = NixlKVManager._transfer_copies
    send = NixlKVManager.send_kvcache_slice_packed

    def get_mha_kv_ptrs_with_pp(self, src, dst):
        n = len(src) // 2
        return src[:n], src[n:], dst[:n], dst[n:], n


def _send(buf, src, pages, target, page_size, groups, head_group, agent):
    regions = len(src)
    src_bytes = page_size * src[0].shape[-1]
    peer = SimpleNamespace(
        remote=SimpleNamespace(devices=dict.fromkeys(range(regions), 0)),
        keys=SimpleNamespace(kv=list(range(regions))),
        layout=SimpleNamespace(kv_item_len=src_bytes // groups),
        slice_dst=SimpleNamespace(head_group_idx=head_group),
    )
    transport = NixlTransport(agent=agent)
    agent.register_memory = lambda descs, kind: descs
    transport.register("pack", buf.get_ptr(), buf.get_size(), 0)
    transport._write_copies = lambda remote, kinds, copies: transport._transfer_sync(
        copies
    )
    sender = _SliceSender(
        transport=transport,
        kv_args=SimpleNamespace(
            page_size=page_size,
            kv_item_lens=[src_bytes] * regions,
            kv_data_ptrs=[t.data_ptr() for t in src],
        ),
        _slice_src=SimpleNamespace(num_groups=groups, num_ptr_pairs=regions),
        _staging_keys={buf.get_ptr(): "pack"},
    )
    sender.send(peer, pages, target, buf)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("groups,head_group", [(2, 0), (2, 1), (4, 1), (4, 3)])
def test_fragmented_pages_bit_exact(page_size, groups, head_group):
    regions, slots, width = 4, 19, 32
    # Keep every byte observable, including the last token and head shard.
    src = [
        torch.randint(
            0,
            256,
            (slots * page_size, groups * width),
            dtype=torch.uint8,
            device="cuda",
        )
        for _ in range(regions)
    ]
    dst = [
        torch.full((slots * page_size, width), 173, dtype=torch.uint8, device="cuda")
        for _ in range(regions)
    ]
    pages = np.array([8, 1, 12, 4, 18, 3, 9], dtype=np.int64)
    target = np.array([2, 3, 7, 8, 0, 14, 15], dtype=np.int64)
    # Only two pages fit: force reuse four times, including a partial last pack.
    buf = StagingBuffer(
        regions * page_size * width * 2, "cuda", torch.cuda.current_device()
    )
    events = []

    def submit(copies):
        events.append("post")
        return "PROC"

    def complete(copies):
        for copy in copies:
            assert copy.src == "pack"
            for src_off, dst_off, length in copy.ranges.tolist():
                dst[copy.dst].view(-1)[dst_off : dst_off + length].copy_(
                    buf.buffer[src_off : src_off + length]
                )
        torch.cuda.synchronize()
        events.append("done")
        return "DONE"

    agent = SimpleNamespace(transfer=submit, check_xfer_state=complete)
    _send(buf, src, pages, target, page_size, groups, head_group, agent)
    assert events == ["post", "done"] * 4
    assert not buf.nixl_poisoned
    for original, actual in zip(src, dst):
        expected = torch.full_like(actual, 173).view(slots, page_size, width)
        original = original.view(slots, page_size, groups * width)
        for s, d in zip(pages, target):
            expected[int(d)] = original[
                int(s), :, head_group * width : (head_group + 1) * width
            ]
        assert torch.equal(actual.view_as(expected), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("post", ["ERR", "PROC"])
def test_failed_write_quarantines_scratch(post):
    src = torch.arange(64, dtype=torch.uint8, device="cuda").reshape(4, 16)
    buf = StagingBuffer(64, "cuda", torch.cuda.current_device())
    agent = SimpleNamespace(transfer=lambda h: post, check_xfer_state=lambda h: "ERR")
    with pytest.raises(RuntimeError, match="rejected the post|reported ERR"):
        _send(buf, [src, src], np.array([2]), np.array([1]), 1, 2, 1, agent)
    assert buf.nixl_poisoned


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
