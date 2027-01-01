import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from sglang.srt.disaggregation.nixl.buffers import (
    BufferKind,
    NixlBufferDesc,
    NixlBufferKey,
)
from sglang.srt.disaggregation.nixl.packed import (
    PackedKVSender,
    _gather_is_aligned_16,
    packed_page_indices,
)
from sglang.srt.disaggregation.nixl.transport import NixlTransport
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")
register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")

_DEVICE = (
    "cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else None
)


def _gather(src_pools, pages, page_size, src_token_bytes, dst_token_bytes, head_off):
    """_fused_gather_to_staging_kernel on numpy: per tensor, the head slice of each token of `pages`."""
    out = []
    for pool in src_pools:
        tokens = (np.asarray(pages)[:, None] * page_size + np.arange(page_size)).ravel()
        rows = pool.reshape(-1, src_token_bytes)[tokens]
        out.append(rows[:, head_off : head_off + dst_token_bytes].ravel())
    return np.concatenate(out)


def _slot_addrs(runs, indices):
    """Addresses NIXL resolves for `indices` of a dlist prepped from Nx5 (addr, len, dev, stride, count) runs."""
    addrs = np.concatenate(
        [addr + np.arange(count) * stride for addr, _, _, stride, count in runs]
    )
    return addrs[np.asarray(indices)]


class TestPackedPageIndices(CustomTestCase):
    def test_indices_write_each_decode_rank_its_head_slice(self):
        """Prefill TP2 -> decode TP4: each decode rank receives its half of the prefill heads."""
        num_tensors, num_pages, page_size = 3, 8, 4
        src_heads, head_bytes = 4, 8
        src_token_bytes = src_heads * head_bytes
        rng = np.random.default_rng(0)
        src_pools = [
            rng.integers(
                0, 256, num_pages * page_size * src_token_bytes, dtype=np.uint8
            )
            for _ in range(num_tensors)
        ]
        src_pages = np.array([5, 1, 6], dtype=np.int64)
        dst_pages = np.array([0, 7, 3], dtype=np.int64)
        for head_start in (0, 2):
            heads = 2
            dst_token_bytes = heads * head_bytes
            page_bytes = page_size * dst_token_bytes
            staging = _gather(
                src_pools,
                src_pages,
                page_size,
                src_token_bytes,
                dst_token_bytes,
                head_start * head_bytes,
            )
            # The buffer's prepped dlist: page-sized slots from address 0. Decode pools live back
            # to back in one fake address space, one strided run per tensor.
            pool_bytes = num_pages * page_bytes
            src_runs = [(0, page_bytes, 0, page_bytes, len(staging) // page_bytes)]
            dst_runs = [
                (t * pool_bytes, page_bytes, 1, page_bytes, num_pages)
                for t in range(num_tensors)
            ]
            src_idx, dst_idx = packed_page_indices(
                num_tensors=num_tensors, dst_pages=dst_pages, dst_num_slots=num_pages
            )
            self.assertEqual(len(src_idx), num_tensors * len(dst_pages))
            dst = np.zeros(num_tensors * pool_bytes, dtype=np.uint8)
            for s_addr, d_addr in zip(
                _slot_addrs(src_runs, src_idx), _slot_addrs(dst_runs, dst_idx)
            ):
                dst[d_addr : d_addr + page_bytes] = staging[
                    s_addr : s_addr + page_bytes
                ]

            for t in range(num_tensors):
                got = dst[t * pool_bytes : (t + 1) * pool_bytes].reshape(
                    num_pages, page_size, heads, head_bytes
                )
                ref = src_pools[t].reshape(num_pages, page_size, src_heads, head_bytes)
                for sp, dp in zip(src_pages, dst_pages):
                    np.testing.assert_array_equal(
                        got[dp], ref[sp, :, head_start : head_start + heads]
                    )
                untouched = sorted(set(range(num_pages)) - set(dst_pages.tolist()))
                self.assertFalse(got[untouched].any())


class _PackAgent:
    """The NIXL agent calls a PackedKVSender makes through NixlTransport."""

    name = "prefill"

    def __init__(self, transfer_results):
        self.prepped = []
        self.posted = []
        self.dst_dlists = []
        self._results = iter(transfer_results)

    def register_memory(self, descs, kind):
        return descs

    def add_remote_agent(self, metadata):
        pass

    def prep_xfer_dlist(self, peer_name, runs, kind):
        self.prepped.append(peer_name)
        return f"dlist{len(self.prepped)}"

    def make_prepped_xfer(self, op, src_dlist, src_idx, dst_dlist, dst_idx):
        handle = f"h{len(self.posted)}"
        self.posted.append((handle, len(src_idx)))
        self.dst_dlists.append(dst_dlist)
        return handle

    def transfer(self, handle):
        return next(self._results)


_BUFFER_KEY = NixlBufferKey(BufferKind.STAGING, 0)
_DST_KEYS = (NixlBufferKey(BufferKind.KV, 0), NixlBufferKey(BufferKind.KV, 1))


def _packer(buffer_bytes, transfer_results):
    """A PackedKVSender over a NixlTransport with a fake agent and no GPU: the
    gather is a mock."""
    agent = _PackAgent(transfer_results)
    transport = NixlTransport(agent=agent)
    transport.register(_BUFFER_KEY, 0x1000, buffer_bytes, 0)
    remote = transport.import_buffers(
        NixlBufferDesc(
            agent_name="decode-0",
            metadata=b"decode-0",
            bases=[10, 11],
            devices=[1, 1],
        ),
        _DST_KEYS,
    )
    packer = object.__new__(PackedKVSender)
    packer.transport = transport
    packer.layout = "kv_pack:0"
    packer.gpu_id = 0
    packer.buffer = SimpleNamespace(
        nixl_poisoned=False, get_size=lambda: buffer_bytes, get_ptr=lambda: 0x1000
    )
    packer._buffer_key = _BUFFER_KEY
    packer._gather = Mock()
    agent.check_xfer_state = Mock(return_value="DONE")
    return packer, remote, agent


def _send(packer, remote, *, num_pages):
    pages = np.arange(num_pages, dtype=np.int64)
    packer.send(
        remote=remote,
        target="kv",
        src_ptrs=[0, 1],
        dst_keys=_DST_KEYS,
        src_pages=pages,
        dst_pages=pages,
        src_page_bytes=256,
        dst_page_bytes=128,
        page_size=4,
        head_offset_bytes=0,
        dst_num_slots=64,
    )


class TestPackedKVSender(CustomTestCase):
    def test_a_peer_reload_rebuilds_the_peer_dlist(self):
        """A dlist prepared over a peer is invalid once NIXL loads the peer again,
        so a send after the reload must post with the rebuilt one."""
        packer, remote, agent = _packer(1024, ["DONE"] * 2)
        _send(packer, remote, num_pages=2)
        packer.transport.reload(remote)
        _send(packer, remote, num_pages=2)
        self.assertEqual(agent.prepped, ["", "decode-0", "decode-0"])
        self.assertEqual(agent.dst_dlists, ["dlist2", "dlist3"])

    def test_failed_creation_leaves_scratch_available(self):
        packer, remote, agent = _packer(1024, ["DONE"])
        create = agent.make_prepped_xfer
        agent.make_prepped_xfer = lambda *args: None
        with self.assertRaisesRegex(RuntimeError, "create"):
            _send(packer, remote, num_pages=2)
        agent.make_prepped_xfer = create
        _send(packer, remote, num_pages=2)
        self.assertEqual(agent.posted, [("h0", 4)])

    def test_uncertain_write_blocks_next_gather(self):
        for post in ("ERR", "PROC"):
            with self.subTest(post=post):
                packer, remote, agent = _packer(1024, [post])
                agent.check_xfer_state.return_value = "ERR"
                with self.assertRaises(RuntimeError):
                    _send(packer, remote, num_pages=6)
                with self.assertRaisesRegex(RuntimeError, "unsafe"):
                    _send(packer, remote, num_pages=2)
                self.assertEqual(packer._gather.call_count, 1)


@unittest.skipUnless(_DEVICE is not None, "needs a CUDA or XPU device")
class TestPackedKVSenderGatherOnDevice(CustomTestCase):
    def test_gather_packs_each_tensors_head_slice_from_device_pointers(self):
        """The fused gather reads each source pool through a device pointer table;
        it must pack the same bytes as the numpy reference, including on XPU,
        whose addresses set bit 63, on both the 16B-aligned and generic kernels."""
        num_tensors, num_pages, page_size = 3, 8, 4
        rng = np.random.default_rng(0)
        for src_token_bytes, dst_token_bytes, aligned in (
            (64, 32, True),
            (48, 24, False),
        ):
            host_pools = [
                rng.integers(
                    0, 256, num_pages * page_size * src_token_bytes, dtype=np.uint8
                )
                for _ in range(num_tensors)
            ]
            pools = [torch.from_numpy(pool).to(_DEVICE) for pool in host_pools]
            pages = [5, 1, 6]
            with get_context().override_server_args(device=_DEVICE):
                sender = PackedKVSender(
                    transport=Mock(),
                    layout="gather",
                    gpu_id=0,
                    size_bytes=1 << 20,
                    register_memory=Mock(return_value="key"),
                )
            src_ptrs = [pool.data_ptr() for pool in pools]
            # Both halves of the source heads: a prefill rank feeding two decode ranks.
            for head_offset_bytes in (0, dst_token_bytes):
                with self.subTest(
                    dst_token_bytes=dst_token_bytes, head_offset_bytes=head_offset_bytes
                ):
                    self.assertEqual(
                        _gather_is_aligned_16(
                            src_ptrs=src_ptrs,
                            staging_ptr=sender.buffer.get_ptr(),
                            src_token_bytes=src_token_bytes,
                            dst_token_bytes=dst_token_bytes,
                            head_offset_bytes=head_offset_bytes,
                        ),
                        aligned,
                    )
                    sender._gather(
                        src_ptrs=src_ptrs,
                        pages=pages,
                        page_size=page_size,
                        src_token_bytes=src_token_bytes,
                        dst_token_bytes=dst_token_bytes,
                        head_offset_bytes=head_offset_bytes,
                    )
                    expected = _gather(
                        host_pools,
                        pages,
                        page_size,
                        src_token_bytes,
                        dst_token_bytes,
                        head_offset_bytes,
                    )
                    packed = sender.buffer.buffer[: expected.size].cpu().numpy()
                    np.testing.assert_array_equal(packed, expected)


if __name__ == "__main__":
    unittest.main()
