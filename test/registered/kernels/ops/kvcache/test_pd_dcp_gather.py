import concurrent.futures
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from sglang.kernels.ops.kvcache.pd_dcp_gather import copy_mla_rows_into_pack
from sglang.srt.disaggregation.common.dcp import pack as dcp_pack_module
from sglang.srt.disaggregation.common.dcp.pack import try_pack_dcp_src
from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.mooncake_utils import (
    attach_mooncake_transport,
    engine_writes,
    peer_layout,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


class TestPdDcpGather(CustomTestCase):
    def test_gathers_strided_rows_layer_major(self):
        dim = 8
        kv0 = torch.arange(32 * dim, dtype=torch.float32, device="cuda").view(
            32, 1, dim
        )
        kv1 = torch.arange(32 * 5, dtype=torch.float16, device="cuda").view(32, 1, 5)
        row_indices = torch.tensor([0, 4, 9, 12], dtype=torch.int64, device="cuda")
        item_lens = [int(kv0[0].nbytes), int(kv1[0].nbytes)]
        pack = torch.zeros(
            row_indices.numel() * sum(item_lens), dtype=torch.uint8, device="cuda"
        )

        copy_mla_rows_into_pack(
            [kv0.data_ptr(), kv1.data_ptr()],
            row_indices,
            pack,
            item_lens,
        )
        torch.cuda.synchronize()

        split = row_indices.numel() * item_lens[0]
        packed0 = pack[:split].view(torch.float32).view(4, 1, dim)
        packed1 = pack[split:].view(torch.float16).view(4, 1, 5)
        torch.testing.assert_close(packed0, kv0[row_indices], rtol=0, atol=0)
        torch.testing.assert_close(packed1, kv1[row_indices], rtol=0, atol=0)

    def test_aligned_and_unaligned_rows(self):
        # An odd row count puts the layer after the 10-byte rows off alignment.
        rows = torch.arange(33, device="cuda") * 17 % 64
        widths = [576, 64, 64, 64, 10, 64]
        strides = [576, 256, 65, 64, 16, 64]
        sources = []
        for stride, shift in zip(strides, [0, 0, 0, 1, 0, 0]):
            data = torch.arange(64 * stride + shift, device="cuda")
            sources.append((data % 251).byte()[shift:].view(64, stride))
        expected = torch.cat([s[rows, :w].flatten() for s, w in zip(sources, widths)])
        for offset in (0, 1):
            buf = torch.full(
                (expected.numel() + 9,), 222, dtype=torch.uint8, device="cuda"
            )
            pack = buf.narrow(0, offset, expected.numel())
            copy_mla_rows_into_pack(
                [s.data_ptr() for s in sources], rows, pack, widths, strides
            )
            self.assertTrue(torch.equal(pack, expected))
            self.assertTrue((buf[:offset] == 222).all())
            self.assertTrue((buf[offset + expected.numel() :] == 222).all())

    def test_packed_tp2_pp2_to_dcp4_preserves_kv(self):
        """Packing must preserve both target rows and draft head shards across PP stages."""
        for custom_pool in (False, True):
            for capacity in (256 * (2 * 64 + 2 * 512), 256 * 2 * 64 // 4):
                for rank in range(4):
                    with self.subTest(
                        custom_pool=custom_pool, capacity=capacity, rank=rank
                    ):
                        self._check_packed_transfer(rank, custom_pool, capacity)

    def _check_packed_transfer(self, rank, custom_pool, capacity):
        page, tokens, chunk = 64, 521, 256
        src_pages = np.array([7, 1, 9, 3, 4, 11, 2, 5, 8], dtype=np.int32)
        dst_pages = np.array([4, 1, 6], dtype=np.int32)
        layers, widths = [3, 11, 19, 27, 28, 28], [64] * 4 + [256] * 2
        logical = torch.arange(tokens, device="cuda")
        src_rows = (
            torch.as_tensor(src_pages, device="cuda")[logical // page] * page
            + logical % page
        )
        values = [
            (
                (logical[:, None] + 256) * 13
                + torch.arange(width, device="cuda") * 7
                + entry * 31
            )
            .remainder(251)
            .to(torch.uint8)
            for entry, width in enumerate([64] * 4 + [1024] * 2)
        ]
        destinations = [
            torch.full((2048, w), 165, dtype=torch.uint8, device="cuda") for w in widths
        ]
        expected = [x.clone() for x in destinations]
        owned = logical[rank::4]
        target_rows = (
            torch.as_tensor(dst_pages, device="cuda")[owned // 256] * page
            + owned % 256 // 4
        )
        draft_rows = (
            torch.as_tensor(dst_pages, device="cuda")[logical // 256] * 256
            + logical % 256
        )
        for entry in range(4):
            expected[entry][target_rows] = values[entry][owned]
        for entry in (4, 5):
            expected[entry][draft_rows] = values[entry][
                :, rank * 256 : (rank + 1) * 256
            ]

        pack = StagingBuffer(capacity, "cuda:0", 0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            for stage, entries in enumerate(([0, 1], [2, 3, 4, 5])):
                sources = []
                for entry in entries:
                    data = values[entry]
                    if entry >= 4:
                        start = (rank // 2) * 512
                        data = data[:, start : start + 512]
                    source = torch.full(
                        (1024, data.shape[1]), 165, dtype=torch.uint8, device="cuda"
                    )
                    source[src_rows] = data
                    sources.append(source)
                torch.cuda.current_stream().synchronize()
                buffers = sources + destinations + [pack.buffer]

                def transfer(session, blocks):
                    def view(ptr, size):
                        for tensor in buffers:
                            offset = ptr - tensor.data_ptr()
                            if 0 <= offset and offset + size <= tensor.numel():
                                return tensor.flatten()[offset : offset + size]
                        raise AssertionError(
                            f"Transfer outside registered buffers: {ptr}, {size}"
                        )

                    for src, dst, size in blocks:
                        view(dst, size).copy_(view(src, size))
                    torch.cuda.synchronize()
                    return 0

                manager = MooncakeKVManager.__new__(MooncakeKVManager)
                manager.__dict__.update(
                    is_mla_backend=False,
                    kv_args=SimpleNamespace(
                        page_size=page,
                        kv_layer_ids=[layers[e] for e in entries],
                        kv_data_ptrs=[x.data_ptr() for x in sources],
                        num_draft_entries=2 if stage else 0,
                        engine_rank=stage * 2 + rank // 2,
                    ),
                    attn_tp_size=2,
                    max_transfer_batch_indices=37,
                    enable_custom_mem_pool=custom_pool,
                    enable_deferred_decode_kv_release=False,
                )
                peers = attach_mooncake_transport(
                    manager,
                    engine_writes(transfer),
                    kv=[x.data_ptr() for x in sources],
                    staging=[pack.get_ptr()],
                    peer_kv=[x.data_ptr() for x in destinations],
                    layout=peer_layout(
                        dcp_size=4,
                        dcp_rank=rank,
                        kv_layer_ids=layers,
                        kv_item_lens=[
                            page * w * (4 if e >= 4 else 1)
                            for e, w in enumerate(widths)
                        ],
                        tp_rank=rank,
                        attn_tp_size=4,
                    ),
                    dcp_token_item_lens=[x.shape[1] for x in sources],
                )
                for start in range(0, tokens, chunk):
                    count = min(chunk, tokens - start)
                    result = MooncakeKVManager.send_kvcache_dcp(
                        manager,
                        peers["session"],
                        src_pages[start // page : (start + count + page - 1) // page],
                        dst_pages,
                        src_page_offset=start // page,
                        decode_prefix_len=256,
                        num_kv_tokens=count,
                        executor=executor,
                        pack_buffer=pack,
                    )
                    self.assertEqual(result, 0)
                for entry in entries:
                    torch.testing.assert_close(
                        destinations[entry], expected[entry], rtol=0, atol=0
                    )

    def test_try_pack_dcp_src_after_producer_event_and_stream_placement(self):
        """Gathering after a producer-stream event must preserve rows and
        upload row indices on gather_stream."""
        gpu_id = torch.cuda.current_device()
        device = torch.device("cuda", gpu_id)
        dim = 8
        producer_stream = torch.cuda.Stream(device=device)
        producer_event = torch.cuda.Event()
        with torch.cuda.stream(producer_stream):
            kv = torch.arange(32 * dim, dtype=torch.float32, device=device).view(
                32, 1, dim
            )
            producer_event.record(producer_stream)
        producer_event.synchronize()

        item_len = int(kv[0].nbytes)
        src_indices = np.array([1, 5, 9, 13], dtype=np.int64)
        pack_buffer = StagingBuffer(src_indices.size * item_len, str(device), gpu_id)

        upload_streams = []
        real_as_tensor = torch.as_tensor

        def record_as_tensor(*args, **kwargs):
            upload_streams.append(torch.cuda.current_stream(device))
            return real_as_tensor(*args, **kwargs)

        with mock.patch.object(
            dcp_pack_module.torch, "as_tensor", side_effect=record_as_tensor
        ):
            packed = try_pack_dcp_src(
                pack_buffer=pack_buffer,
                kv_data_ptrs=[kv.data_ptr()],
                src_token_indices=src_indices,
                token_item_lens=[item_len],
            )
        self.assertIsNotNone(packed)
        gather_stream = pack_buffer.get_gather_stream()
        self.assertNotEqual(gather_stream, torch.cuda.default_stream(device))
        self.assertEqual(upload_streams, [gather_stream])

        actual = pack_buffer.buffer.view(torch.float32).view(src_indices.size, 1, dim)
        expected = kv[torch.as_tensor(src_indices, device=device, dtype=torch.int64)]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
