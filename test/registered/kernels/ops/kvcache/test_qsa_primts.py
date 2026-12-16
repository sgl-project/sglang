"""Compact QSA replay must consume this step's slots and retire faults once."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.kvcache.qsa_primts import pack_qtoken_rows
from sglang.kernels.ops.speculative.qsa_primts import mark_copy_lengths
from sglang.srt.layers.attention.qsa.graph_metadata import launch_graph_metadata
from sglang.srt.layers.attention.qsa.primts_storage import PageLayout
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    return graph.replay


class TestCompactQToken(CustomTestCase):
    device = "cuda"

    def test_shared_page_uses_longest_visible_prefix(self):
        device = self.device
        slots = torch.zeros((3, 65), device=device, dtype=torch.int32)
        slots[1:, :] = torch.arange(64, 129, device=device)
        requests = torch.tensor([1, 2], device=device, dtype=torch.int32)
        lengths = torch.tensor([65, 17], device=device, dtype=torch.int32)
        layout = PageLayout.make(slots, requests, lengths, 2, 3)
        src = torch.arange(192 * 2 * 16, device=device).to(torch.uint8).view(192, 2, 16)
        scale = torch.zeros((3, 2, 64, 16), device=device, dtype=torch.uint8)
        layout.fill_v_scales(src, scale)
        decoded = scale.view(3, 2, 16, 16, 4).transpose(-1, -2).reshape_as(scale)
        self.assertEqual(layout.table.tolist(), [[1, 2], [1, 0]])
        self.assertEqual(layout.invalid.item(), 0)
        self.assertTrue(torch.equal(decoded[1], src[64:128].transpose(0, 1)))
        self.assertTrue(torch.equal(decoded[2, :, 0], src[128]))
        self.assertEqual(decoded[2, :, 1:].count_nonzero().item(), 0)
        rid, pos, missing = layout.route_paged_rows(
            torch.tensor([2, 0, 1], device=device),
            torch.tensor([16, 99, 64], device=device),
        )
        self.assertEqual(rid.tolist(), [1, 2, 0])
        self.assertEqual(pos.tolist(), [16, 0, 64])
        self.assertEqual(missing.tolist(), [False, True, False])
        slots[1, 7] = 100
        self.assertFalse(PageLayout.representable(slots, requests, lengths, 2, 3, 0))

    def test_replay_shortens_and_remaps_a_row_in_place(self):
        device = self.device
        generator = torch.Generator(device=device).manual_seed(23)
        source = tuple(
            torch.randint(
                256,
                (4224, 2, width),
                dtype=torch.uint8,
                device=device,
                generator=generator,
            )
            for width in (128, 128, 16, 16)
        )
        packed = tuple(
            torch.full((66, 2, 64, x.shape[-1]), 255, dtype=x.dtype, device=device)
            for x in source
        )
        slots = torch.zeros((3, 4099), dtype=torch.int32, device=device)
        slots[1] = torch.arange(64, 4163, device=device)
        requests = torch.tensor([1, 0], device=device)
        lengths = torch.tensor([4099, 1], dtype=torch.int32, device=device)
        blocks = torch.full((2, 512), -1, dtype=torch.int32, device=device)
        blocks[0] = torch.arange(512, 1024, device=device)
        counts = torch.empty_like(lengths)
        invalid = torch.empty_like(lengths)
        faults = torch.zeros(3, dtype=torch.int32, device=device)

        def pack():
            pack_qtoken_rows(
                (source[0], source[1], source[2:]),
                slots,
                requests,
                lengths,
                blocks,
                packed,
                counts,
                invalid,
                faults,
            )

        def check(logical):
            self.assertEqual(counts.tolist(), [len(logical), 1])
            self.assertEqual(invalid.tolist(), [0, 0])
            physical = slots[1, logical].long()
            for i, (plane, result) in enumerate(zip(source, packed)):
                if i == 3:
                    # Each scale group stores four adjacent tokens consecutively.
                    result = (
                        result.view(66, 2, 16, 16, 4)
                        .transpose(-1, -2)
                        .reshape_as(result)
                    )
                flat = result.transpose(1, 2).reshape(2, -1, 2, result.shape[-1])
                n = len(logical)
                self.assertTrue(torch.equal(flat[0, :n], plane[physical]))
                page_end = ((n + 63) // 64) * 64
                self.assertEqual(flat[0, n:page_end].count_nonzero().item(), 0)
                self.assertEqual(flat[1, :64].count_nonzero().item(), 0)

        replay = _capture(pack)
        replay()
        check(torch.arange(2048, 4099, device=device))

        lengths[0] = 9
        blocks[0, :2] = torch.tensor([1, 0], device=device)
        slots[1, 6] = 311
        replay()
        check(torch.tensor([4, 5, 6, 7, 0, 1, 2, 3, 8], device=device))

        slots[1, 6] = 63
        replay()
        self.assertEqual(invalid.tolist(), [1, 0])
        slots[1, 6] = 311
        replay()
        self.assertEqual(invalid.tolist(), [0, 0])
        self.assertEqual(faults.tolist(), [0, 1, 0])

        live = torch.tensor([2, 1], dtype=torch.int32, device=device)
        ids = torch.tensor([2, 1], device=device)
        self.assertEqual(mark_copy_lengths(faults, ids, live).tolist(), [2, -2])
        self.assertEqual(live.tolist(), [2, 1])
        self.assertEqual(mark_copy_lengths(faults, ids, live).tolist(), [2, 1])

    def test_invalid_metadata_is_redirected_before_indexing(self):
        device = self.device

        def zeros(*shape):
            return torch.zeros(shape, device=device, dtype=torch.int32)

        slots = zeros(3, 65)
        slots[1] = torch.arange(64, 129, device=device)
        faults = zeros(3)
        pool = SimpleNamespace(
            qsa_ring_size=8,
            qsa_compressed_page_size=16,
            full_kv_pool=SimpleNamespace(k_buffer=[zeros(192)]),
        )
        indexer = SimpleNamespace(
            compress_ratio=4,
            graph_prefix_lengths=zeros(2),
            graph_compressed_lengths=zeros(2),
            graph_write_locs=zeros(2),
            graph_compressed_page_table=zeros(2, 3).fill_(-1),
            decode_logical_positions=zeros(2),
            pending_ring_slots=zeros(2),
            graph_ring_group_locs=zeros(2, 4),
        )
        meta = SimpleNamespace(
            indexer_metadata=indexer,
            sequence_lengths=zeros(2),
            row_req_pool_indices=zeros(2),
        )
        request = torch.tensor([1], device=device)
        length = torch.tensor([63], dtype=torch.int32, device=device)

        def update():
            launch_graph_metadata(
                mode=1,
                bs=1,
                num_rows=2,
                seq_lens=length,
                req_pool_indices=request,
                extend_lens=None,
                extend_len=2,
                num_padding=0,
                metadata=meta,
                req_to_token=slots,
                pool=pool,
                primts_faults=faults,
            )

        replay = _capture(update)
        replay()
        self.assertEqual(meta.sequence_lengths.tolist(), [64, 65])
        self.assertEqual(
            indexer.graph_compressed_page_table.tolist(), [[1, 2, 0], [1, 2, 0]]
        )
        self.assertEqual(faults.tolist(), [0, 0, 0])

        slots[1, 64] = 192
        replay()
        self.assertEqual(
            indexer.graph_compressed_page_table.tolist(), [[1, 0, 0], [1, 0, 0]]
        )
        self.assertEqual(faults.tolist(), [0, 1, 0])
        faults.zero_()
        length.fill_(65)
        replay()
        self.assertEqual(meta.row_req_pool_indices.tolist(), [0, 0])
        self.assertEqual(meta.sequence_lengths.tolist(), [1, 1])
        self.assertEqual(faults.tolist(), [0, 1, 0])

        faults.zero_()
        request.fill_(3)
        replay()
        self.assertEqual(faults.tolist(), [1, 0, 0])
        ids = torch.tensor([1, 2], device=device)
        live = torch.tensor([1, 2], device=device)
        self.assertEqual(mark_copy_lengths(faults, ids, live).tolist(), [-2, -3])
        self.assertEqual(faults.tolist(), [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
