"""CPU unit tests for the DCP packed read (C1 + D2v2 + admission + reserve).

1. Layout: ``remap_topk_to_packed`` (the tensor form the indexer remap runs)
   must be element-identical to ``packed_row_of`` (the per-position reference)
   for every prefix length / dcp size / chunk count combination probed,
   including the -1 pad sentinels and the extend tail.
2. Admission: the per-forward planner selects packed, position-ordered,
   or query gathering before any layer reads the plan.
3. Chunked gather protocol: ``dcp_issue_gather_chunks`` must order every
   sub-collective's completion before the caller consumes the prefix or
   records its ready event, and chunks == 1 must stay synchronous.
4. Reserve: ``runtime_gather_reserve_bytes`` sizes the headroom the KV pool
   leaves free for the packed read and the two prefetch slots.

Usage:
    python -m pytest test_dcp_packed_read.py -v
    python test_dcp_packed_read.py
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu import dcp_extend_gather
from sglang.srt.hardware_backend.npu.dcp_extend_gather import (
    DcpExtendGatherPlan,
    NPUDecodeContextParallelMetadata,
    build_dcp_extend_gather_plan,
    dcp_issue_gather_chunks,
    dcp_packed_kv_lens,
)
from sglang.srt.layers.dcp.layout import (
    DcpPackedReadPlan,
    plan_dcp_packed_read,
    remap_topk_to_packed,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def packed_row_of(pos: int, plan: DcpPackedReadPlan) -> int:
    """Independent scalar oracle for the packed row remapping."""
    if pos < 0:
        return pos
    if pos < plan.prefix_len:
        c = plan.dcp_size
        b = plan.interleave_size
        block, offset = divmod(pos, b)
        i = block // c * b + offset
        r = block % c
        if plan.chunks == 1:
            return r * plan.send_rows + i
        q, rem = divmod(plan.send_rows, plan.chunks)
        n = plan.chunks
        if i < (n - 1) * q:
            k = i // q
            j = i - k * q
            sk = q
        else:
            k = n - 1
            j = i - (n - 1) * q
            sk = q + rem
        return c * (k * q) + r * sk + j
    return plan.gathered_rows + (pos - plan.prefix_len)


class TestPackedRowOf(unittest.TestCase):
    def test_remap_reads_page_interleaved_collective_output(self):
        for prefix_len, dcp_size, interleave in (
            (65, 2, 1),
            (300, 4, 4),
            (2048, 16, 128),
            (2049, 16, 128),
            (2175, 16, 128),
            (6007, 16, 128),
        ):
            extend_len = 11
            plan = plan_dcp_packed_read(prefix_len, extend_len, dcp_size, interleave)
            # Build each rank's actual send rows by streaming each page run
            # to its owner. Distinct position tags catch wrong reads or padding.
            sends = [[] for _ in range(dcp_size)]
            for page, start in enumerate(range(0, prefix_len, interleave)):
                sends[page % dcp_size].extend(
                    range(start, min(start + interleave, prefix_len))
                )
            self.assertEqual(plan.local_lens, tuple(map(len, sends)))
            self.assertEqual(plan.send_rows, max(map(len, sends)))
            for send in sends:
                send.extend([-99] * (plan.send_rows - len(send)))
            for chunks in {1, plan.chunks}:
                with self.subTest(
                    prefix_len=prefix_len, chunks=chunks, interleave=interleave
                ):
                    plan = plan._replace(chunks=chunks)
                    chunk_size, remainder = divmod(plan.send_rows, chunks)
                    packed = []
                    for chunk in range(chunks):
                        start = chunk * chunk_size
                        end = start + chunk_size
                        if chunk == chunks - 1:
                            end += remainder
                        for send in sends:
                            packed.extend(send[start:end])
                    expected = torch.arange(prefix_len + extend_len, dtype=torch.int32)
                    packed.extend(range(prefix_len, prefix_len + extend_len))
                    packed = torch.tensor(packed, dtype=expected.dtype)
                    rows = remap_topk_to_packed(expected.unsqueeze(0), plan).flatten()
                    self.assertTrue(torch.equal(packed[rows.long()], expected))
                    self.assertEqual(
                        rows.tolist(),
                        [packed_row_of(p, plan) for p in expected.tolist()],
                    )


class TestRemapTopkToPacked(unittest.TestCase):
    def test_tensor_matches_scalar(self):
        gen = torch.Generator().manual_seed(0)
        for prefix_len, extend_len, dcp_size in [(64, 16, 2), (67, 5, 8), (300, 40, 4)]:
            plan = plan_dcp_packed_read(prefix_len, extend_len, dcp_size)
            for chunks in {1, plan.chunks}:
                mine = plan._replace(chunks=chunks)
                tokens, k = 7, 5
                # Random positions in [-1, prefix+extend): -1 pads stay -1.
                pos = torch.randint(
                    -1, prefix_len + extend_len, (tokens, k), generator=gen
                )
                remapped = remap_topk_to_packed(pos, mine)
                ref = torch.tensor(
                    [[packed_row_of(int(p), mine) for p in row] for row in pos.tolist()]
                )
                self.assertTrue(torch.equal(remapped, ref))

    def test_negative_sentinels_pass_through(self):
        plan = plan_dcp_packed_read(64, 16, 4)
        pos = torch.tensor([[-1, -1, 0, 65, 79]])
        out = remap_topk_to_packed(pos, plan)
        self.assertEqual(out[0, :2].tolist(), [-1, -1])
        self.assertEqual(int(out[0, 2]), packed_row_of(0, plan))
        self.assertEqual(int(out[0, 3]), packed_row_of(65, plan))
        self.assertEqual(int(out[0, 4]), packed_row_of(79, plan))


class TestChunkCountSeam(unittest.TestCase):
    def test_configured_chunks_reach_plan_and_remap(self):
        positions = torch.arange(80, dtype=torch.int32).unsqueeze(0)
        for chunks in (0, 1, 2, 4, 8, 16, 32):
            with (
                self.subTest(chunks=chunks),
                envs.SGLANG_NPU_DCP_GATHER_CHUNKS.override(chunks),
            ):
                plan = plan_dcp_packed_read(64, 16, 4)
                self.assertEqual(plan.chunks, max(1, min(chunks, 16)))
                self.assertEqual(
                    remap_topk_to_packed(positions, plan).flatten().tolist(),
                    [packed_row_of(p, plan) for p in range(80)],
                )


class TestPlanSizes(unittest.TestCase):
    def test_sizes(self):
        plan = plan_dcp_packed_read(100, 10, 4)
        self.assertEqual(plan.send_rows, 25)
        self.assertEqual(plan.gathered_rows, 100)
        self.assertEqual(plan.rows, 110)
        plan = plan_dcp_packed_read(101, 10, 4)
        self.assertEqual(plan.send_rows, 26)
        self.assertEqual(plan.gathered_rows, 104)
        self.assertEqual(plan.rows, 114)

    def test_chunks_clamped_to_send_rows(self):
        plan = plan_dcp_packed_read(2, 1, 4)  # send_rows=1 < any chunk count
        self.assertEqual(plan.chunks, 1)


class TestPackedReadAdmission(unittest.TestCase):
    def _plan(
        self,
        prefix_lens,
        extend_lens,
        *,
        crop_free=True,
        prefill_cp=False,
        mode_extend=True,
    ):
        metadata = NPUDecodeContextParallelMetadata(extend_crop_free=crop_free)
        batch = SimpleNamespace(
            attn_dcp_metadata=metadata,
            extend_prefix_lens_cpu=prefix_lens,
            extend_seq_lens_cpu=extend_lens,
            forward_mode=SimpleNamespace(
                is_extend=lambda: mode_extend, is_target_verify=lambda: False
            ),
        )
        with (
            patch.object(
                dcp_extend_gather,
                "get_parallel",
                return_value=SimpleNamespace(dcp_size=4, dcp_rank=0),
            ),
            patch.object(
                dcp_extend_gather, "dsa_use_prefill_cp", return_value=prefill_cp
            ),
        ):
            metadata.extend_gather_plan = build_dcp_extend_gather_plan(
                batch, interleave_size=128, device=torch.device("cpu")
            )
        return batch

    def test_single_request_uses_page_interleave_without_permutation_plan(self):
        with patch.object(
            dcp_extend_gather, "plan_dcp_extend_gather"
        ) as build_permutation:
            batch = self._plan([2049], [10])
        build_permutation.assert_not_called()
        plan = batch.attn_dcp_metadata.extend_gather_plan
        self.assertIsInstance(plan, DcpPackedReadPlan)
        self.assertEqual(
            (plan.interleave_size, plan.local_lens), (128, (513, 512, 512, 512))
        )
        lens = dcp_packed_kv_lens(batch, plan, torch.device("cpu"))
        self.assertEqual(lens.tolist(), [plan.rows])
        self.assertIs(dcp_packed_kv_lens(batch, plan, torch.device("cpu")), lens)

    def test_multi_request_short_prefix_and_no_prefix_use_position_order(self):
        for prefixes, extends, crop_free in (
            ([4096, 4096], [10, 5], True),
            ([1024], [10], False),
            ([0], [10], True),
        ):
            with self.subTest(prefixes=prefixes, extends=extends, crop_free=crop_free):
                batch = self._plan(prefixes, extends, crop_free=crop_free)
                self.assertIsInstance(
                    batch.attn_dcp_metadata.extend_gather_plan, DcpExtendGatherPlan
                )

    def test_prefill_cp_non_extend_and_missing_lengths_skip_kv_gather(self):
        for batch in (
            self._plan([4096], [10], prefill_cp=True),
            self._plan([4096], [10], mode_extend=False),
            self._plan(None, [10]),
            self._plan([4096], None),
        ):
            self.assertIsNone(batch.attn_dcp_metadata.extend_gather_plan)


class _DelayedGroup:
    """Stands in for the dcp GroupCoordinator: two fake ranks whose gathered
    bytes land only on wait() -- the protocol the ready event relies on."""

    device_group = None

    def __init__(self):
        self.waited = 0

    def all_gather_into_tensor(self, out, send):
        out.copy_(torch.cat([send, send + 100]))


def _delayed_async(group):
    def impl(out, send, **kwargs):
        def wait():
            group.waited += 1
            group.all_gather_into_tensor(out, send)

        return SimpleNamespace(wait=wait)

    return impl


class TestPackedGatherCompletion(unittest.TestCase):
    def test_chunked_output_is_ready_for_inline_read_or_ready_event(self):
        group = _DelayedGroup()
        out = torch.full((10, 1), -777)
        send = torch.arange(5).view(-1, 1)
        plan = SimpleNamespace(dcp_size=2, send_rows=5, gathered_rows=10, chunks=3)
        with patch("torch.distributed.all_gather_into_tensor", _delayed_async(group)):
            dcp_issue_gather_chunks(group, out, send, plan)
        expected = torch.tensor([0, 100, 1, 101, 2, 3, 4, 102, 103, 104]).view(-1, 1)
        self.assertTrue(torch.equal(out, expected))
        self.assertEqual(group.waited, 3)

    def test_single_chunk_preserves_synchronous_path(self):
        group = _DelayedGroup()
        out = torch.empty((10, 1), dtype=torch.int64)
        send = torch.arange(5).view(-1, 1)
        plan = SimpleNamespace(dcp_size=2, send_rows=5, gathered_rows=10, chunks=1)
        dcp_issue_gather_chunks(group, out, send, plan)
        self.assertTrue(torch.equal(out, torch.cat([send, send + 100])))
        self.assertEqual(group.waited, 0)


class TestRuntimeReserve(unittest.TestCase):
    def reserve(self, *, kv_element_size=2, dcp=16, context_tokens=1048576):
        layer = SimpleNamespace(
            use_dsa=True,
            o_proj=SimpleNamespace(output_size=7168),
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            w_vc=torch.empty(1, dtype=torch.bfloat16),
        )
        parallel = SimpleNamespace(attn_tp_size=16, dcp_size=dcp, moe_ep_size=1)
        with patch.object(dcp_extend_gather, "get_parallel", return_value=parallel):
            return dcp_extend_gather.runtime_gather_reserve_bytes(
                SimpleNamespace(modules=lambda: [layer]),
                8192,
                context_tokens=context_tokens,
                kv_element_size=kv_element_size,
            )

    def test_dcp_size_not_attention_tp_sizes_prefix_shards(self):
        # TP16/DCP2 must reserve each rank's DCP-half prefix send, not a
        # TP-sixteenth: using attn_tp_size here under-reserves the gather.
        self.assertGreater(self.reserve(dcp=2), self.reserve(dcp=16))

    def test_reserve_covers_two_padded_slots_and_local_sends(self):
        context = 2048
        kv_row_bytes = (512 + 64) * 2
        staging = 2 * 8192 * 7168 * 2
        packed = 2 * (context + 15 * 128) * kv_row_bytes
        sends = 4 * 128 * kv_row_bytes
        self.assertEqual(self.reserve(context_tokens=context), staging + packed + sends)
        self.assertEqual(
            self.reserve(context_tokens=context, kv_element_size=4),
            staging + 2 * (packed + sends),
        )


if __name__ == "__main__":
    unittest.main()
