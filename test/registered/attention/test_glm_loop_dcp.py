"""GLM DCP ownership, union softmax and PD regression tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.common.dcp.plan import build_glm_dcp_token_transfer_plan
from sglang.srt.disaggregation.common.peer import PeerLayout
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import glm_loop_dcp as dcp
from sglang.srt.mem_cache import memory_pool as pools
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-large")

CUDA = torch.cuda.is_available()
SM90 = CUDA and torch.cuda.get_device_capability()[0] == 9


class TestGLMLoopDCP(CustomTestCase):
    def test_owner_order_padding_and_cycle_metadata(self):
        slots = torch.tensor([[9, 2, 7, -1, 4], [-1] * 5], dtype=torch.int32)
        original = slots.clone()
        for size in (2, 4, 8):
            for rank in range(size):
                local, counts = dcp.compact_owner_slots(slots, size, rank)
                expected = slots[0][(slots[0] >= 0) & (slots[0] % size == rank)] // size
                torch.testing.assert_close(local[0, : len(expected)], expected)
                self.assertEqual(counts.tolist(), [len(expected), 0])
                self.assertTrue((local[0, len(expected) :] == -1).all())
                self.assertTrue((local[1] == -1).all())
        torch.testing.assert_close(slots, original)
        for size, rank in ((0, 0), (2, -1), (2, 2)):
            with self.assertRaises(ValueError):
                dcp.owner_slots(slots, size, rank)
        ordinary = SimpleNamespace(
            loop_force_mla=True,
            loop_prefix_layer_id=26,
            loop_window=128,
            loop_current_bank=object(),
        )
        target = SimpleNamespace(loop_split_decode=False)
        dcp.configure_attention(
            SimpleNamespace(
                dcp_size=2,
                attn_mqa=ordinary,
                attn_mqa_for_dcp_decode=target,
            )
        )
        self.assertEqual(vars(target), dict(vars(ordinary), loop_split_decode=False))

    def test_union_softmax_preserves_overlap_and_empty_owners(self):
        torch.manual_seed(104)
        q = torch.randn(3, 4, 16)
        ka, kb = torch.randn(17, 16), torch.randn(17, 16)
        a = torch.tensor([[4, 1, 8], [1, -1, -1], [-1] * 3])
        b = torch.tensor([[4, 5], [1, 2], [-1, -1]])

        def attention(kv, slots):
            keys = kv[slots.clamp(min=0)]
            scores = (torch.einsum("rhd,rkd->rhk", q, keys) / 4).masked_fill(
                (slots < 0)[:, None],
                -torch.inf,
            )
            return (
                torch.einsum(
                    "rhk,rkd->rhd", torch.nan_to_num(scores.softmax(-1)), keys
                ),
                torch.logsumexp(scores, -1) / np.log(2),
            )

        reference = attention(
            torch.cat([ka, kb]),
            torch.cat([a, torch.where(b >= 0, b + 17, -1)], -1),
        )
        for size in (2, 4, 8):
            partials = [
                dcp.merge_partials(
                    attention(ka[rank::size], dcp.owner_slots(a, size, rank)),
                    attention(kb, dcp.window_owner_slots(b, rank)),
                )
                for rank in range(size)
            ]
            output = partials[0]
            for partial in partials[1:]:
                output = dcp.merge_partials(output, partial)
            for actual, expected in zip(output, reference):
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
            self.assertTrue(torch.isfinite(output[0]).all())
            self.assertTrue(torch.isneginf(output[1][-1]).all())

    def test_pd_destination_ownership_and_replicated_draft(self):
        src, dst = np.array([7, 3]), np.array([11, 6, 9])
        source = np.array([28, 29, 30, 31, 12, 13, 14])
        destination = np.array([24, 25, 26, 27, 36, 37, 38])
        for size in (2, 4, 8):
            received = []
            for rank in range(size):
                plan = build_glm_dcp_token_transfer_plan(
                    src,
                    dst,
                    physical_page_size=4,
                    dcp_size=size,
                    dcp_rank=rank,
                    decode_prefix_len=4,
                    num_kv_tokens=7,
                )
                owned = destination % size == rank
                np.testing.assert_array_equal(
                    plan.target_src_token_indices, source[owned]
                )
                np.testing.assert_array_equal(
                    plan.target_dst_token_indices, destination[owned] // size
                )
                np.testing.assert_array_equal(plan.draft_src_token_indices, source)
                np.testing.assert_array_equal(plan.draft_dst_token_indices, destination)
                received.extend(plan.target_src_token_indices)
            self.assertEqual(sorted(received), sorted(source))

    def test_pd_draft_page_width_and_complete_copy(self):
        manager = SimpleNamespace(
            is_mla_backend=True,
            attn_tp_size=16,
            kv_args=SimpleNamespace(
                page_size=64,
                num_draft_entries=1,
                kv_item_lens=[73728, 73728],
                state_types=[StateType.SWA],
            ),
        )
        plan = SimpleNamespace(
            draft_src_token_indices=np.arange(1024),
            draft_dst_token_indices=np.arange(1024) + 2048,
        )
        with envs.SGLANG_GLM_LOOP_DCP.override(True):
            for size in (2, 4, 8):
                widths = CommonKVManager.prepare_dcp_token_item_lens(
                    manager,
                    [73728, 73728],
                    size,
                    draft_rows_collapsed=False,
                )
                self.assertEqual(widths, [1152, 1152])
                copies, slices = MooncakeKVManager._dcp_draft_plan(
                    manager,
                    plan=plan,
                    draft_entries=[1],
                    token_bytes=widths,
                    mapped_kv_item_lens=[73728, 73728],
                    layout=PeerLayout(
                        tp_rank=0,
                        attn_tp_size=16 // size,
                        kv_item_len=73728,
                        state_item_lens=[],
                        state_dim_per_tensor=[],
                        kv_layer_ids=[],
                        state_layer_ids=[],
                        dcp_size=size,
                    ),
                    src_keys=[0, 1],
                    dst_keys=[2, 3],
                )
                self.assertFalse(slices)
                self.assertEqual(len(copies), 1)
                self.assertEqual(copies[0].token_bytes, 1152)
                np.testing.assert_array_equal(copies[0].units, [[0, 2048, 1024]])

    @unittest.skipUnless(CUDA, "GPU KV pool")
    def test_full_pool_sharding_and_replicated_draft_geometry(self):
        from sglang.kernels.ops.kvcache import mla_buffer

        slots = torch.arange(33, device="cuda")
        nope = slots[:, None].expand(33, 512).to(torch.bfloat16).contiguous()
        rope = (slots[:, None] + 100).expand(33, 64).to(torch.bfloat16).contiguous()
        for rank in range(4):
            parallel = SimpleNamespace(
                attn_dcp_size=4, attn_dcp_rank=rank, dcp_enabled=True
            )
            with patch.object(pools, "get_parallel", return_value=parallel):
                draft = pools.DSATokenToKVPool(
                    128,
                    page_size=64,
                    dtype=torch.bfloat16,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    layer_num=1,
                    device="cuda",
                    index_head_dim=128,
                    enable_memory_saver=False,
                    kv_cache_dim=576,
                    dcp_replicated=True,
                    index_page_size=64,
                )
                self.assertFalse(draft.rows_are_dcp_collapsed)
                self.assertEqual(draft.index_page_size, 64)
                self.assertEqual(
                    draft.index_bytes_per_token * draft.index_page_size, 8448
                )
            with patch.object(mla_buffer, "get_parallel", return_value=parallel):
                for replicated in (False, True):
                    pool = pools.MLATokenToKVPool(
                        size=64,
                        page_size=64,
                        dtype=torch.bfloat16,
                        kv_lora_rank=512,
                        qk_rope_head_dim=64,
                        layer_num=1,
                        device="cuda",
                        enable_memory_saver=False,
                        dcp_replicated=replicated,
                    )
                    buffer = pool.get_key_buffer(0)
                    pool._scatter_mla_rows(buffer, slots, nope, rope)
                    selected = (
                        slots[slots > 0]
                        if replicated
                        else slots[(slots > 0) & (slots % 4 == rank)]
                    )
                    locations = selected if replicated else selected // 4
                    torch.testing.assert_close(
                        buffer[locations, 0],
                        torch.cat([nope[selected], rope[selected]], -1),
                    )
                    if replicated:
                        self.assertTrue((buffer[0] == 0).all())

    @unittest.skipUnless(CUDA, "CUDA graph")
    def test_graph_replay_uses_updated_slots_and_lse(self):
        slots = torch.tensor([[4, 3, 9, -1]], dtype=torch.int32, device="cuda")
        a, b = [
            torch.randn(1, 8, 512, device="cuda", dtype=torch.bfloat16)
            for _ in range(2)
        ]
        la, lb = [torch.randn(1, 8, device="cuda") for _ in range(2)]
        for _ in range(3):
            dcp.compact_owner_slots(slots, 4, 1)
            dcp.merge_partials((a, la), (b, lb))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            local, counts = dcp.compact_owner_slots(slots, 4, 1)
            output = dcp.merge_partials((a, la), (b, lb))
        slots.copy_(torch.tensor([[1, 5, -1, -1]], dtype=torch.int32, device="cuda"))
        la.fill_(-torch.inf)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            local, torch.tensor([[0, 1, -1, -1]], dtype=torch.int32, device="cuda")
        )
        self.assertEqual(counts.item(), 2)
        torch.testing.assert_close(output[0], b)
        torch.testing.assert_close(output[1], lb)

    @unittest.skipUnless(SM90, "Hopper FlashMLA")
    def test_flashmla_owner_partials_against_full_union(self):
        from flash_mla import flash_mla_sparse_fwd

        torch.manual_seed(307)
        q = torch.randn(4, 64, 576, device="cuda", dtype=torch.bfloat16) * 0.2
        ka = torch.randn(512, 1, 576, device="cuda", dtype=torch.bfloat16)
        kb = torch.randn_like(ka)
        a, b = [
            torch.randint(0, 512, (4, 128), device="cuda", dtype=torch.int32)
            for _ in range(2)
        ]
        a[1] = a[3] = b[3] = -1
        a[2, 7:] = -1

        def attention(kv, slots):
            out, _, lse = flash_mla_sparse_fwd(
                q=q,
                kv=kv.contiguous(),
                indices=slots[:, None].contiguous(),
                sm_scale=576**-0.5,
                d_v=512,
                use_legacy=True,
                return_log2_lse=True,
            )
            valid = (slots >= 0).any(-1)
            return torch.where(valid[:, None, None], out, 0), torch.where(
                valid[:, None], lse, -torch.inf
            )

        reference = attention(
            torch.cat([ka, kb]), torch.cat([a, torch.where(b >= 0, b + 512, -1)], -1)
        )
        for size in (2, 4, 8):
            partials = [
                dcp.merge_partials(
                    attention(ka[rank::size], dcp.owner_slots(a, size, rank)),
                    attention(kb, dcp.window_owner_slots(b, rank)),
                )
                for rank in range(size)
            ]
            output = partials[0]
            for partial in partials[1:]:
                output = dcp.merge_partials(output, partial)
            # Local BF16 outputs incur one rounding per bank.
            torch.testing.assert_close(
                output[0].float(), reference[0].float(), atol=0.004, rtol=0.02
            )
            torch.testing.assert_close(output[1], reference[1], atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
