"""SGLANG_TP_BROADCAST_TOPK: ranks that share a token batch use rank 0's routes."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.kernels.spec import KernelBackend
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.topk import (
    BypassedTopKOutput,
    PackedTopKOutput,
    StandardTopKOutput,
    StandardTopKOutputPacked,
    TopK,
    TopKConfig,
    maybe_broadcast_topk_output,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _TwoRankGroup:
    """Plays both ranks: rank 0 sends on call 0, rank 1 receives on later calls."""

    def __init__(self, world_size=2, rank_in_group=0):
        self.world_size = world_size
        self.rank_in_group = rank_in_group
        self.sent = None
        self.calls = 0

    def broadcast(self, input_, src=0):
        assert src == 0
        self.calls += 1
        if self.rank_in_group == src:
            self.sent = input_.clone()
        else:
            assert self.sent is not None
            input_.copy_(self.sent)
        return input_


class _NoBroadcastGroup:
    def __init__(self, world_size):
        self.world_size = world_size
        self.rank_in_group = 0

    def broadcast(self, input_, src=0):
        raise AssertionError("this group must not broadcast TopK routes")


def _ids(rows, dtype, offset=0):
    return torch.tensor(rows, dtype=torch.int64).add(offset).to(dtype)


def _local_routes():
    return (
        StandardTopKOutput(
            torch.tensor([[0.6, 0.4]]), _ids([[2, 0]], torch.int32), None
        ),
        StandardTopKOutput(
            torch.tensor([[0.4, 0.6]]), _ids([[0, 2]], torch.int32), None
        ),
    )


class TestTpBroadcastTopK(CustomTestCase):
    def _topology(
        self,
        *,
        tp_group,
        moe_tp_group,
        moe_ep_group=None,
        tp_size=2,
        moe_ep_size=1,
        moe_dp_size=1,
        attn_cp_size=1,
        scattered=False,
        dp_attention=False,
        enabled=True,
        initialized=True,
    ):
        stack = ExitStack()
        stack.enter_context(envs.SGLANG_TP_BROADCAST_TOPK.override(enabled))
        stack.enter_context(
            patch("torch.distributed.is_initialized", return_value=initialized)
        )
        stack.enter_context(
            patch.object(
                topk_module,
                "is_moe_input_scattered_across_dp_ranks",
                return_value=scattered,
            )
        )
        stack.enter_context(
            patch.object(
                topk_module,
                "is_dp_attention_enabled",
                return_value=dp_attention,
            )
        )
        if moe_ep_group is None:
            moe_ep_group = SimpleNamespace(world_size=moe_ep_size)
        attn_tp_size = tp_size // attn_cp_size
        stack.enter_context(
            get_parallel().override(
                tp_size=tp_size,
                tp_rank=0,
                attn_tp_size=attn_tp_size,
                attn_tp_rank=0,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_cp_size=attn_cp_size,
                attn_cp_rank=0,
                moe_ep_size=moe_ep_size,
                moe_ep_rank=0,
                moe_dp_size=moe_dp_size,
                moe_tp_size=tp_size // moe_ep_size // moe_dp_size,
                tp_group=tp_group,
                moe_tp_group=moe_tp_group,
                attn_tp_group=SimpleNamespace(world_size=attn_tp_size),
                attn_cp_group=SimpleNamespace(world_size=attn_cp_size),
                moe_ep_group=moe_ep_group,
            )
        )
        return stack

    def _assert_bit_equal(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        torch.testing.assert_close(
            actual.contiguous().view(torch.uint8),
            expected.contiguous().view(torch.uint8),
        )

    def _assert_broadcast_in_place(self, rank0, rank1):
        expected = {
            name: tensor.clone()
            for name, tensor in rank0._asdict().items()
            if name != "router_logits"
        }
        group = _TwoRankGroup()
        with self._topology(tp_group=group, moe_tp_group=group):
            for rank, local in enumerate((rank0, rank1)):
                group.rank_in_group = rank
                pointers = {name: getattr(local, name).data_ptr() for name in expected}
                synced = maybe_broadcast_topk_output(local)
                self.assertIs(synced, local)
                self.assertEqual(group.calls, rank + 1)
                for name, value in expected.items():
                    tensor = getattr(synced, name)
                    self.assertEqual(tensor.data_ptr(), pointers[name], (rank, name))
                    self._assert_bit_equal(tensor, value)

    def test_rank_routes_match_rank_zero_bit_exactly(self):
        """Rank 1 gets rank 0's routing tensors with no rounding or truncation."""
        packed_rank0 = torch.tensor([[-(2**31), 7], [2**31 - 1, -5]], dtype=torch.int32)
        packed_rank1 = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        for weight_dtype in (torch.float32, torch.bfloat16, torch.float16):
            for id_dtype in (torch.int32, torch.int64):
                # Ids above 2**32 show that int64 is not truncated to int32.
                offset = 2**40 if id_dtype == torch.int64 else 0
                rank0 = StandardTopKOutput(
                    topk_weights=torch.tensor(
                        [[0.7, 0.3], [1 / 3, float("nan")]], dtype=weight_dtype
                    ),
                    topk_ids=_ids([[1, 3], [0, -1]], id_dtype, offset),
                    router_logits=torch.zeros((2, 4)),
                )
                rank1 = StandardTopKOutput(
                    topk_weights=torch.tensor(
                        [[0.3, 0.7], [-2.0, 0.0]], dtype=weight_dtype
                    ),
                    topk_ids=_ids([[3, 1], [2, 0]], id_dtype),
                    router_logits=torch.ones((2, 4)),
                )
                packed0 = StandardTopKOutputPacked(*rank0, packed_rank0.clone())
                packed1 = StandardTopKOutputPacked(
                    rank1.topk_weights.clone(),
                    rank1.topk_ids.clone(),
                    rank1.router_logits,
                    packed_rank1.clone(),
                )
                with self.subTest("standard", weights=weight_dtype, ids=id_dtype):
                    self._assert_broadcast_in_place(rank0, rank1)
                with self.subTest(
                    "standard_packed", weights=weight_dtype, ids=id_dtype
                ):
                    self._assert_broadcast_in_place(packed0, packed1)

        with self.subTest("packed"):
            self._assert_broadcast_in_place(
                PackedTopKOutput(packed_rank0, None),
                PackedTopKOutput(packed_rank1, None),
            )

    def test_strided_routes_sync_into_original_views(self):
        rank0 = StandardTopKOutput(
            torch.tensor([[0.75, -0.0], [0.25, 1.0]]).t(),
            _ids([[1, 2], [3, 0]], torch.int64, offset=2**40).t(),
            None,
        )
        weights = torch.full((2, 4), -1.0)
        ids = torch.full((2, 4), -1, dtype=torch.int64)
        rank1 = StandardTopKOutput(weights[:, 1::2], ids[:, 1::2], None)
        for out in (rank0, rank1):
            self.assertFalse(out.topk_weights.is_contiguous())
            self.assertFalse(out.topk_ids.is_contiguous())

        self._assert_broadcast_in_place(rank0, rank1)
        for storage, source in ((weights, rank0.topk_weights), (ids, rank0.topk_ids)):
            self._assert_bit_equal(storage[:, 1::2], source)
            self.assertTrue(torch.all(storage[:, ::2] == -1))

    def test_routes_sync_over_the_group_that_sums_the_same_tokens(self):
        """TP+EP sums EP peers too; a MoE-DP replica holds its own tokens."""
        out = StandardTopKOutput(
            torch.ones((1, 2)), torch.zeros((1, 2), dtype=torch.int32), None
        )
        tp_group = _TwoRankGroup(world_size=4)
        with self._topology(
            tp_group=tp_group,
            moe_tp_group=_NoBroadcastGroup(world_size=2),
            tp_size=4,
            moe_ep_size=2,
        ):
            maybe_broadcast_topk_output(out)
        self.assertEqual(tp_group.calls, 1)

        moe_tp_group = _TwoRankGroup()
        with self._topology(
            tp_group=_NoBroadcastGroup(world_size=4),
            moe_tp_group=moe_tp_group,
            tp_size=4,
            moe_dp_size=2,
        ):
            maybe_broadcast_topk_output(out)
        self.assertEqual(moe_tp_group.calls, 1)

        moe_ep_group = _TwoRankGroup()
        with self._topology(
            tp_group=_NoBroadcastGroup(world_size=4),
            moe_tp_group=_NoBroadcastGroup(world_size=1),
            moe_ep_group=moe_ep_group,
            tp_size=4,
            moe_dp_size=2,
            moe_ep_size=2,
        ):
            maybe_broadcast_topk_output(out)
        self.assertEqual(moe_ep_group.calls, 1)

    def test_odd_offset_int64_and_zero_topk_width(self):
        """m=1 odd-k int64 alignment and k=0 empty width must not fail."""
        rank0 = StandardTopKOutput(
            torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float32),
            _ids([[4, 1, 7]], torch.int64, offset=2**40),
            None,
        )
        rank1 = StandardTopKOutput(
            torch.tensor([[0.1, 0.6, 0.3]], dtype=torch.float32),
            _ids([[0, 2, 3]], torch.int64),
            None,
        )
        self._assert_broadcast_in_place(rank0, rank1)

        empty_k = StandardTopKOutput(
            torch.empty((2, 0), dtype=torch.float32),
            torch.empty((2, 0), dtype=torch.int32),
            None,
        )
        with self._topology(
            tp_group=_NoBroadcastGroup(world_size=2),
            moe_tp_group=_NoBroadcastGroup(world_size=2),
        ):
            self.assertIs(maybe_broadcast_topk_output(empty_k), empty_k)

    def test_bypassed_to_standard_broadcasts_materialized_routes(self):
        rank0, rank1 = _local_routes()
        bypassed0 = BypassedTopKOutput(
            hidden_states=torch.ones((1, 4)),
            raw_router_logits=torch.ones((1, 4)),
            topk_config=TopKConfig(top_k=2),
        )
        bypassed1 = BypassedTopKOutput(
            hidden_states=torch.ones((1, 4)),
            raw_router_logits=torch.ones((1, 4)),
            topk_config=TopKConfig(top_k=2),
        )
        group = _TwoRankGroup()
        with (
            self._topology(tp_group=group, moe_tp_group=group),
            patch.object(topk_module, "select_experts", side_effect=[rank0, rank1]),
        ):
            group.rank_in_group = 0
            out0 = bypassed0.to_standard()
            group.rank_in_group = 1
            out1 = bypassed1.to_standard()
        self.assertEqual(group.calls, 2)
        self._assert_bit_equal(out0.topk_ids, rank0.topk_ids)
        self._assert_bit_equal(out1.topk_ids, rank0.topk_ids)
        self._assert_bit_equal(out1.topk_weights, rank0.topk_weights)

    def test_no_broadcast_when_disabled_unsafe_or_unneeded(self):
        """Off by default; never across different token batches or empty ones."""
        self.assertFalse(envs.SGLANG_TP_BROADCAST_TOPK.default)
        out = StandardTopKOutput(
            torch.ones((2, 2)), torch.zeros((2, 2), dtype=torch.int32), None
        )
        empty = StandardTopKOutput(
            torch.ones((0, 2)), torch.zeros((0, 2), dtype=torch.int32), None
        )
        bypassed = BypassedTopKOutput(
            hidden_states=torch.ones((2, 4)),
            raw_router_logits=torch.ones((2, 4)),
            topk_config=TopKConfig(top_k=2),
        )
        two_ranks = _NoBroadcastGroup(world_size=2)
        one_rank = _NoBroadcastGroup(world_size=1)
        cases = {
            "disabled": (out, {"tp_group": two_ranks, "enabled": False}),
            "uninitialized": (out, {"tp_group": two_ranks, "initialized": False}),
            "scattered_across_dp": (out, {"tp_group": two_ranks, "scattered": True}),
            "dp_attention": (out, {"tp_group": two_ranks, "dp_attention": True}),
            "attn_cp": (out, {"tp_group": two_ranks, "attn_cp_size": 2}),
            "single_rank": (out, {"tp_group": one_rank, "tp_size": 1}),
            "zero_tokens": (empty, {"tp_group": two_ranks}),
            "bypassed": (bypassed, {"tp_group": two_ranks}),
        }
        for name, (topk_output, topology) in cases.items():
            with (
                self.subTest(name),
                self._topology(moe_tp_group=topology["tp_group"], **topology),
            ):
                self.assertIs(maybe_broadcast_topk_output(topk_output), topk_output)

    def test_mixed_moe_dp_and_ep_warns_once_and_preserves_routes(self):
        warn = topk_module._warn_no_topk_broadcast_group
        warn.cache_clear()
        self.addCleanup(warn.cache_clear)
        out, _ = _local_routes()
        weights = out.topk_weights.clone()
        ids = out.topk_ids.clone()
        with (
            self._topology(
                tp_group=_NoBroadcastGroup(world_size=8),
                moe_tp_group=_NoBroadcastGroup(world_size=2),
                tp_size=8,
                moe_dp_size=2,
                moe_ep_size=2,
            ),
            self.assertLogs(topk_module.logger, level="WARNING") as logs,
        ):
            for _ in range(2):
                self.assertIs(maybe_broadcast_topk_output(out), out)
                self._assert_bit_equal(out.topk_weights, weights)
                self._assert_bit_equal(out.topk_ids, ids)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("moe_dp_size > 1", logs.records[0].getMessage())

    def test_topk_module_call_broadcasts_once_for_any_backend(self):
        """The same router reads the flag on every call, including explicit backends."""
        rank0, rank1 = _local_routes()
        group = _TwoRankGroup()
        inputs = (torch.ones((1, 4)), torch.ones((1, 4)))
        with self._topology(tp_group=group, moe_tp_group=group, enabled=False):
            router = TopK(
                top_k=2,
                layer_id=0,
                is_draft=True,
                shared_experts=SharedExpertsConfig(),
            )
            with patch.object(router, "forward_native", return_value=rank1):
                self.assertIs(router(*inputs, backend=KernelBackend.TORCH), rank1)
            self.assertEqual(group.calls, 0)

            with envs.SGLANG_TP_BROADCAST_TOPK.override(True):
                for rank, local in enumerate((rank0, rank1)):
                    group.rank_in_group = rank
                    with patch.object(router, "forward_native", return_value=local):
                        synced = router(*inputs, backend=KernelBackend.TORCH)
                    self.assertEqual(group.calls, rank + 1)
                    self._assert_bit_equal(synced.topk_ids, rank0.topk_ids)
                    self._assert_bit_equal(synced.topk_weights, rank0.topk_weights)

    def test_qwen_skips_smallm_when_broadcast_enabled(self):
        maybe_stub_sgl_kernel()
        try:
            from sglang.srt.models import qwen2_moe
        except (ImportError, OSError) as exc:
            self.skipTest(f"Qwen2 MoE unavailable on CPU: {exc}")

        rank0, rank1 = _local_routes()
        group = _TwoRankGroup()
        hidden_states = torch.ones((1, 4))

        def check_routes(states, routes):
            self.assertIs(states, hidden_states)
            self._assert_bit_equal(routes.topk_ids, rank0.topk_ids)
            self._assert_bit_equal(routes.topk_weights, rank0.topk_weights)

        router0 = TopK(
            top_k=2,
            layer_id=0,
            is_draft=True,
            shared_experts=SharedExpertsConfig(),
        )
        block = SimpleNamespace(
            enable_shared_expert_fusion=False,
            gate=Mock(return_value=(torch.ones((1, 4)), None)),
            topk=router0,
            experts=Mock(side_effect=check_routes),
        )
        smallm = Mock(side_effect=AssertionError("smallm must not run"))
        with (
            self._topology(tp_group=group, moe_tp_group=group),
            patch.object(qwen2_moe, "_use_aiter", True),
            patch.object(qwen2_moe, "_smallm_router_topk_output", smallm),
            patch.object(router0, "forward_native", side_effect=[rank0, rank1]),
        ):
            for rank in (0, 1):
                group.rank_in_group = rank
                qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts(
                    block, hidden_states
                )
                self.assertEqual(group.calls, rank + 1)
                self.assertEqual(block.experts.call_count, rank + 1)
        smallm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
