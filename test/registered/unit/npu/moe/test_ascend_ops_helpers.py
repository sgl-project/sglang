"""Unit tests for sglang.srt.layers.moe.token_dispatcher.ascend_ops."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.token_dispatcher.ascend_ops import (
    AscendOpsDispatcher,
    AscendOpsDispatchOutput,
)
from sglang.srt.layers.moe.utils import AscendOpsConfig
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")


def _parallel(tp_size=2, ep_size=2) -> Any:
    return SimpleNamespace(
        tp_group=SimpleNamespace(device_group="tp"),
        moe_ep_group=SimpleNamespace(
            device_group="ep", world_size=ep_size, rank_in_group=0
        ),
        tp_size=tp_size,
        moe_ep_size=ep_size,
    )


def _ops_config(prefill: str) -> Any:
    return AscendOpsConfig(prefill=prefill, ll_dispatch_alg="a", ll_combine_alg="b")


def _runner_config(**overrides) -> Any:
    base = dict(
        num_experts=4,
        num_local_experts=2,
        top_k=2,
        hidden_size=8,
        num_fused_shared_experts=0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class TestDispatchOutputFormat(CustomTestCase):
    def test_format(self):
        out = AscendOpsDispatchOutput(
            hidden_states=torch.zeros(2, 4),
            hidden_states_scale=None,
            topk_weights=None,
            topk_ids=None,
            expert_tokens=None,
            group_list_type=1,
            exec_mode="mc2",
            forward_state="state",
        )
        self.assertEqual(out.format.name, "ASCEND_OPS")


class TestDispatcherInit(CustomTestCase):
    def test_default_prefill(self):
        with patch(
            "sglang.srt.layers.moe.token_dispatcher.ascend_ops.get_parallel",
            return_value=_parallel(),
        ):
            d = AscendOpsDispatcher(
                _runner_config(),
                _ops_config("alltoallv"),
            )
        self.assertEqual(d.num_experts, 4)
        self.assertEqual(d.ep_size, 2)
        self.assertEqual(d.tp_group, "tp")

    def test_allgather_valid(self):
        with patch(
            "sglang.srt.layers.moe.token_dispatcher.ascend_ops.get_parallel",
            return_value=_parallel(tp_size=2, ep_size=2),
        ):
            d = AscendOpsDispatcher(
                _runner_config(num_experts=4, num_local_experts=2),
                _ops_config("allgather"),
            )
        self.assertEqual(d.ep_size, 2)

    def test_allgather_invalid_raises(self):
        with patch(
            "sglang.srt.layers.moe.token_dispatcher.ascend_ops.get_parallel",
            return_value=_parallel(tp_size=4, ep_size=2),
        ):
            with self.assertRaises(ValueError):
                AscendOpsDispatcher(
                    _runner_config(),
                    _ops_config("allgather"),
                )


class TestPadBatch(CustomTestCase):
    def _dispatcher(self):
        d = object.__new__(AscendOpsDispatcher)
        d._pad_buffers = {}
        return d

    def test_pads_and_masks(self):
        d = self._dispatcher()
        hs = torch.ones(2, 4)
        ids = torch.zeros(2, 2, dtype=torch.int64)
        w = torch.ones(2, 2)
        px, pids, pw, mask = d._pad_batch(hs, ids, w, num_tokens=2, padded_bs=4)
        self.assertEqual(px.shape, (4, 4))
        self.assertTrue(mask[:2].all())
        self.assertFalse(mask[2:].any())
        self.assertTrue(torch.equal(px[:2], hs))

    def test_reuse_clears_tail(self):
        d = self._dispatcher()
        hs = torch.ones(4, 4)
        ids = torch.zeros(4, 2, dtype=torch.int64)
        w = torch.ones(4, 2)
        d._pad_batch(hs, ids, w, num_tokens=4, padded_bs=4)
        # next step with fewer live rows clears the stale tail
        px, pids, pw, mask = d._pad_batch(
            torch.ones(2, 4), ids[:2], w[:2], num_tokens=2, padded_bs=4
        )
        self.assertEqual(px[2:].abs().sum().item(), 0)
        self.assertFalse(mask[2:].any())


class TestDispatchLowLatency(CustomTestCase):
    def _dispatcher(self):
        d = object.__new__(AscendOpsDispatcher)
        return d

    def test_over_pad_limit_raises(self):
        d = self._dispatcher()
        hs = torch.zeros(8, 4)
        with patch(
            "sglang.srt.environ.envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get",
            return_value=4,
        ):
            with self.assertRaises(ValueError):
                d._dispatch_low_latency(hs, torch.zeros(8, 2), torch.zeros(8, 2))

    def test_delegates_to_mc2(self):
        d = self._dispatcher()
        hs = torch.zeros(4, 4)
        with (
            patch(
                "sglang.srt.environ.envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get",
                return_value=8,
            ),
            patch.object(
                AscendOpsDispatcher, "_dispatch_mc2", return_value="out"
            ) as mc2,
        ):
            out = d._dispatch_low_latency(hs, torch.zeros(4, 2), torch.zeros(4, 2))
        self.assertEqual(out, "out")
        mc2.assert_called_once()
        self.assertEqual(mc2.call_args.kwargs["padded_bs"], 8)

    def test_no_pad_uses_num_tokens(self):
        d = self._dispatcher()
        hs = torch.zeros(3, 4)
        with (
            patch(
                "sglang.srt.environ.envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get",
                return_value=0,
            ),
            patch.object(
                AscendOpsDispatcher, "_dispatch_mc2", return_value="out"
            ) as mc2,
        ):
            d._dispatch_low_latency(hs, torch.zeros(3, 2), torch.zeros(3, 2))
        self.assertEqual(mc2.call_args.kwargs["padded_bs"], 3)


if __name__ == "__main__":
    unittest.main()
