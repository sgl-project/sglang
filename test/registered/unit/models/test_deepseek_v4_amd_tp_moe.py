"""CPU checks for the DeepSeek-V4 TP MoE router sort on ROCm: when and on which lane it
engages, and which routes its sort and quant hooks take."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.amd import deepseek_v2_hip_moe as hip_moe
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeMoE:
    def __init__(self, is_hash=False):
        self.is_hash = is_hash
        self.gate = object()
        self.topk = object()


class TestRouterSortEngagement(CustomTestCase):
    def test_off_by_default(self):
        """With the flag off the scope must not inspect the moe, so foreign layers pass."""
        moe = SimpleNamespace(is_hash=False)
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        with envs.SGLANG_HIP_DSV4_TP_MOE_ROUTER_SORT.override(False):
            self.assertFalse(hip_moe.tp_router_sort_supported(moe))
            with hip_moe.tp_router_sort_scope(SimpleNamespace(), batch, 8):
                pass

    def _armed(self, moe, mode, rows):
        armed = []
        with (
            envs.SGLANG_HIP_DSV4_TP_MOE_ROUTER_SORT.override(True),
            patch.object(hip_moe, "tp_router_sort_supported", lambda m: True),
            patch.object(
                hip_moe,
                "router_sort_scope",
                lambda owner: armed.append(owner) or unittest.mock.MagicMock(),
                create=True,
            ),
        ):
            hip_moe.tp_router_sort_scope(moe, SimpleNamespace(forward_mode=mode), rows)
        return armed

    def test_scope_arms_the_gate_for_every_served_batch(self):
        """Every forward mode with 1..16384 rows arms the gate; nothing is armed outside
        those rows or for idle batches."""
        moe = _FakeMoE()
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        ):
            for rows in (1, 2, 200, 201, 16384):
                self.assertEqual(self._armed(moe, mode, rows), [moe.gate], (mode, rows))
        for mode, rows in (
            (ForwardMode.IDLE, 8),
            (ForwardMode.EXTEND, 0),
            (ForwardMode.EXTEND, 16385),
        ):
            self.assertEqual(self._armed(moe, mode, rows), [], (mode, rows))

    def test_hash_layers_arm_their_topk(self):
        moe = _FakeMoE(is_hash=True)
        self.assertEqual(self._armed(moe, ForwardMode.DECODE, 8), [moe.topk])


@unittest.skipUnless(importlib.util.find_spec("triton"), "triton is not installed")
class TestRouterSortHandoff(CustomTestCase):
    """The sort and quant hooks take only the routes the armed router produced, once."""

    def test_router_input_is_taken_once_and_only_for_the_armed_gate(self):
        import torch

        from sglang.kernels.ops.moe import rocm_dsv4_tp_router as R

        gate, other = torch.nn.Identity(), torch.nn.Identity()
        x = torch.zeros(4, 7168)
        self.assertIsNone(R.take_router_sort_input(gate, x))
        with R.router_sort_scope(gate):
            self.assertIsNone(R.take_router_sort_input(other, x))
            taken = R.take_router_sort_input(gate, x)
            self.assertIs(taken.hidden_states, x)
            self.assertIsNone(R.take_router_sort_input(gate, x))
        self.assertIsNone(R._armed.get())

    def test_uncovered_router_calls_launch_nothing(self):
        """Padded rows and a hash layer outside its scope fall back before any launch."""
        import torch

        from sglang.kernels.ops.moe import rocm_dsv4_tp_router as R

        x = torch.zeros(4, 7168, dtype=torch.bfloat16)
        logits = torch.zeros(4, 384)
        sort_input = R.RouterSortInput(hidden_states=x)
        gate_args = (logits, None, 6, True, 2.5)
        self.assertIsNone(
            R.router_gate_quant(
                *gate_args,
                sort_input=sort_input,
                num_shared=1,
                num_token_non_padded=torch.tensor([3]),
            )
        )
        self.assertIsNone(R._routes.get())
        layer, other = torch.nn.Identity(), torch.nn.Identity()
        hash_args = (x, logits, torch.zeros(4, dtype=torch.int64))
        hash_args += (torch.zeros(10, 6, dtype=torch.int32), 2.5)
        self.assertIsNone(R.hash_router_quant(layer, *hash_args))
        with R.router_sort_scope(other):
            self.assertIsNone(R.hash_router_quant(layer, *hash_args))
            self.assertIsNotNone(R._armed.get())

    def test_foreign_routes_keep_the_stock_path(self):
        import torch

        from sglang.kernels.ops.moe import rocm_dsv4_tp_router as R

        ids = torch.zeros(4, 7, dtype=torch.int32)
        weights = torch.zeros(4, 7)
        routes = R._Routes(
            topk_ids=ids,
            topk_weights=weights,
            hidden_states=torch.zeros(4, 7168),
            qout=torch.zeros(4, 7168),
            exps=torch.zeros(4, 224, dtype=torch.uint8),
        )
        sort_args = dict(
            num_experts=385,
            model_dim=7168,
            moebuf_dtype=torch.bfloat16,
            block_size=32,
            accumulate=True,
            output=None,
        )
        with R.router_sort_scope(torch.nn.Identity()):
            R._routes.set(routes)
            self.assertIsNone(R.take_sorted_routes(ids.clone(), weights, **sort_args))
            self.assertIs(R._routes.get(), routes)
            # another weights tensor for these ids: consumed, but aiter sorts
            self.assertIsNone(R.take_sorted_routes(ids, weights.clone(), **sort_args))
            self.assertIsNone(R._routes.get())
        self.assertIsNone(R._routes.get())


if __name__ == "__main__":
    unittest.main()
