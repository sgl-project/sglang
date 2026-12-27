"""Inkling2 prefill SP's setup choices (inkling2_sp_hip). It follows ROCM_QUICK_REDUCE_QUANTIZATION: INT4 / INT6 /
INT8 as set, unquantized (FP16 transport and sum, not exact) for NONE, unset or an unknown value; at that level the
attention-input gather skips the FP8 rows and stays exact (BF16). It runs on custom all-reduce's terms only: not disabled, and the attention TP group on one node."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.communication.quick_rs_ag_hip import FP, INT4, INT6, INT8
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.inkling_common import inkling2_moe_aiter, inkling2_sp_hip
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ENV = "ROCM_QUICK_REDUCE_QUANTIZATION"


class TestInkling2SpQuickReduceLevel(CustomTestCase):
    def test_level_follows_env(self):
        for value, level in (
            ("INT4", INT4),
            ("INT6", INT6),
            ("INT8", INT8),
            ("NONE", FP),
            ("FP", FP),
            ("bogus", FP),
        ):
            with mock.patch.dict(os.environ, {ENV: value}):
                self.assertEqual(inkling2_sp_hip.quick_reduce_level(), level, value)

    def test_unset_is_unquantized(self):
        env = {k: v for k, v in os.environ.items() if k != ENV}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(inkling2_sp_hip.quick_reduce_level(), FP)

    def test_unquantized_level_gathers_without_fp8(self):
        calls = []

        class _Layers:
            def all_gather(self, block, level):
                calls.append(block.dtype)
                return block

        comms = mock.Mock(level=FP, layers=_Layers())
        step = mock.Mock(comms=comms, tokens=4)
        step.gather = lambda block: inkling2_sp_hip.SpStep.gather(step, block)
        block = torch.zeros((4, 512), dtype=torch.bfloat16)
        out = inkling2_sp_hip.SpStep.gather_attention_input(step, block)
        self.assertEqual(calls, [torch.bfloat16])
        self.assertEqual(out.shape, (4, 512))


class TestInkling2SpWanted(CustomTestCase):
    def _wanted(self, same_node, disable_custom_all_reduce=False):
        """wanted() on a TP8 / EP8 gfx950 rank where everything else SP needs holds."""
        group = SimpleNamespace(
            get_available_pynccl_comm=lambda: object(), cpu_group=object()
        )
        parallel = SimpleNamespace(
            attn_tp_size=8, moe_tp_size=1, moe_ep_size=8, attn_tp_group=group
        )
        comm = SimpleNamespace(disable_custom_all_reduce=disable_custom_all_reduce)
        with (
            mock.patch.multiple(
                inkling2_sp_hip,
                is_hip=lambda: True,
                is_gfx95_supported=lambda: True,
                get_parallel=lambda: parallel,
                get_schedule=lambda: SimpleNamespace(chunked_prefill_size=16384),
                get_exec=lambda: SimpleNamespace(comm=comm),
                # answers for the attention TP group only
                in_the_same_node_as=lambda pg, source_rank: {
                    group.cpu_group: same_node
                }[pg],
            ),
            mock.patch.object(
                inkling2_sp_hip.quick_rs_ag_hip, "supported", lambda world: True
            ),
            mock.patch.object(
                inkling2_moe_aiter, "takes_quantized_input", lambda: True
            ),
        ):
            return inkling2_sp_hip.wanted(hidden=4608, conv_width=4, aiter_experts=True)

    def test_off_across_nodes_or_without_custom_all_reduce(self):
        one_node = [True] * 8
        self.assertTrue(self._wanted(one_node))
        # --nnodes 2: QuickRsAg's HIP IPC handles cannot be opened on the other node
        self.assertFalse(self._wanted([True] * 4 + [False] * 4))
        self.assertFalse(self._wanted(one_node, disable_custom_all_reduce=True))


class TestInkling2SpStepRows(CustomTestCase):
    """applies() at TP8 with a 16384-token chunk: a step runs SP only if its rows per rank give every part of the
    MoE gather (MX-quantized input, e8m0 scales, FP32 top-k weights, INT32 top-k ids) a multiple of 16 bytes, as
    the gather kernel requires; any other step keeps the full-row path."""

    def _applies(self, tokens, top_k, hidden=4608):
        # QuickRsAg needs the GPUs; the step's decision reads only these fields.
        sp_comms = SimpleNamespace(
            world=8,
            max_tokens=16384,
            rows_multiple=inkling2_sp_hip._moe_rows_multiple(hidden, top_k),
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        with mock.patch.object(inkling2_sp_hip, "_COMMS", sp_comms):
            return inkling2_sp_hip.applies(batch, tokens)

    def test_odd_rows_per_rank_at_top_k_2(self):
        # 8200 tokens: 1025 rows per rank, 8200 bytes of weights and of ids
        self.assertFalse(self._applies(8200, top_k=2))
        # 1024 and 1026 rows
        self.assertTrue(self._applies(8192, top_k=2))
        self.assertTrue(self._applies(8208, top_k=2))

    def test_scale_rows(self):
        # hidden 4352 (17 x 256): 136 bytes of scales per row, so top-8 needs an even row count too
        self.assertFalse(self._applies(8200, top_k=8, hidden=4352))
        self.assertTrue(self._applies(8208, top_k=8, hidden=4352))

    def test_inkling_2_small_takes_every_step(self):
        # hidden 4608, top-8: 2304, 144 and 32 bytes per row, so any row count fits
        for tokens in range(8192, 8192 + 64):
            self.assertTrue(self._applies(tokens, top_k=8), tokens)


if __name__ == "__main__":
    unittest.main()
