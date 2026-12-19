"""Check the collective schedule and per-rank slices without an EP cluster."""

import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")

maybe_stub_npu()
import_module("sglang.srt.layers.quantization")

from sglang.srt import runtime_context
from sglang.srt.hardware_backend.npu import utils
from sglang.srt.hardware_backend.npu.moe import mega_moe
from sglang.srt.hardware_backend.npu.quantization.moe_methods import NPUUnquantMoEMethod
from sglang.srt.layers.moe.token_dispatcher import ascend_ops


class TestMegaMoEPrefill(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.dispatcher = object.__new__(ascend_ops.AscendOpsDispatcher)
        self.dispatcher.ep_size = 3
        self.dispatcher.ep_group = object()
        self.dispatcher._fused_prefill_capacity = 4
        self.dispatcher._fused_decode_capacity = 6
        self.dispatcher._fused_buffer_capacity = 6
        self.parallel = SimpleNamespace(tp_size=3, attn_dp_size=3, attn_cp_size=1)
        self.model = SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="deepseek_v41")
        )

    def _dispatch(
        self, counts, rows, *, prefill=True, graph=False, device="Ascend910_9362"
    ):
        states = torch.arange(rows * 8).reshape(rows, 8).bfloat16()
        ids = torch.arange(rows)[:, None] % 3 + torch.tensor([0, 3])
        weights = torch.arange(1, rows + 1)[:, None].float() * torch.tensor(
            [0.25, 0.75]
        )
        with (
            patch.object(
                ascend_ops, "is_dp_attention_enabled", return_value=counts is not None
            ),
            patch.object(ascend_ops, "get_dp_global_num_tokens", return_value=counts),
            patch.object(ascend_ops, "is_in_prefill_graph_scope", return_value=graph),
            patch.object(ascend_ops, "get_parallel", return_value=self.parallel),
            patch.object(utils, "is_npu_arch22", return_value=True),
            patch.object(torch, "npu", create=True) as npu,
            patch.object(runtime_context, "get_context") as context,
            patch.object(
                runtime_context, "process_model_config", return_value=self.model
            ),
        ):
            npu.get_device_name.return_value = device
            context.return_value.is_config_namespace_published.return_value = True
            return self.dispatcher._dispatch_fused_op(states, weights, ids, prefill)

    def test_every_rank_runs_the_same_chunks(self):
        config = SimpleNamespace(
            activation="silu",
            gemm1_clamp_limit=None,
            gemm1_alpha=None,
            swiglu_limit=None,
            layer=SimpleNamespace(
                w2_kernel=NPUUnquantMoEMethod(),
                _mega_moe_w13_weights=[],
                _mega_moe_w2_weights=[],
            ),
        )
        buffer = object()
        for counts in ([9, 2, 0], [8, 4, 0], [4, 2, 0]):
            for rows in counts:
                with self.subTest(counts=counts, rows=rows):
                    dispatched = self._dispatch(counts, rows)
                    state = dispatched.forward_state
                    launches = []

                    def provider(**kwargs):
                        launches.append(kwargs)
                        return kwargs["x"] + 1, None

                    with (
                        patch.object(
                            mega_moe, "_mega_moe_ops", return_value=(provider, None)
                        ),
                        patch.object(mega_moe, "_get_symm_buffer", return_value=buffer),
                        patch.object(utils, "is_npu_arch35", return_value=False),
                    ):
                        output = mega_moe.run_mega_moe(
                            dispatched.hidden_states, config, state
                        )
                    torch.testing.assert_close(output, dispatched.hidden_states + 1)
                    self.assertEqual(len(launches), (max(counts) + 3) // 4)
                    for index, call in enumerate(launches):
                        window = slice(index * 4, (index + 1) * 4)
                        size = state.topk_ids[window].shape[0]
                        self.assertIs(call["sym_buffer"], buffer)
                        self.assertEqual(call["x"].shape, (6, 8))
                        self.assertEqual(
                            call["x_active_mask"].tolist(),
                            [1] * size + [0] * (6 - size),
                        )
                        torch.testing.assert_close(
                            call["topk_ids"][:size], state.topk_ids[window].int()
                        )
                        torch.testing.assert_close(
                            call["topk_weights"][:size], state.topk_weights[window]
                        )
                        self.assertEqual(
                            call["topk_ids"][size:].tolist(), [[0, 1]] * (6 - size)
                        )
                        self.assertEqual(
                            call["topk_weights"][size:].count_nonzero().item(), 0
                        )

    def test_preserve_capacity_checks(self):
        for counts, rows, options in (
            (None, 7, {}),
            ([7, 0], 0, {}),
            ([5, 0, 0], 7, {}),
            ([7, 0, 0], 0, {"graph": True}),
            ([7, 0, 0], 0, {"prefill": False}),
            ([7, 0, 0], 0, {"device": "Ascend910B2"}),
        ):
            with (
                self.subTest(counts=counts, rows=rows, options=options),
                self.assertRaisesRegex(ValueError, "capacity"),
            ):
                self._dispatch(counts, rows, **options)
        self.parallel.attn_dp_size = 1
        with self.assertRaisesRegex(ValueError, "capacity"):
            self._dispatch([7, 0, 0], 0)
        self.parallel.attn_dp_size = 3
        self.model.hf_text_config.model_type = "deepseek_v3"
        with self.assertRaisesRegex(ValueError, "capacity"):
            self._dispatch([7, 0, 0], 0)
        self.assertIsNone(
            self._dispatch([6, 0, 0], 6, prefill=False).forward_state.chunk_starts
        )


if __name__ == "__main__":
    unittest.main()
