"""Unit tests for sglang.srt.layers.moe.moe_runner.ascend."""

import unittest
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

import sglang.srt.hf_transformers  # noqa: F401,E402

maybe_stub_npu()

import sglang.srt.layers.quantization  # noqa: F401,E402  (circular import guard)
from sglang.srt.layers.moe.moe_runner import ascend as ma  # noqa: E402
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import (  # noqa: E402
    _AllGatherState,
    _AllToAllVState,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend  # noqa: E402


def _ns(**attrs: Any) -> Any:
    """A namespace stand-in for the dispatch output / config payloads."""
    return SimpleNamespace(**attrs)


class TestGroupedSitu(CustomTestCase):
    def test_mxfp8_fusion_requires_the_installed_operator(self):
        config = _ns(
            activation="situ",
            layer=_ns(
                w13_kernel=None, w2_kernel=ma.NPUW4A8MXFP4MoEMethod(weight_prefix="w2")
            ),
            swiglu_limit=None,
            gemm1_alpha=3.0,
            gemm1_clamp_limit=20.0,
        )
        ops = _ns(situ=MagicMock())
        with (
            patch.dict(
                "sys.modules",
                {
                    "sgl_kernel_npu.operators": _ns(activation=ops),
                    "sgl_kernel_npu.operators.activation": ops,
                },
            ),
            patch.object(
                ma, "get_moe_a2a_backend", return_value=_ns(is_deepep=lambda: True)
            ),
        ):
            separate = ma.AscendRunnerCore(config).activation
            self.assertIsInstance(separate, ma.NPUSitu)
            self.assertFalse(separate.need_quant)

            ops.situ_mxfp8_quant = MagicMock()
            fused = ma.AscendRunnerCore(config).activation
            self.assertIsInstance(fused, ma.NPUSituMXFP8Quant)
            self.assertEqual(
                (fused.beta, fused.linear_beta), (separate.beta, separate.linear_beta)
            )

            config.gemm1_clamp_limit = None
            with self.assertRaisesRegex(ValueError, "gemm1_clamp_limit"):
                ma.AscendRunnerCore(config)


class _UnfusedW4A4Kernel(ma.NPUW4A4MXFP4MoEMethod):
    def __init__(self):
        self.use_fused_gmm1 = False


def _oai_operator_modules():
    root = ModuleType("sgl_kernel_npu")
    root.__path__ = []
    operators = ModuleType("sgl_kernel_npu.operators")
    operators.__path__ = []
    activation = ModuleType("sgl_kernel_npu.operators.activation")

    def reference(hidden_states, alpha, limit, *, interleaved):
        if interleaved:
            gate, up = hidden_states[..., 0::2], hidden_states[..., 1::2]
        else:
            gate, up = hidden_states.chunk(2, dim=-1)
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
        return gate * torch.sigmoid(alpha * gate) * (up + 1.0)

    def swiglu_oai(hidden_states, gate_up_dim, alpha, clamp):
        return reference(hidden_states, alpha, clamp, interleaved=True)

    def swiglu_oai_quant(hidden_states, alpha, limit, *, need_quant, **kwargs):
        output = reference(hidden_states, alpha, limit, interleaved=False)
        scale = torch.full((hidden_states.shape[0],), float("nan"))
        return output, scale

    activation.swiglu_oai = swiglu_oai
    activation.swiglu_oai_quant = swiglu_oai_quant
    root.operators = operators
    operators.activation = activation
    return {
        "sgl_kernel_npu": root,
        "sgl_kernel_npu.operators": operators,
        "sgl_kernel_npu.operators.activation": activation,
    }


def _minimax_runner_config(kernel, *, interleaved=False):
    return ma.MoeRunnerConfig(
        activation="silu",
        gemm1_alpha=1.702,
        gemm1_beta=1.0,
        gemm1_clamp_limit=7.0,
        swiglu_limit=None,
        gate_up_interleaved=interleaved,
        layer=_ns(w13_kernel=kernel, w2_kernel=kernel),
    )


def _no_a2a_backend():
    return _ns(
        is_none=lambda: True,
        is_deepep=lambda: False,
        is_ascend_ops=lambda: False,
    )


class TestMiniMaxOAIActivation(CustomTestCase):
    """MiniMax split OAI must retain BF16 and offline W4A4 kernel contracts."""

    def test_offline_w4a4_uses_split_oai_without_forwarding_scale(self):
        kernel = _UnfusedW4A4Kernel()
        config = _minimax_runner_config(kernel)
        hidden = torch.linspace(-12.0, 10.0, 64).reshape(1, 64)
        with (
            patch.dict("sys.modules", _oai_operator_modules()),
            patch.object(
                ma, "get_moe_a2a_backend", return_value=_no_a2a_backend()
            ),
            patch.object(ma, "is_npu_arch35", return_value=True),
        ):
            core = ma.AscendRunnerCore(config)
            output, scale = core.activation._apply_activation(hidden)

        gate, up = hidden.chunk(2, dim=-1)
        expected = (
            gate.clamp(max=7.0)
            * torch.sigmoid(1.702 * gate.clamp(max=7.0))
            * (up.clamp(min=-7.0, max=7.0) + 1.0)
        )
        self.assertIsInstance(core.activation, ma.NPUSwigluOAI)
        self.assertIsNone(scale)
        self.assertTrue(torch.equal(output, expected))

    def test_unquantized_minimax_keeps_grouped_deepep_oai(self):
        kernel = ma.NPUUnquantMoEMethod()
        config = _minimax_runner_config(kernel)
        hidden = torch.linspace(-12.0, 10.0, 64).reshape(1, 64)
        with (
            patch.dict("sys.modules", _oai_operator_modules()),
            patch.object(
                ma, "get_moe_a2a_backend", return_value=_no_a2a_backend()
            ),
            patch.object(ma, "is_npu_arch35", return_value=True),
        ):
            core = ma.AscendRunnerCore(config)
            output, scale = core.activation._apply_activation(
                hidden, torch.tensor([1]), 0
            )

        gate, up = hidden.chunk(2, dim=-1)
        expected = (
            gate.clamp(max=7.0)
            * torch.sigmoid(1.702 * gate.clamp(max=7.0))
            * (up.clamp(min=-7.0, max=7.0) + 1.0)
        )
        self.assertIsInstance(core.activation, ma.NPUSwigluDeepEPKernel)
        self.assertFalse(core.activation.need_quant)
        self.assertIsNone(scale)
        self.assertTrue(torch.equal(output, expected))

    def test_interleaved_oai_keeps_original_operator(self):
        config = _minimax_runner_config(_UnfusedW4A4Kernel(), interleaved=True)
        hidden = torch.tensor([[2.0, -1.0, -3.0, 4.0]])
        with patch.dict("sys.modules", _oai_operator_modules()):
            activation = ma.NPUSwigluOAI(moe_runner_config=config)
            output, scale = activation._apply_activation(hidden)

        gate, up = hidden[..., 0::2], hidden[..., 1::2]
        expected = gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
        self.assertIsNone(scale)
        self.assertTrue(torch.equal(output, expected))


class TestReshapeReceivedScale(CustomTestCase):
    def test_3d_passthrough(self):
        scale = torch.zeros(2, 3, 2)
        self.assertIs(ma._reshape_received_scale(scale), scale)

    def test_2d_reshaped(self):
        scale = torch.zeros(2, 6)
        out = ma._reshape_received_scale(scale)
        self.assertEqual(out.shape, (2, 3, 2))

    def test_invalid_raises(self):
        with self.assertRaises(RuntimeError):
            ma._reshape_received_scale(torch.zeros(2, 3))


class TestRunnerIO(CustomTestCase):
    def test_input_backend(self):
        inp = ma.AscendRunnerInput(
            hidden_states=torch.zeros(2, 4),
            hidden_states_scale=None,
            expert_tokens=torch.zeros(2),
            group_list_type=0,
        )
        self.assertEqual(inp.runner_backend, MoeRunnerBackend.ASCEND)

    def test_output_backend(self):
        out = ma.AscendRunnerOutput(hidden_states=torch.zeros(2, 4))
        self.assertEqual(out.runner_backend, MoeRunnerBackend.ASCEND)


class TestRoutingLayer(CustomTestCase):
    def test_missing_raises(self):
        with self.assertRaises(RuntimeError):
            ma._routing_layer(_ns())

    def test_returns_layer(self):
        layer = object()
        self.assertIs(ma._routing_layer(_ns(layer=layer)), layer)


class TestPrePermuteStandard(CustomTestCase):
    def _dispatch(self, pre_quant=None):
        return _ns(
            topk_output=_ns(
                topk_weights=torch.zeros(2, 2),
                topk_ids=torch.zeros(2, 2, dtype=torch.int64),
            ),
            hidden_states_pre_quant=pre_quant,
            hidden_states=torch.zeros(2, 4),
        )

    def test_non_standard_raises(self):
        with patch(
            "sglang.srt.layers.moe.topk.TopKOutputChecker.format_is_standard",
            return_value=False,
        ):
            with self.assertRaises(NotImplementedError):
                ma.pre_permute_standard_to_ascend(self._dispatch(), None, None, {})

    def test_pre_quant_raises(self):
        with patch(
            "sglang.srt.layers.moe.topk.TopKOutputChecker.format_is_standard",
            return_value=True,
        ):
            with self.assertRaises(NotImplementedError):
                ma.pre_permute_standard_to_ascend(
                    self._dispatch(pre_quant=torch.zeros(2, 4)),
                    None,
                    None,
                    {},
                )

    def test_routes(self):
        routed = _ns(
            hidden_states="hs",
            scale="scale",
            expert_tokens="et",
            expanded_row_idx="eri",
        )
        runner_config = _ns(num_experts=4, layer=object())
        state = {}
        with (
            patch(
                "sglang.srt.layers.moe.topk.TopKOutputChecker.format_is_standard",
                return_value=True,
            ),
            patch.object(ma.ascend_dispatch, "get_routing", return_value=(0, True, 1)),
            patch.object(ma, "npu_moe_init_routing", return_value=routed),
        ):
            out = ma.pre_permute_standard_to_ascend(
                self._dispatch(), None, runner_config, state
            )
        self.assertEqual(out.hidden_states, "hs")
        self.assertEqual(out.group_list_type, 1)
        self.assertEqual(state["ascend_routing"]["expanded_row_idx"], "eri")

    def test_missing_layer_raises(self):
        with patch(
            "sglang.srt.layers.moe.topk.TopKOutputChecker.format_is_standard",
            return_value=True,
        ):
            with self.assertRaises(RuntimeError):
                ma.pre_permute_standard_to_ascend(
                    self._dispatch(), None, _ns(num_experts=4), {}
                )


class TestPrePermuteAscendOps(CustomTestCase):
    def test_mc2_missing_state_raises(self):
        dispatch = _ns(exec_mode="mc2", forward_state=None)
        with self.assertRaises(RuntimeError):
            ma.pre_permute_ascend_ops_to_ascend(dispatch, None, None, {})

    def test_mc2_builds_input(self):
        dispatch = _ns(
            exec_mode="mc2",
            forward_state="fs",
            hidden_states="hs",
            hidden_states_scale="scale",
            expert_tokens=torch.zeros(2, dtype=torch.int32),
            group_list_type=1,
        )
        state = {}
        out = ma.pre_permute_ascend_ops_to_ascend(dispatch, None, None, state)
        self.assertEqual(out.hidden_states, "hs")
        self.assertEqual(out.expert_tokens.dtype, torch.int64)
        self.assertEqual(state["ascend_ops_forward_state"], "fs")

    def test_unknown_mode_raises(self):
        with self.assertRaises(NotImplementedError):
            ma.pre_permute_ascend_ops_to_ascend(_ns(exec_mode="bogus"), None, None, {})


class TestPrePermuteAllToAllV(CustomTestCase):
    def _dispatch(self, recv_counts, quant_mode=0, scale=None, forward_state=None):
        return _ns(
            exec_mode="alltoallv",
            hidden_states=torch.zeros(4, 8),
            hidden_states_scale=scale,
            recv_counts=recv_counts,
            quant_mode=quant_mode,
            group_list_type=1,
            forward_state=(_ns() if forward_state is None else forward_state),
        )

    def test_missing_recv_counts_raises(self):
        dispatch = self._dispatch(None)
        with self.assertRaises(RuntimeError):
            ma.pre_permute_ascend_ops_to_ascend(
                dispatch, None, _ns(num_local_experts=2), {}
            )

    def test_multi_expert_routes(self):
        routed = _ns(
            hidden_states=torch.zeros(4, 8, dtype=torch.uint8),
            expanded_row_idx="eri",
            scale="s",
        )
        # quant_mode=3 (MXFP8) exercises both _reshape_received_scale and quant_mode_dtype.
        dispatch = self._dispatch(
            torch.tensor([[2, 2]]), quant_mode=3, scale=torch.ones(4, 4)
        )
        runner_config = _ns(num_local_experts=2)
        state = {}
        with patch.object(
            ma, "npu_moe_init_routing", return_value=routed
        ) as init_routing:
            out = ma.pre_permute_ascend_ops_to_ascend(
                dispatch, None, runner_config, state
            )
        self.assertEqual(init_routing.call_args.kwargs["scale"].shape, (4, 2, 2))
        self.assertEqual(out.hidden_states.shape, (4, 8))
        self.assertEqual(out.hidden_states.dtype, torch.float8_e4m3fn)
        self.assertTrue(torch.equal(out.expert_tokens, torch.tensor([2, 2])))
        self.assertIsNotNone(state["ascend_ops_forward_state"])

    def test_single_expert_passthrough(self):
        dispatch = self._dispatch(torch.tensor([[4]]), quant_mode=-1, scale=None)
        runner_config = _ns(num_local_experts=1)
        state = {}
        out = ma.pre_permute_ascend_ops_to_ascend(dispatch, None, runner_config, state)
        self.assertIs(out.hidden_states, dispatch.hidden_states)

    def test_missing_forward_state_raises(self):
        dispatch = _ns(
            exec_mode="alltoallv",
            hidden_states=torch.zeros(4, 8),
            hidden_states_scale=None,
            recv_counts=torch.tensor([[4]]),
            quant_mode=-1,
            group_list_type=1,
            forward_state=None,
        )
        with self.assertRaises(RuntimeError):
            ma.pre_permute_ascend_ops_to_ascend(
                dispatch, None, _ns(num_local_experts=1), {}
            )


class TestPrePermuteAllGather(CustomTestCase):
    def test_routes(self):
        routed = _ns(
            hidden_states="hs", expanded_row_idx="eri", scale="s", expert_tokens="et"
        )
        dispatch = _ns(
            exec_mode="allgather",
            topk_ids=torch.tensor([[0, 5]], dtype=torch.int32),
            topk_weights=torch.tensor([[0.6, 0.4]]),
            hidden_states=torch.zeros(1, 4),
            quant_mode=0,
            hidden_states_scale=None,
            forward_state=_ns(),
            group_list_type=1,
        )
        runner_config = _ns(num_local_experts=2, moe_ep_rank=0, num_experts=4)
        state = {}
        with patch.object(ma, "npu_moe_init_routing", return_value=routed):
            out = ma.pre_permute_ascend_ops_to_ascend(
                dispatch, None, runner_config, state
            )
        self.assertEqual(out.hidden_states, "hs")
        self.assertTrue(
            torch.allclose(
                state["ascend_ops_forward_state"].topk_weights,
                torch.tensor([[0.6, 0.0]]),
            )
        )

    def test_missing_state_raises(self):
        dispatch = _ns(
            exec_mode="allgather",
            topk_ids=torch.zeros(1, 2, dtype=torch.int32),
            topk_weights=torch.zeros(1, 2),
            hidden_states=torch.zeros(1, 4),
            quant_mode=0,
            hidden_states_scale=None,
            forward_state=None,
            group_list_type=1,
        )
        runner_config = _ns(num_local_experts=2, moe_ep_rank=0, num_experts=4)
        with patch.object(ma, "npu_moe_init_routing", return_value=MagicMock()):
            with self.assertRaises(RuntimeError):
                ma.pre_permute_ascend_ops_to_ascend(dispatch, None, runner_config, {})


class TestPrePermuteDeepep(CustomTestCase):
    def test_normal(self):
        dispatch: Any = (
            torch.zeros(4, 8),
            "scale",
            "topk_ids",
            "topk_weights",
            [1, 2, 3],
        )
        state = {}
        out = ma.pre_permute_deepep_normal_to_ascend(dispatch, None, None, state)
        self.assertEqual(out.expert_tokens.tolist(), [1, 2, 3])
        self.assertEqual(state["topk_ids"], "topk_ids")

    def test_ll(self):
        from sglang.srt.layers.moe.token_dispatcher.deepep import (
            DeepEPLLDispatchOutput,
        )

        dispatch: Any = DeepEPLLDispatchOutput(
            "hs",
            "scale",
            "topk_ids",
            "topk_weights",
            torch.tensor([1, 2], dtype=torch.int32),
            None,
        )
        state = {}
        out = ma.pre_permute_deepep_ll_to_ascend(dispatch, None, None, state)
        self.assertEqual(out.expert_tokens.dtype, torch.int64)


class TestPostPermuteStandard(CustomTestCase):
    def test_finalizes(self):
        out = ma.AscendRunnerOutput(hidden_states="hs")
        state = {
            "ascend_routing": {
                "expanded_row_idx": "eri",
                "topk_weights": "tw",
                "topk_ids": "ti",
                "tp_all_gather": False,
            }
        }
        with patch.object(
            ma, "npu_moe_finalize_routing", return_value="final"
        ) as finalize:
            result = ma.post_permute_ascend_to_standard(out, None, None, state)
        self.assertEqual(result.hidden_states, "final")
        self.assertEqual(state, {})
        finalize.assert_called_once()

    def test_all_gathers_when_tp(self):
        out = ma.AscendRunnerOutput(hidden_states="hs")
        state = {
            "ascend_routing": {
                "expanded_row_idx": "eri",
                "topk_weights": "tw",
                "topk_ids": "ti",
                "tp_all_gather": True,
            }
        }
        with (
            patch.object(ma, "npu_moe_finalize_routing", return_value="final"),
            patch.object(ma, "get_parallel", return_value=_ns(tp_size=2)),
            patch.object(
                ma, "tensor_model_parallel_all_gather", return_value="gathered"
            ) as gather,
        ):
            result = ma.post_permute_ascend_to_standard(out, None, None, state)
        self.assertEqual(result.hidden_states, "gathered")
        gather.assert_called_once()


class TestPostPermuteAscendOps(CustomTestCase):
    def test_alltoallv_state(self):
        out = ma.AscendRunnerOutput(hidden_states=torch.zeros(4, 4))
        state_obj = object.__new__(_AllToAllVState)
        setattr(state_obj, "local_expanded_row_idx", "leri")
        with patch.object(
            ma, "npu_moe_finalize_routing", return_value="final"
        ) as finalize:
            result = ma.post_permute_ascend_to_ascend_ops(
                out,
                None,
                _ns(num_local_experts=2),
                {"ascend_ops_forward_state": state_obj},
            )
        self.assertEqual(result.hidden_states, "final")
        finalize.assert_called_once()

    def test_alltoallv_missing_row_map_raises(self):
        out = ma.AscendRunnerOutput(hidden_states=torch.zeros(4, 4))
        state_obj = object.__new__(_AllToAllVState)
        setattr(state_obj, "local_expanded_row_idx", None)
        with self.assertRaises(RuntimeError):
            ma.post_permute_ascend_to_ascend_ops(
                out,
                None,
                _ns(num_local_experts=2),
                {"ascend_ops_forward_state": state_obj},
            )

    def test_allgather_state(self):
        out = ma.AscendRunnerOutput(hidden_states="hs")
        state_obj = object.__new__(_AllGatherState)
        setattr(state_obj, "expanded_row_idx", "eri")
        setattr(state_obj, "topk_weights", "tw")
        with patch.object(
            ma, "npu_moe_token_unpermute", return_value="unpermuted"
        ) as unpermute:
            result = ma.post_permute_ascend_to_ascend_ops(
                out,
                None,
                None,
                {"ascend_ops_forward_state": state_obj},
            )
        self.assertEqual(result.hidden_states, "unpermuted")
        unpermute.assert_called_once()

    def test_allgather_incomplete_raises(self):
        out = ma.AscendRunnerOutput(hidden_states="hs")
        state_obj = object.__new__(_AllGatherState)
        setattr(state_obj, "expanded_row_idx", None)
        setattr(state_obj, "topk_weights", "tw")
        with self.assertRaises(RuntimeError):
            ma.post_permute_ascend_to_ascend_ops(
                out,
                None,
                None,
                {"ascend_ops_forward_state": state_obj},
            )

    def test_mc2_passthrough(self):
        out = ma.AscendRunnerOutput(hidden_states="hs")
        result = ma.post_permute_ascend_to_ascend_ops(
            out,
            None,
            None,
            {"ascend_ops_forward_state": "mc2_state"},
        )
        self.assertEqual(result.hidden_states, "hs")

    def test_missing_state_raises(self):
        out = ma.AscendRunnerOutput(hidden_states="hs")
        with self.assertRaises(RuntimeError):
            ma.post_permute_ascend_to_ascend_ops(out, None, None, {})


class TestPostPermuteDeepep(CustomTestCase):
    def test_normal(self):
        out = ma.AscendRunnerOutput(hidden_states="hs")
        state = {"topk_ids": "ti", "topk_weights": "tw"}
        result = ma.post_permute_ascend_to_deepep_normal(out, None, None, state)
        self.assertEqual(result.topk_ids, "ti")

    def test_ll(self):
        out = ma.AscendRunnerOutput(hidden_states="hs")
        state = {"topk_ids": "ti", "topk_weights": "tw"}
        result = ma.post_permute_ascend_to_deepep_ll(out, None, None, state)
        self.assertEqual(result.topk_weights, "tw")


if __name__ == "__main__":
    unittest.main()
