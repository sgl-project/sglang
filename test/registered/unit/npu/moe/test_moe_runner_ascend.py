"""Unit tests for sglang.srt.layers.moe.moe_runner.ascend."""

import unittest
from types import SimpleNamespace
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


class TestSerializedMXFP8MoE(CustomTestCase):
    def test_serialized_expert_scale_loading(self):
        """Gate, up and down scales must retain their expert and block order."""
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )
        from sglang.srt.runtime_context import SpawnRanks, create_context, use_context
        from sglang.srt.server_args import ServerArgs

        args = ServerArgs(model_path="dummy", device="npu", moe_runner_backend="ascend")
        ctx = create_context(args, role="test", ranks=SpawnRanks(world_rank=0))
        with use_context(ctx):
            config = Fp8Config.from_config(
                {"quant_method": "mxfp8", "activation_scheme": "dynamic"}
            )
            with patch("sglang.srt.layers.quantization.fp8.is_npu", return_value=True):
                layer = FusedMoE(
                    num_experts=2,
                    hidden_size=128,
                    intermediate_size=64,
                    layer_id=0,
                    top_k=1,
                    params_dtype=torch.bfloat16,
                    quant_config=config,
                )
            gate = (torch.arange(512) % 127).reshape(2, 64, 4).to(torch.uint8)
            up = gate + 31
            down = gate.reshape(2, 128, 2) + 67
            for expert in (1, 0):
                for shard, name, values in (
                    ("w1", "w13_weight_scale_inv", gate),
                    ("w3", "w13_weight_scale_inv", up),
                    ("w2", "w2_weight_scale_inv", down),
                ):
                    param = layer.get_parameter(name)
                    param.weight_loader(param, values[expert], name, shard, expert)
            with patch("sglang.srt.layers.quantization.unquant._is_npu", True):
                layer.quant_method.process_weights_after_loading(layer)

            expected = torch.cat((gate, up), dim=1)
            torch.testing.assert_close(layer.w13_weight_scale[:, 0], expected[:, :, :2])
            torch.testing.assert_close(layer.w13_weight_scale[:, 1], expected[:, :, 2:])
            torch.testing.assert_close(layer.w2_weight_scale[:, 0], down)
            self.assertIn(
                "packed Ascend MXFP8", _unsupported_derived_weight_cache_error(layer)
            )


class TestMXFP8Activation(CustomTestCase):
    def test_fused_gmm1_requires_plain_gated_silu(self):
        kernel = ma.NPUMXFP8MoEMethod("w13")
        self.assertTrue(ma._uses_fused_gmm1(kernel, ma.MoeRunnerConfig()))
        for overrides in (
            {"activation": "gelu"},
            {"is_gated": False},
            {"gemm1_alpha": 1.702},
            {"gemm1_beta": 1.0},
            {"gemm1_clamp_limit": 7.0},
        ):
            with self.subTest(**overrides):
                config = ma.MoeRunnerConfig(**overrides)
                self.assertFalse(ma._uses_fused_gmm1(kernel, config))

    def test_split_swiglu_oai_keeps_alpha_and_clamp(self):
        """The plain fused SwiGLU would discard MiniMax's alpha and clamp."""
        kernel = ma.NPUMXFP8MoEMethod("w13")
        config = ma.MoeRunnerConfig(
            layer=_ns(w13_kernel=kernel, w2_kernel=ma.NPUMXFP8MoEMethod("w2")),
            gemm1_alpha=1.702,
            gemm1_beta=1.0,
            gemm1_clamp_limit=7.0,
            gate_up_interleaved=False,
        )
        self.assertFalse(ma._uses_fused_gmm1(kernel, config))
        backend = _ns(is_deepep=lambda: False, is_ascend_ops=lambda: False)
        with patch.object(ma, "get_moe_a2a_backend", return_value=backend):
            activation = ma.AscendRunnerCore(config).activation
        self.assertIsInstance(activation, ma.NPUSwigluDeepEPKernel)
        self.assertEqual((activation.alpha, activation.limit), (1.702, 7.0))
        self.assertFalse(activation.need_quant)

    def test_w2_quantizes_bf16_and_pairs_odd_scales_per_token(self):
        from sglang.srt.hardware_backend.npu.moe.routing import normalize_mxfp_scale
        from sglang.srt.hardware_backend.npu.quantization import moe_methods

        kernel = ma.NPUMXFP8MoEMethod("w2")
        x = torch.ones(2, 96, dtype=torch.bfloat16)
        quantized = x.to(torch.float8_e4m3fn)
        scales = torch.arange(1, 7, dtype=torch.uint8).view(2, 3)

        def inspect_gmm_inputs(info, prefix, inputs, *args, per_token_scale, **kwargs):
            self.assertIs(inputs, quantized)
            return per_token_scale[0]

        quant_ops = _ns(dynamic_mx_quant=MagicMock(return_value=(quantized, scales)))
        with (
            patch.object(moe_methods, "npu_quant_ops", quant_ops, create=True),
            patch.object(kernel.matmul, "forward", inspect_gmm_inputs),
        ):
            packed = kernel.apply(_ns(), x, torch.tensor([2]), None, x.dtype, "w2", 0)
        expected = torch.tensor([[[1, 2], [3, 0]], [[4, 5], [6, 0]]], dtype=torch.uint8)
        torch.testing.assert_close(normalize_mxfp_scale(scales), expected)
        torch.testing.assert_close(packed, expected)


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
