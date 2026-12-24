"""Non-CUDA platforms keep decoder, draft and operation contracts."""

import sys
import unittest
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_mhc as npu_mhc
from sglang.srt.models import deepseek_v4
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models import deepseek_v4_nextn as nextn
from sglang.srt.models.deepseek_v4_platform_stage import NonCudaDecoderMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPlatformDispatch(unittest.TestCase):
    def test_cuda_main_loop_materializes_and_clears_output(self):
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        model = deepseek_v4.DeepseekV4Model.__new__(deepseek_v4.DeepseekV4Model)
        torch.nn.Module.__init__(model)
        model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        model.hc_mult = 2
        model.hc_pre_from_prev_sublayer = False
        model.dspark_layers_to_capture = None
        model.start_layer, model.end_layer = 0, 1
        model._can_run_tbo = lambda batch: False
        model.hc_head = lambda value, *args: value.mean(1)
        model.hc_head_fn = model.hc_head_scale = model.hc_head_base = None
        model.norm = torch.nn.Identity()

        def layer(**kwargs):
            return residual_batch.set_written(
                kwargs["hidden_states"] + 3, kwargs["forward_batch"]
            )

        model.layers = [layer]
        ids = torch.tensor([1])
        batch = SimpleNamespace(input_ids=ids, attn_cp_metadata=None)
        with (
            patch.object(deepseek_v4, "_is_cuda", True),
            patch.object(deepseek_v4, "_is_npu", False),
            patch.object(
                deepseek_v4,
                "get_parallel",
                return_value=SimpleNamespace(attn_dp_size=1),
            ),
            patch.object(deepseek_v4, "get_attn_backend", return_value=object()),
            patch.object(
                deepseek_v4, "get_token_to_kv_pool", return_value=SimpleNamespace()
            ),
            patch.object(deepseek_v4, "check_cuda_graph_backend", return_value=False),
            patch.object(
                deepseek_v4,
                "get_global_expert_distribution_recorder",
                return_value=SimpleNamespace(
                    with_current_layer=lambda i: nullcontext()
                ),
            ),
            patch(
                "sglang.kernels.ops.layernorm.mhc.hc_broadcast",
                side_effect=lambda value, n: value[:, None].repeat(1, n, 1),
            ),
        ):
            result = model(ids, ids, batch, torch.ones(1, 2))
        torch.testing.assert_close(result[0], torch.full((1, 2), 4.0))
        self.assertIsNone(batch.residual_stream)

    def test_nextn_exception_releases_invocation_transport(self):
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        model = nextn.DeepseekV4ModelNextN.__new__(nextn.DeepseekV4ModelNextN)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(hidden_size=2)
        model.hc_mult = 2
        model.enorm = model.hnorm = torch.nn.Identity()
        model.e_proj = model.h_proj = lambda x: (x, None)
        transport = SimpleNamespace(release=Mock())

        def fail(**kwargs):
            batch = kwargs["forward_batch"]
            residual_batch.stream_of(batch).transport = (object(), transport)
            raise RuntimeError("decoder failed")

        model.decoder = fail
        model.hc_head = lambda value, *args: value.mean(1)
        model.hc_head_fn = model.hc_head_scale = model.hc_head_base = None
        model.shared_head = SimpleNamespace(norm=torch.nn.Identity())
        ids = torch.tensor([1])
        batch = SimpleNamespace(
            spec_info=SimpleNamespace(hidden_states=torch.ones(1, 2, 2))
        )
        with (
            patch.object(nextn, "_is_cuda", True),
            patch.object(nextn, "_is_npu", False),
            patch.object(
                nextn, "get_parallel", return_value=SimpleNamespace(attn_dp_size=1)
            ),
            patch.object(nextn, "dsa_use_prefill_cp", return_value=False),
        ):
            with self.assertRaisesRegex(RuntimeError, "decoder failed"):
                model(ids, ids, batch, input_embeds=torch.ones(1, 2))
            self.assertIsNone(batch.residual_stream)
            transport.release.assert_called_once()
            model.decoder = lambda **kwargs: residual_batch.set_written(
                kwargs["hidden_states"], kwargs["forward_batch"]
            )
            result, _ = model(ids, ids, batch, input_embeds=torch.ones(1, 2))
            torch.testing.assert_close(result, torch.full((1, 2), 2.0))
        self.assertIsNone(batch.residual_stream)

    def test_npu_v41_non_arch35_post_dispatch(self):
        cfg = SimpleNamespace(mult=4, pre_from_prev=True)
        x = torch.zeros(2, 128, dtype=torch.bfloat16)
        residual = torch.zeros(2, 4, 128, dtype=torch.bfloat16)
        post_mix = torch.ones(2, 4)
        comb = torch.eye(4).expand(2, -1, -1)
        cann = Mock(return_value=residual)
        fallback = Mock(return_value=residual)
        stub = ModuleType("sgl_kernel_npu.operators.hyper_conn")
        stub.mhc_post_dpskv4 = cann
        with (
            patch.object(mhc, "_model_ops", SimpleNamespace(mhc=npu_mhc)),
            patch.object(npu_mhc, "is_npu_arch35", return_value=False),
            patch.object(npu_mhc, "post_torch", fallback),
            patch.dict(sys.modules, {"sgl_kernel_npu.operators.hyper_conn": stub}),
        ):
            self.assertIs(mhc.post(cfg, x, residual, post_mix, comb), residual)
            cann.assert_called_once_with(x, residual, post_mix, comb)
            cann.reset_mock()
            fallback.assert_not_called()

            invalid_dtype = (x.float(), residual.float(), post_mix, comb)
            mismatched_dtype = (x.half(), residual, post_mix, comb)
            unaligned = (x[:, :8], residual[:, :, :8], post_mix, comb)
            for args in (invalid_dtype, mismatched_dtype, unaligned):
                with self.subTest(
                    shape=args[0].shape,
                    dtype=args[0].dtype,
                    residual_dtype=args[1].dtype,
                ):
                    mhc.post(cfg, *args)
                    fallback.assert_called_once_with(*args)
                    fallback.reset_mock()
            empty = mhc.post(cfg, x[:0], residual[:0], post_mix[:0], comb[:0])
            self.assertEqual(empty.shape, (0, 4, 128))
            fallback.assert_not_called()
            cann.assert_not_called()


class _LinkedLayer(NonCudaDecoderMixin, torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hc_pre_from_prev_sublayer = True
        self.engram = None
        self.weight = torch.nn.Parameter(torch.zeros(1))


class TestBindNext(CustomTestCase):
    def test_weight_update_keeps_parameter_names_after_linking_layers(self):
        """Weight updates need each linked layer's original parameter names."""
        layers = torch.nn.ModuleList(_LinkedLayer() for _ in range(3))
        expected_names = ["0.weight", "1.weight", "2.weight"]

        for _ in range(2):
            for index, layer in enumerate(layers):
                successor = layers[index + 1] if index + 1 < len(layers) else None
                layer.bind_next(successor)

            params = dict(layers.named_parameters())
            self.assertEqual(list(params), expected_names)
            for index, name in enumerate(expected_names):
                self.assertIs(params[name], layers[index].weight)

        self.assertIs(layers[0]._next_layer, layers[1])
        self.assertIs(layers[1]._next_layer, layers[2])
        self.assertIsNone(layers[2]._next_layer)
        layers[0].bind_next(None)
        self.assertIsNone(layers[0]._next_layer)


class TestMhcPrewarm(CustomTestCase):
    def test_load_time_prewarm_skips_mhc_pre_for_pre_from_prev_layers(self):
        """
        Load-time prewarm skips prewarm_mhc_pre when hc_pre_from_prev_sublayer is True
        and calls it when False; both still run mhc_post and the tp_group barrier.
        """
        for pre_from_prev in (True, False):
            with self.subTest(hc_pre_from_prev_sublayer=pre_from_prev):
                layer = deepseek_v4.DeepseekV4DecoderLayer.__new__(
                    deepseek_v4.DeepseekV4DecoderLayer
                )
                torch.nn.Module.__init__(layer)
                layer.hc_pre_from_prev_sublayer = pre_from_prev
                layer.hc_mult, layer.hidden_size = 4, 8
                layer.hc_attn_fn = torch.zeros(24, 32)
                layer.hc_attn_scale = layer.hc_attn_base = None
                layer.rms_norm_eps = layer.hc_eps = 1e-6
                layer.hc_sinkhorn_iters = 20
                layer.input_layernorm = SimpleNamespace(
                    weight=SimpleNamespace(data=None), variance_epsilon=1e-6
                )
                model = deepseek_v4.DeepseekV4ForCausalLM.__new__(
                    deepseek_v4.DeepseekV4ForCausalLM
                )
                torch.nn.Module.__init__(model)
                model._mhc_prewarmed_at_load = False
                model.model = SimpleNamespace(layers=[layer])
                barrier = Mock()
                with (
                    patch.object(deepseek_v4, "_is_npu", False),
                    patch.object(deepseek_v4, "_is_xpu", False),
                    envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.override(True),
                    patch.object(
                        deepseek_v4,
                        "get_parallel",
                        return_value=SimpleNamespace(
                            tp_group=SimpleNamespace(barrier=barrier)
                        ),
                    ),
                    patch(
                        "sglang.kernels.ops.layernorm.mhc.prewarm_mhc_pre"
                    ) as prewarm_pre,
                    patch("sglang.kernels.ops.layernorm.mhc.mhc_post") as post,
                    patch("torch.cuda.synchronize"),
                    patch("torch.cuda.empty_cache"),
                ):
                    model._prewarm_mhc_kernels()
                self.assertEqual(prewarm_pre.called, not pre_from_prev)
                post.assert_called_once()
                barrier.assert_called_once()


if __name__ == "__main__":
    unittest.main()
