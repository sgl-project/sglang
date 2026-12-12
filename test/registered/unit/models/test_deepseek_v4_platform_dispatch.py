"""Non-CUDA platforms keep decoder, draft and operation contracts."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.models import deepseek_v4
from sglang.srt.models import deepseek_v4_nextn as nextn
from sglang.srt.models.deepseek_v4_platform_stage import NonCudaDecoderMixin
from sglang.srt.runtime_context import override_platform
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

    def test_hc_stats_stream_on_sm80_sm90_and_blackwell(self):
        pre_from_prev = SimpleNamespace(hc_pre_from_prev_sublayer=True)
        archs = {
            "sm80": dict(is_sm80=True, is_sm90=False, is_blackwell=False),
            "sm90": dict(is_sm80=False, is_sm90=True, is_blackwell=False),
            "blackwell": dict(is_sm80=False, is_sm90=False, is_blackwell=True),
            "other": dict(is_sm80=False, is_sm90=False, is_blackwell=False),
        }
        for name, facts in archs.items():
            with (
                self.subTest(arch=name),
                override_platform(**facts),
                patch.object(deepseek_v4, "_is_cuda", True),
                envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(True),
            ):
                self.assertEqual(
                    deepseek_v4._use_hc_stats_stream(pre_from_prev), name != "other"
                )

    def test_hc_stats_stream_needs_cuda_overlap_and_pre_from_prev(self):
        sm80 = dict(is_sm80=True, is_sm90=False, is_blackwell=False)
        with override_platform(**sm80):
            with (
                patch.object(deepseek_v4, "_is_cuda", True),
                envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(True),
            ):
                self.assertFalse(
                    deepseek_v4._use_hc_stats_stream(
                        SimpleNamespace(hc_pre_from_prev_sublayer=False)
                    )
                )
                self.assertFalse(deepseek_v4._use_hc_stats_stream(SimpleNamespace()))
            pre_from_prev = SimpleNamespace(hc_pre_from_prev_sublayer=True)
            with (
                patch.object(deepseek_v4, "_is_cuda", True),
                envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(False),
            ):
                self.assertFalse(deepseek_v4._use_hc_stats_stream(pre_from_prev))
            with (
                patch.object(deepseek_v4, "_is_cuda", False),
                envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(True),
            ):
                self.assertFalse(deepseek_v4._use_hc_stats_stream(pre_from_prev))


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


if __name__ == "__main__":
    unittest.main()
