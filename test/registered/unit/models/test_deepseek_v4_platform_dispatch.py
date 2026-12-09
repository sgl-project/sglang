"""Non-CUDA platforms keep decoder, draft and operation contracts."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.models import deepseek_v4
from sglang.srt.models import deepseek_v4_nextn as nextn
from sglang.test.ci.ci_register import register_cpu_ci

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


class _LinkedLayer(platform_stage.NonCudaDecoderMixin, torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hc_pre_from_prev_sublayer = True
        self.engram = None
        self.weight = torch.nn.Parameter(torch.zeros(1))


class TestBindNext(unittest.TestCase):
    def test_linked_layers_keep_their_own_parameter_names(self):
        """A layer linked to its successor must not adopt it as a submodule,
        or weight updates after the first load miss layers 1 and up."""
        layers = torch.nn.ModuleList(_LinkedLayer() for _ in range(3))
        for _ in range(2):  # post_load_weights relinks after every load
            for i, layer in enumerate(layers):
                layer.bind_next(layers[i + 1] if i + 1 < len(layers) else None)

        self.assertEqual(
            [name for name, _ in layers.named_parameters()],
            ["0.weight", "1.weight", "2.weight"],
        )
        self.assertIs(layers[0]._next_layer, layers[1])


if __name__ == "__main__":
    unittest.main()
