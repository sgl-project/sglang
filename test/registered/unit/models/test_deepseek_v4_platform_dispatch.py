"""Non-CUDA platforms keep decoder, draft and operation contracts."""

import unittest
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.models import deepseek_v4
from sglang.srt.models import deepseek_v4_boundary as hc_boundary
from sglang.srt.models import deepseek_v4_dspark as dspark
from sglang.srt.models import deepseek_v4_nextn as nextn
from sglang.srt.models import deepseek_v4_platform_stage as platform_stage
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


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
            patch.object(deepseek_v4, "LayerLoop", hc_boundary.CudaLayerLoop),
            patch.object(deepseek_v4, "_is_npu", False),
            patch.object(
                deepseek_v4,
                "get_parallel",
                return_value=SimpleNamespace(attn_dp_size=1),
            ),
            patch.object(deepseek_v4, "get_attn_backend", return_value=object()),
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
            patch.object(nextn, "LayerLoop", hc_boundary.CudaLayerLoop),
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


class TestLayerLoop(unittest.TestCase):
    """The model, NextN and DSpark loops carry the residual through one interface
    per platform."""

    @staticmethod
    def make_model(layers, taps=None):
        model = deepseek_v4.DeepseekV4Model.__new__(deepseek_v4.DeepseekV4Model)
        torch.nn.Module.__init__(model)
        model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        model.hc_mult = 2
        model.hc_pre_from_prev_sublayer = False
        model.dspark_layers_to_capture = taps
        model.start_layer, model.end_layer = 0, len(layers)
        model._can_run_tbo = lambda batch: False
        model.hc_head = lambda value, *args: value.mean(1)
        model.hc_head_fn = model.hc_head_scale = model.hc_head_base = None
        model.norm = torch.nn.Identity()
        model.layers = layers
        return model

    @staticmethod
    def run_model(model, loop, broadcasts=None):
        def broadcast(value, n):
            streams = value[:, None].repeat(1, n, 1)
            if broadcasts is not None:
                broadcasts.append(weakref.ref(streams))
            return streams

        ids = torch.tensor([1])
        batch = SimpleNamespace(input_ids=ids, attn_cp_metadata=None)
        with (
            patch.object(deepseek_v4, "LayerLoop", loop),
            patch.object(deepseek_v4, "_is_npu", False),
            patch.object(
                deepseek_v4,
                "get_parallel",
                return_value=SimpleNamespace(attn_dp_size=1),
            ),
            patch.object(deepseek_v4, "get_attn_backend", return_value=object()),
            patch.object(deepseek_v4, "check_cuda_graph_backend", return_value=False),
            patch.object(
                deepseek_v4,
                "get_global_expert_distribution_recorder",
                return_value=SimpleNamespace(
                    with_current_layer=lambda i: nullcontext()
                ),
            ),
            patch("sglang.kernels.ops.layernorm.mhc.hc_broadcast", broadcast),
        ):
            return model(ids, ids, batch, torch.ones(1, 2))

    def test_non_cuda_loop_completes_each_deferred_post_once(self):
        class Layer:
            def __init__(self, i):
                self.i = i
                self.calls = []
                self.hc_post = Mock(side_effect=lambda x, r, p, c: x + r + p + c)

            def __call__(self, **kwargs):
                self.calls.append(kwargs)
                h = kwargs["hidden_states"] + self.i + 1
                return h, h * 10, torch.full((1,), float(self.i)), torch.full((1,), 2.0)

        layers = [Layer(0), Layer(1)]
        (result, _), aux = self.run_model(
            self.make_model(layers, taps=[0]), platform_stage.PlatformLayerLoop
        )
        # Layer 1 fuses layer 0's post; the tap reads it completed: 2 + 20 + 0 + 2.
        torch.testing.assert_close(
            layers[1].calls[0]["prev_residual"], torch.full((1, 2, 2), 20.0)
        )
        torch.testing.assert_close(aux, torch.full((1, 2), 24.0))
        layers[0].hc_post.assert_called_once()
        # Only the loop completes the last post: 4 + 40 + 1 + 2.
        layers[1].hc_post.assert_called_once()
        torch.testing.assert_close(result, torch.full((1, 2), 47.0))

    def test_loop_releases_its_input_after_the_first_layer(self):
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        for loop in (hc_boundary.CudaLayerLoop, platform_stage.PlatformLayerLoop):
            with self.subTest(loop=loop.__name__):
                broadcasts = []

                def cuda_layer(i):
                    def run(**kwargs):
                        if i == 1:
                            self.assertIsNone(broadcasts[0]())
                        return residual_batch.set_written(
                            kwargs["hidden_states"] + 1, kwargs["forward_batch"]
                        )

                    return run

                def platform_layer(i):
                    def run(**kwargs):
                        if i == 1:
                            self.assertIsNone(broadcasts[0]())
                        return kwargs["hidden_states"] + 1, None, None, None

                    return run

                make = (
                    cuda_layer if loop is hc_boundary.CudaLayerLoop else platform_layer
                )
                model = self.make_model([make(0), make(1)])
                result, _ = self.run_model(model, loop, broadcasts)
                torch.testing.assert_close(result, torch.full((1, 2), 3.0))

    def test_dspark_model_drives_its_real_stage_classes(self):
        # The loops call the stages by keyword, so the stage classes' own
        # signatures are what this checks; their computation is stubbed.
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        def platform_stage_():
            stage = dspark.DSparkV4PlatformStage.__new__(dspark.DSparkV4PlatformStage)
            torch.nn.Module.__init__(stage)
            stage.hc_pre_from_prev_sublayer = False
            for name in (
                "hc_attn_fn",
                "hc_attn_scale",
                "hc_attn_base",
                "hc_ffn_fn",
                "hc_ffn_scale",
                "hc_ffn_base",
            ):
                setattr(stage, name, object())
            stage.input_layernorm = stage.post_attention_layernorm = torch.nn.Identity()
            stage.hc_pre = lambda value, *args: (value + 0.5, object(), object(), False)
            stage.hc_post = lambda value, residual, *args: value + residual
            stage.self_attn = Mock(
                side_effect=lambda positions, value, batch: value * 2
            )
            stage.self_attn.maybe_use_decode_attn_tp.return_value = nullcontext()
            stage._run_ffn = lambda value, batch: value + 7
            return stage

        def cuda_stage():
            stage = dspark.DSparkV4CudaStage.__new__(dspark.DSparkV4CudaStage)
            torch.nn.Module.__init__(stage)
            return stage

        def decoder_forward(
            self,
            positions,
            hidden_states,
            input_ids,
            forward_batch,
            input_ids_global,
            *,
            allow_cross_layer_fusion,
        ):
            self.assertIsNone(input_ids)
            self.assertFalse(allow_cross_layer_fusion)
            return residual_batch.set_written(hidden_states + 1, forward_batch)

        def stage_step(value):
            first = (value + 0.5) * 2 + value
            return (first + 0.5 + 7) + first

        embed = torch.ones(1, 2, 2)
        for cuda in (False, True):
            with self.subTest(cuda=cuda):
                model = dspark.DeepseekV4ForCausalLMDSpark.__new__(
                    dspark.DeepseekV4ForCausalLMDSpark
                )
                torch.nn.Module.__init__(model)
                model.hc_pre_from_prev_sublayer = False
                make = cuda_stage if cuda else platform_stage_
                model.stages = torch.nn.ModuleList([make(), make()])
                model.forward_embed = lambda ids: embed
                batch = SimpleNamespace()
                loop = (
                    hc_boundary.CudaLayerLoop
                    if cuda
                    else platform_stage.PlatformDSparkLoop
                )
                with (
                    patch.object(dspark, "DSparkLayerLoop", loop),
                    patch.object(
                        dspark,
                        "get_global_expert_distribution_recorder",
                        return_value=SimpleNamespace(disable_this_region=nullcontext),
                    ),
                    patch.object(
                        deepseek_v4.DeepseekV4CudaDecoderLayer,
                        "forward",
                        lambda stage, *args, **kwargs: decoder_forward(
                            self, *args, **kwargs
                        ),
                    ),
                ):
                    out = model(torch.tensor([1]), torch.tensor([0]), batch)
                expected = embed + 2 if cuda else stage_step(stage_step(embed))
                torch.testing.assert_close(out.hidden_states, expected)
                self.assertIsNone(getattr(batch, "residual_stream", None))

    def test_lagged_loop_uses_one_batch_fusion_choice_for_layers_and_source_input(self):
        from sglang.srt.models import deepseek_v4_mhc as mhc

        calls = []

        class Layer:
            def __init__(self, i, fused):
                self.i, self.hc_boundary_fused = i, fused
                self.attn_hc = f"attn_hc{i}"

            def forward_hc_pre_from_prev(self, *, state, **call):
                calls.append(("layer", self.i, sorted(call)))
                return mhc.HcState(state.residual + 1)

        def fused_boundary(model, i, state, *, capture_dspark, **call):
            calls.append(("fused", i, capture_dspark, sorted(call)))
            return mhc.HcState(state.residual + 10)

        model = SimpleNamespace(layers=[Layer(0, True), Layer(1, False)])
        batch = object()
        call = dict(positions=1, input_ids=2, forward_batch=batch, input_ids_global=4)
        for fused_step in (False, True):
            with self.subTest(fused_step=fused_step):
                calls.clear()
                policy = Mock(return_value=fused_step)
                with (
                    patch.object(platform_stage, "_is_hip", True),
                    patch.object(
                        platform_stage,
                        "_hip",
                        SimpleNamespace(fused_boundary_this_step=policy),
                    ),
                    patch.object(
                        platform_stage, "forward_layer_fused_boundary", fused_boundary
                    ),
                    patch.object(
                        platform_stage,
                        "fused_boundary_attn_input",
                        side_effect=lambda layer, state: ("fused input", layer.i),
                    ),
                    patch.object(
                        platform_stage.mhc,
                        "combine",
                        side_effect=lambda hc, state: ("combine", hc),
                    ),
                ):
                    loop = platform_stage.PlatformLaggedLayerLoop.for_model(
                        model, batch, capture_dspark=True
                    )
                    carry = loop.enter_state(mhc.HcState(torch.zeros(1)), batch)
                    self.assertEqual(
                        loop.state_before(0, carry, batch, None), (carry, carry)
                    )
                    for i in range(2):
                        carry = loop.run(i, carry, **call)
                    expected_input = (
                        ("fused input", 0) if fused_step else ("combine", "attn_hc0")
                    )
                    self.assertEqual(loop.source_input(0, carry), expected_input)
                    self.assertEqual(
                        loop.source_input(1, carry), ("combine", "attn_hc1")
                    )
                policy.assert_called_once_with(batch)
                state = loop.leave(carry, batch)
                torch.testing.assert_close(
                    state.residual, torch.full((1,), 11.0 if fused_step else 2.0)
                )
                keys = sorted(call)
                first = ("fused", 0, True, keys) if fused_step else ("layer", 0, keys)
                self.assertEqual(calls, [first, ("layer", 1, keys)])

    def test_dspark_loop_returns_the_lagged_pre_with_the_streams(self):
        def stage(i, lagged):
            def run(*, positions, hidden_states, forward_batch, prev_pre):
                self.assertEqual(prev_pre, None if i == 0 or not lagged else 0.0)
                return hidden_states + 1, (float(i) if lagged else None)

            return run

        for lagged in (False, True):
            with self.subTest(lagged=lagged):
                loop = platform_stage.PlatformDSparkLoop(
                    [stage(0, lagged), stage(1, lagged)]
                )
                carry = loop.enter(torch.zeros(1), None)
                for i in range(2):
                    carry = loop.run(i, carry, positions=None, forward_batch=None)
                out = loop.leave(carry, None)
                if lagged:
                    torch.testing.assert_close(out.residual, torch.full((1,), 2.0))
                    self.assertEqual(out.pre, 1.0)
                else:
                    torch.testing.assert_close(out, torch.full((1,), 2.0))


if __name__ == "__main__":
    unittest.main()
