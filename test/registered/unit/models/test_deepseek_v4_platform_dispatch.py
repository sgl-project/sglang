"""Non-CUDA platforms keep decoder, draft and operation contracts."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.models import deepseek_v4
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


class _FakeForwardMode:
    def __init__(self, *, extend=True, decode_or_idle=False, target_verify=False):
        self._extend = extend
        self._decode_or_idle = decode_or_idle
        self._target_verify = target_verify

    def is_extend(self):
        return self._extend

    def is_draft_extend_v2(self):
        return False

    def is_decode_or_idle(self):
        return self._decode_or_idle

    def is_target_verify(self):
        return self._target_verify


class TestNextNMultimodalInputs(unittest.TestCase):
    """Draft nextn must remap MM hash sentinels and inject target mm embeds."""

    def _model(self, image_token_id=3):
        model = nextn.DeepseekV4ModelNextN.__new__(nextn.DeepseekV4ModelNextN)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(image_token_id=image_token_id, hidden_size=4)
        model.embed_tokens = torch.nn.Embedding(32, 4)
        return model

    def _batch(
        self,
        mm_embeds=None,
        mm_inputs=None,
        *,
        mode=None,
        contains_mm=None,
        input_ids_global=None,
    ):
        has_mm = (
            contains_mm
            if contains_mm is not None
            else (
                mm_embeds is not None
                or (mm_inputs is not None and any(x is not None for x in mm_inputs))
            )
        )
        ns = SimpleNamespace(
            mm_input_embeds=mm_embeds,
            mm_inputs=mm_inputs,
            forward_mode=mode or _FakeForwardMode(),
            contains_mm_inputs=lambda: has_mm,
            extend_start_loc=torch.tensor([0]),
            extend_seq_lens=torch.tensor([4]),
        )
        if input_ids_global is not None:
            ns.input_ids_global = input_ids_global
        return ns

    def test_sentinels_remapped_before_embedding(self):
        model = self._model()
        pad = nextn.MM_PAD_SHIFT_VALUE
        ids = torch.tensor([5, pad + 17, pad + 19, 7])
        batch = self._batch(mm_embeds=torch.randn(4, 4))
        safe = model._remap_mm_sentinels(ids, batch)
        torch.testing.assert_close(safe, torch.tensor([5, 3, 3, 7]))
        self.assertTrue(bool((safe < 32).all()))

    def test_mm_input_embeds_injection_parity(self):
        model = self._model()
        pad = nextn.MM_PAD_SHIFT_VALUE
        ids = torch.tensor([5, pad + 17, pad + 19, 7])
        batch = self._batch(mm_embeds=torch.randn(4, 4))
        mm = batch.mm_input_embeds.clone()
        safe = model._remap_mm_sentinels(ids, batch)
        out = model.embed_input_ids(safe, batch)
        torch.testing.assert_close(out[:-1], mm[:-1])
        torch.testing.assert_close(out[-1], model.embed_tokens(torch.tensor(7)))
        self.assertIs(out, batch.mm_input_embeds)

    def test_missing_image_token_id_falls_back_to_zero(self):
        model = self._model(image_token_id=None)
        pad = nextn.MM_PAD_SHIFT_VALUE
        ids = torch.tensor([pad + 1, 4])
        safe = model._remap_mm_sentinels(ids, self._batch(mm_embeds=torch.zeros(2, 4)))
        torch.testing.assert_close(safe, torch.tensor([0, 4]))

    def test_pure_text_and_decode_fast_paths_untouched(self):
        model = self._model()
        ids = torch.tensor([1, 2, 3, 4])
        for batch in (
            self._batch(mm_inputs=None),
            self._batch(mm_inputs=[None, None]),
            self._batch(
                mm_inputs=[object()],
                mode=_FakeForwardMode(extend=False, decode_or_idle=True),
            ),
        ):
            self.assertIs(model._remap_mm_sentinels(ids, batch), ids)
            out = model.embed_input_ids(ids, batch)
            torch.testing.assert_close(out, model.embed_tokens(ids))

    def test_forward_passes_remapped_ids_to_decoder(self):
        model = self._model()
        model.hc_mult = 2
        model.enorm = model.hnorm = torch.nn.Identity()
        model.e_proj = model.h_proj = lambda x: (x, None)
        model.hc_head = lambda value, *args: value.mean(1)
        model.hc_head_fn = model.hc_head_scale = model.hc_head_base = None
        model.shared_head = SimpleNamespace(norm=torch.nn.Identity())
        seen = {}

        def fake_decoder(**kwargs):
            seen["input_ids"] = kwargs["input_ids"]
            seen["input_ids_global"] = kwargs["input_ids_global"]
            return kwargs["hidden_states"], None, None, None

        model.decoder = fake_decoder
        pad = nextn.MM_PAD_SHIFT_VALUE
        ids = torch.tensor([5, pad + 17, pad + 19, 7])
        batch = self._batch(mm_embeds=torch.randn(4, 4))
        batch.spec_info = SimpleNamespace(hidden_states=torch.ones(4, 2, 4))
        with (
            patch.object(nextn, "_is_cuda", False),
            patch.object(nextn, "_is_npu", False),
            patch.object(
                nextn, "get_parallel", return_value=SimpleNamespace(attn_dp_size=1)
            ),
            patch.object(nextn, "dsa_use_prefill_cp", return_value=False),
        ):
            model.forward(ids, torch.arange(4), batch)
        expected = torch.tensor([5, 3, 3, 7])
        torch.testing.assert_close(seen["input_ids"], expected)
        self.assertIs(seen["input_ids_global"], seen["input_ids"])


if __name__ == "__main__":
    unittest.main()
