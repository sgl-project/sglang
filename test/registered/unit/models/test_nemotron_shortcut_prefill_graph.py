"""Nemotron Shortcut's breakable prefill CUDA graph adapter on CPU: the wrapper
exposes the layer stack only when the backend is selected, declares its plain
MLP blocks to the graph setup, and the forward routes through the wrapper."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (  # noqa: E402
    has_hybrid_graph_handlers,
)
from sglang.srt.models.nemotron_shortcut import (  # noqa: E402
    NemotronShortcutForConditionalGeneration,
    NemotronShortcutModel,
)

_MODEL = "sglang.srt.models.nemotron_shortcut"

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

LAYER_TYPES = ["linear_attention", "mlp", "shortcut_moe_attn", "shortcut_moe_gdp"]


def _wrapper() -> NemotronShortcutModel:
    """A wrapper around a stub text stack (no weights)."""
    wrapper = object.__new__(NemotronShortcutModel)
    torch.nn.Module.__init__(wrapper)
    text = torch.nn.Module()
    text.config = SimpleNamespace(layer_types=list(LAYER_TYPES))
    text.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in LAYER_TYPES])
    text.embed_tokens = torch.nn.Identity()
    text.forward = MagicMock(return_value="hidden")
    wrapper.language_model = text
    return wrapper


class TestPrefillGraphAdapter(CustomTestCase):
    def test_layers_hidden_unless_breakable_backend(self):
        wrapper = _wrapper()
        with patch(f"{_MODEL}._prefill_graph_enabled", return_value=False):
            with self.assertRaises(AttributeError):
                wrapper.layers
        with patch(f"{_MODEL}._prefill_graph_enabled", return_value=True):
            self.assertIs(wrapper.layers, wrapper.language_model.layers)

    def test_capability_flag_and_dense_layers(self):
        wrapper = _wrapper()
        self.assertTrue(wrapper.supports_hybrid_prefill_graph)
        self.assertEqual(wrapper.hybrid_prefill_graph_dense_layers, frozenset({1}))

    def test_forward_delegates_to_text_stack(self):
        wrapper = _wrapper()
        batch = object()
        out = wrapper.forward("ids", "pos", batch, input_embeds="emb")
        self.assertEqual(out, "hidden")
        wrapper.language_model.forward.assert_called_once_with("ids", batch, "emb")


class TestHandlerCheck(CustomTestCase):
    ATTN = ["a", None, "a", "a"]
    MOE = [None, None, "m", "m"]

    def _check(self, **kw):
        return has_hybrid_graph_handlers(
            attention_layers=self.ATTN,
            moe_layers=self.MOE,
            start_layer=0,
            end_layer=4,
            **kw,
        )

    def test_plain_mlp_block_is_a_gap_unless_declared(self):
        self.assertFalse(self._check())
        self.assertTrue(self._check(dense_layers={1}))

    def test_declared_layer_does_not_hide_other_gaps(self):
        self.assertFalse(self._check(dense_layers={2}))


class TestForwardRouting(CustomTestCase):
    def _model(self):
        model = object.__new__(NemotronShortcutForConditionalGeneration)
        torch.nn.Module.__init__(model)
        model.has_vision = False
        embed = MagicMock(return_value="embeds")
        model.model = MagicMock()
        model.model.language_model.embed_tokens = embed
        model.model.return_value = "hidden"
        model.model.language_model.return_value = "eager_hidden"
        model.logits_processor = MagicMock(side_effect=lambda i, h, *_: h)
        model.lm_head = None
        return model

    def _run(self, model, enabled, mm=False):
        batch = SimpleNamespace(contains_mm_inputs=lambda: mm)
        with patch(f"{_MODEL}._prefill_graph_enabled", return_value=enabled):
            return model.forward(torch.zeros(2), torch.zeros(2), batch)

    def test_routes_through_wrapper_when_enabled(self):
        model = self._model()
        self.assertEqual(self._run(model, True), "hidden")
        model.model.assert_called_once()
        self.assertEqual(model.model.call_args.kwargs["input_embeds"], "embeds")

    def test_default_path_unchanged_when_disabled(self):
        model = self._model()
        self.assertEqual(self._run(model, False), "eager_hidden")
        model.model.assert_not_called()

    def test_image_batch_goes_through_the_wrapper(self):
        model = self._model()
        model.has_vision = True
        with patch(
            f"{_MODEL}.general_mm_embed_routine", return_value="hidden"
        ) as routine:
            self.assertEqual(self._run(model, True, mm=True), "hidden")
        kwargs = routine.call_args.kwargs
        self.assertIs(kwargs["language_model"], model.model)
        self.assertIn("positions", kwargs)
        model.model.language_model.assert_not_called()

    def test_wrapper_exposes_input_embeddings(self):
        wrapper = _wrapper()
        self.assertIs(
            wrapper.get_input_embeddings(), wrapper.language_model.embed_tokens
        )


if __name__ == "__main__":
    unittest.main()
