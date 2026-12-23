"""PP prefill must carry merged embeddings to the draft without changing graph state."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
    _slice_output_rows,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _batch(embeds=None, mode=ForwardMode.EXTEND, spec=SpeculativeAlgorithm.EAGLE):
    return SimpleNamespace(
        mm_input_embeds=embeds, forward_mode=mode, spec_algorithm=spec
    )


class TestPPMultimodalInputs(CustomTestCase):
    def test_intermediate_stage_preserves_inputs_and_model_payload(self):
        embeds = torch.arange(12).view(3, 4)
        hidden = torch.zeros_like(embeds)
        topk = torch.ones(3, 2, dtype=torch.int32)
        first = PPProxyTensors({"hidden_states": hidden, "topk_indices": topk})
        wire = first.with_mm_input_embeds(_batch(embeds))
        middle = _batch()
        model_inputs = wire.unpack_mm_input_embeds(middle)
        self.assertEqual(set(model_inputs.tensors), {"hidden_states", "topk_indices"})
        self.assertIs(model_inputs["hidden_states"], hidden)
        self.assertIs(model_inputs["topk_indices"], topk)
        self.assertIs(wire["mm_input_embeds"], embeds)

        # The next stage produces its own proxy, possibly with different keys.
        residual = torch.empty_like(hidden)
        next_proxy = PPProxyTensors({"hidden_states": hidden, "residual": residual})
        last = _batch()
        received = next_proxy.with_mm_input_embeds(middle).unpack_mm_input_embeds(last)
        self.assertIs(last.mm_input_embeds, embeds)
        self.assertIs(received["residual"], residual)
        self.assertNotIn("mm_input_embeds", received.tensors)

    def test_graph_reuse_trims_padding_and_does_not_leak_images(self):
        captured = PPProxyTensors({"hidden_states": torch.zeros(4, 8)})
        for value in (1, None, 2):
            embeds = None if value is None else torch.full((4, 4), value)
            batch = _batch(embeds, ForwardMode.MIXED, SpeculativeAlgorithm.EAGLE3)
            output = _slice_output_rows(captured.with_mm_input_embeds(batch), 3)
            self.assertNotIn("mm_input_embeds", captured.tensors)
            self.assertEqual(output["hidden_states"].shape, (3, 8))
            if embeds is None:
                self.assertNotIn("mm_input_embeds", output.tensors)
            else:
                torch.testing.assert_close(output["mm_input_embeds"], embeds[:3])

    def test_full_graph_wrapper_exports_embeddings_from_its_unpadded_copy(self):
        live = _batch()
        live.input_ids = live.positions = torch.arange(3)
        static = _batch()
        static.attn_tp_sequence_sharded = False
        proxy = PPProxyTensors({"hidden_states": torch.zeros(4, 8)})
        embeds = torch.ones(3, 4)

        def forward(input_ids, positions, batch):
            self.assertIsNot(batch, live)
            self.assertIsNot(batch, static)
            batch.mm_input_embeds = embeds
            return proxy

        runner = SimpleNamespace(
            _is_full_backend=True,
            _use_draft_input_embeds=False,
            layer_model=SimpleNamespace(forward=None),
            model_runner=SimpleNamespace(model=SimpleNamespace(forward=forward)),
            _prefill_forward_context=lambda *args, **kwargs: nullcontext(),
        )
        output = PrefillCudaGraphRunner._execute_body_capture(
            runner, live, static, static_num_tokens=4, raw_num_tokens=3, shape_key=None
        )
        self.assertIsNone(live.mm_input_embeds)
        self.assertIs(output.with_mm_input_embeds(static)["mm_input_embeds"], embeds)
        self.assertNotIn("mm_input_embeds", proxy.tensors)

    def test_no_extra_payload_outside_speculative_prefill(self):
        proxy = PPProxyTensors({"hidden_states": torch.zeros(3, 4)})
        embeds = torch.ones(3, 4)
        for batch in (
            _batch(),
            _batch(embeds, spec=None),
            _batch(embeds, spec=SpeculativeAlgorithm.NONE),
            _batch(embeds, spec=SpeculativeAlgorithm.NGRAM),
            _batch(embeds, ForwardMode.DECODE),
            _batch(embeds, ForwardMode.TARGET_VERIFY),
            _batch(embeds, ForwardMode.DRAFT_EXTEND_V2),
        ):
            with self.subTest(mode=batch.forward_mode, spec=batch.spec_algorithm):
                self.assertIs(proxy.with_mm_input_embeds(batch), proxy)
                self.assertIs(proxy.unpack_mm_input_embeds(batch), proxy)


if __name__ == "__main__":
    unittest.main()
