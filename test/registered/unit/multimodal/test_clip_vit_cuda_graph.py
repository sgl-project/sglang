# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Unit tests for the CLIP encoder CUDA graph runner (LLaVA vision tower)."""

import unittest

import torch

from sglang.srt.models.clip import CLIPEncoder
from sglang.srt.multimodal.clip_vit_cuda_graph_runner import CLIPEncoderCudaGraphRunner
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=8, stage="base-b", runner_config="1-gpu-small")


def _tiny_vision_config():
    from transformers import CLIPVisionConfig

    return CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=14,
        patch_size=7,
        layer_norm_eps=1e-5,
        attention_dropout=0.0,
    )


@unittest.skipIf(not torch.cuda.is_available(), "requires CUDA")
class TestCLIPEncoderCudaGraph(CustomTestCase):
    def setUp(self):
        # Parallel layers read group/width state at construction time; publish
        # a single-GPU parallel config for the standalone test context.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")
        torch.manual_seed(0)

    def _make_encoder(self):
        encoder = CLIPEncoder(_tiny_vision_config()).to("cuda").half().eval()
        # sglang parallel-linear weights are `torch.empty` until load_weights
        # fills them; initialize deterministically for the standalone test.
        with torch.no_grad():
            for p in encoder.parameters():
                p.normal_(0.0, 0.02)
        return encoder

    def test_graph_replay_matches_eager(self):
        encoder = self._make_encoder()
        runner = CLIPEncoderCudaGraphRunner(encoder)

        B, S, H = 2, 4, 32
        x = torch.randn(B, S, H, device="cuda", dtype=torch.half)

        with torch.no_grad():
            eager_out = encoder(x.clone(), attention_mask=None)
            graph_out = runner.run(x.clone())

        self.assertTrue(torch.allclose(eager_out, graph_out, atol=2e-2, rtol=2e-2))

    def test_graph_replay_all_hidden_states_matches_eager(self):
        encoder = self._make_encoder()
        runner = CLIPEncoderCudaGraphRunner(encoder)

        B, S, H = 1, 9, 32
        x = torch.randn(B, S, H, device="cuda", dtype=torch.half)

        with torch.no_grad():
            eager_list = encoder(
                x.clone(), attention_mask=None, return_all_hidden_states=True
            )
            graph_list = runner.run(x.clone(), return_all_hidden_states=True)

        self.assertEqual(len(graph_list), len(eager_list))
        for eager_t, graph_t in zip(eager_list, graph_list):
            self.assertTrue(torch.allclose(eager_t, graph_t, atol=2e-2, rtol=2e-2))

    def test_replay_updates_with_new_input(self):
        encoder = self._make_encoder()
        runner = CLIPEncoderCudaGraphRunner(encoder)

        x1 = torch.randn(2, 4, 32, device="cuda", dtype=torch.half)
        x2 = torch.randn(2, 4, 32, device="cuda", dtype=torch.half)

        out1 = runner.run(x1)
        out2 = runner.run(x2)

        # same shape -> single captured graph (replay, not re-capture)
        self.assertEqual(len(runner.graphs), 1)
        # the second replay must reflect the new input, not stale buffers
        self.assertFalse(torch.allclose(out1, out2))

        with torch.no_grad():
            eager_out2 = encoder(x2, attention_mask=None)
        self.assertTrue(torch.allclose(eager_out2, out2, atol=2e-2, rtol=2e-2))

    def test_different_shapes_get_separate_graphs(self):
        encoder = self._make_encoder()
        runner = CLIPEncoderCudaGraphRunner(encoder)

        xa = torch.randn(1, 4, 32, device="cuda", dtype=torch.half)
        xb = torch.randn(2, 4, 32, device="cuda", dtype=torch.half)

        runner.run(xa)
        runner.run(xb)
        self.assertEqual(len(runner.graphs), 2)

        with torch.no_grad():
            eager_b = encoder(xb, attention_mask=None)
        self.assertTrue(torch.allclose(eager_b, runner.run(xb), atol=2e-2, rtol=2e-2))

    def test_capture_does_not_recurse_through_model_routing(self):
        # Server path: the encoder owns the runner and its forward routes to
        # `run()` when enable_cg is set. Capture must temporarily bypass that
        # routing, otherwise `run() -> create_graph -> encoder() -> run()`
        # recurses infinitely (observed as RecursionError during decode
        # CUDA graph capture with the flag enabled).
        encoder = self._make_encoder()
        encoder.enable_cg = True
        encoder.cuda_graph_runner = CLIPEncoderCudaGraphRunner(encoder)

        x = torch.randn(2, 4, 32, device="cuda", dtype=torch.half)
        with torch.no_grad():
            out = encoder(x, attention_mask=None)  # routes to runner, captures

        self.assertEqual(len(encoder.cuda_graph_runner.graphs), 1)

        # true eager reference: same module without the routing flag
        encoder.enable_cg = False
        with torch.no_grad():
            eager_out = encoder(x.clone(), attention_mask=None)
        encoder.enable_cg = True
        self.assertTrue(torch.allclose(eager_out, out, atol=2e-2, rtol=2e-2))


if __name__ == "__main__":
    unittest.main()
