"""DFlare gates must follow the captured layer order and respond to each token."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import Qwen3Config

from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
from sglang.kernels.spec import KernelBackend
from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.srt.speculative.dflare_fusion import DFlareFusion
from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.parallel_groups import ModelContextTestCase

register_cuda_ci(est_time=13, stage="base-b", runner_config="1-gpu-small")


def _model(fusion_type="adaptive_cross_layer"):
    config = Qwen3Config(
        hidden_size=8,
        target_hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        max_position_embeddings=128,
        dflash_config={"target_layer_ids": [0, 2, 5], "fusion_type": fusion_type},
    )
    return DFlashDraftModel(config)


def _weights():
    gen = torch.Generator().manual_seed(128)
    return [
        ("model.fusion.gate_weight", torch.randn(3, 16, generator=gen) / 4),
        ("model.fc.weight", torch.randn(8, 16, generator=gen)),
        ("model.hidden_norm.weight", torch.rand(8, generator=gen)),
    ]


class TestDFlareRuntime(ModelContextTestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(set_fused_op_backend, get_fused_op_backend())
        set_fused_op_backend(KernelBackend.TORCH)

    def test_default_keeps_concatenated_projection(self):
        model = _model(None)
        gen = torch.Generator().manual_seed(15)
        fc = torch.randn(8, 48, generator=gen)
        model.load_weights([("fc.weight", fc), ("hidden_norm.weight", torch.ones(8))])
        features = torch.randn(7, 48, generator=gen)
        expected = model.hidden_norm(F.linear(features, fc))
        self.assertTrue(torch.equal(model.project_target_hidden(features), expected))

    def test_worker_projects_in_capture_order(self):
        model = _model()
        weights = _weights()
        model.load_weights(weights)
        gate, fc, norm = (w for _, w in weights)
        features = torch.randn(7, 3, 16, generator=torch.Generator().manual_seed(7))
        logits = torch.stack([features[:, i] @ w for i, w in enumerate(gate)], dim=1)
        probs = logits.softmax(dim=1)
        fused = (features * probs.unsqueeze(-1)).sum(dim=1)
        expected = F.rms_norm(F.linear(fused, fc), (8,), norm, model.rms_norm_eps)

        written = torch.empty_like(expected)
        worker = SimpleNamespace(
            draft_model=model,
            model_runner=SimpleNamespace(device=features.device),
            draft_parallel_layout=DraftParallelLayout(tp_group=None, attn_tp_size=1),
            lilicorr=None,
            _use_fused_kv_materialize=False,
            _append_target_hidden_sequential=lambda ctx_hidden, **_: written.copy_(
                ctx_hidden
            ),
        )
        self.assertEqual(
            model.target_hidden_width, features.shape[1] * features.shape[2]
        )
        for captures in (features, features.flatten(1)):
            written.fill_(float("nan"))
            DFlashWorkerV2._append_target_hidden_to_draft_kv_by_loc(
                worker,
                target_hidden=captures,
                cache_loc=torch.arange(7),
                positions=torch.arange(7),
            )
            torch.testing.assert_close(written, expected)
        for layer in range(3):
            changed = features.clone()
            changed[:, layer, 0] += 1
            self.assertFalse(
                torch.allclose(model.project_target_hidden(changed), expected)
            )

    def test_rejects_ambiguous_captures_and_incompatible_weights(self):
        for ids in (None, [], [0, 0], [2, 0], [1.5, 2], [-1, 2]):
            with (
                self.subTest(ids=ids),
                self.assertRaisesRegex(ValueError, "target_layer_ids"),
            ):
                parse_dflash_draft_config(
                    draft_hf_config={"fusion_type": "dflare", "target_layer_ids": ids}
                )
        model = _model("dflare")
        with self.assertRaisesRegex(ValueError, "capture order"):
            model.draft_config.validate_dflare_capture([0, 5, 2])
        weights = _weights()
        with self.assertRaisesRegex(ValueError, "missing.*gate_weight"):
            model.load_weights(weights[1:])
        with self.assertRaisesRegex(ValueError, "gate_weight shape"):
            model.load_weights([("fusion.gate_weight", torch.zeros(2, 16))])
        with self.assertRaisesRegex(ValueError, "fc.weight shape"):
            model.load_weights([("fc.weight", torch.zeros(8, 48))])
        model.load_weights(weights)
        model.load_weights([("fusion.gate_weight", torch.zeros(3, 16))])
        model.begin_full_weight_load()
        with self.assertRaisesRegex(ValueError, "missing.*gate_weight"):
            model.load_weights(weights[1:])
        for shape in ((7, 32), (7, 2, 24), (7, 3, 15)):
            with (
                self.subTest(shape=shape),
                self.assertRaisesRegex(ValueError, "DFlare"),
            ):
                model.project_target_hidden(torch.zeros(shape))

    def test_fp16_gate_scores_can_exceed_the_fp16_range(self):
        fusion = DFlareFusion(num_layers=2, hidden_size=128).half()
        fusion.gate_weight.fill_(32)
        features = torch.full((1, 2, 128), 16.0, dtype=torch.float16)
        features[:, 1] *= 2
        torch.testing.assert_close(fusion(features), features[:, 1])
        if torch.cuda.is_available():
            torch.testing.assert_close(
                fusion.cuda()(features.cuda()).cpu(), features[:, 1]
            )

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA graph replay")
    @torch.inference_mode()
    def test_replay_matches_cpu_across_layouts_and_dtypes(self):
        gen = torch.Generator().manual_seed(42)
        for dtype, tol in (
            (torch.float32, 1e-5),
            (torch.float16, 0.003),
            (torch.bfloat16, 0.025),
        ):
            cpu = _model().to(dtype)
            gpu = _model().to(device="cuda", dtype=dtype)
            cpu.load_weights(_weights())
            gpu.load_weights(_weights())
            for tokens in (1, 7, 64):
                with self.subTest(dtype=dtype, tokens=tokens):
                    x = torch.randn(tokens, 3, 16, generator=gen).to(dtype)
                    static = x.cuda().flatten(1)
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        gpu.project_target_hidden(static)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        actual = gpu.project_target_hidden(static)
                    for inputs in (x, -x):
                        weights = cpu.fusion.layer_weights(inputs)
                        torch.testing.assert_close(weights.sum(1), torch.ones(tokens))
                        expected = cpu.project_target_hidden(inputs)
                        static.copy_(inputs.flatten(1))
                        graph.replay()
                        torch.testing.assert_close(
                            actual.cpu(), expected, atol=tol, rtol=tol
                        )
                        torch.testing.assert_close(
                            actual, gpu.project_target_hidden(static), atol=0, rtol=0
                        )


if __name__ == "__main__":
    unittest.main()
