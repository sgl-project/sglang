"""DFlash2 lattice scores and greedy draft tokens on Ascend."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.srt.models import dflash
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=45, suite="extra-b-test-1-npu-a3")


class TestDFlash2ScoreEdgesNPU(CustomTestCase):
    @torch.inference_mode()
    def _check(self, batch, slots, rank, k=16):
        vocab = 1024
        rng = torch.Generator().manual_seed(42)
        selector = dflash.CandidateSelector(
            hidden_size=rank, vocab_size=vocab, state_rank=rank, top_k=k
        ).bfloat16()
        for param in selector.parameters():
            param.normal_(std=0.25, generator=rng)
        selector = selector.to("npu")
        block_ids = torch.randint(vocab, (batch, slots + 1), generator=rng).to("npu")
        anchors = block_ids[:, 0]
        ids = torch.randint(vocab, (batch, slots, k), generator=rng).to("npu")
        unary = torch.randn(batch, slots, k, generator=rng).to("npu")
        states = torch.randn(batch, slots, rank, generator=rng).bfloat16().to("npu")

        # Force a tie between distinct candidates in the first request.
        ids[0, 0, :2] = torch.arange(2, device="npu")
        unary[0, 0, :2] = 100
        states[0, 0] = 0

        def build():
            return selector.build_lattice(
                candidate_ids=ids,
                unary_logits=unary,
                hidden_states=states,
                anchor_token_ids=anchors,
            )

        graph = torch.npu.NPUGraph()
        with (
            model_capture_mode(),
            patch.object(dflash, "_score_edges", wraps=dflash._score_edges) as fallback,
        ):
            build()
            fallback.reset_mock()
            with torch.npu.graph(graph):
                actual = build()
        self.assertEqual(fallback.called, k != 16)

        # Replay must read the new strided anchors, including at batch boundaries.
        anchors.copy_(block_ids[:, -1])
        # A middle slot supplies successors here and predecessors at the next slot.
        middle = ids[:, slots // 2]
        middle.copy_((middle + 1) % vocab)
        graph.replay()
        expected = build()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

        tokens, _ = selector.sample_path(
            candidate_ids=ids,
            scores=actual,
            uniforms=torch.zeros(batch, slots, device="npu"),
            temperatures=torch.ones(batch, device="npu"),
            greedy_mask=torch.ones(batch, dtype=torch.bool, device="npu"),
        )
        rows = torch.arange(batch, device="npu")
        index = torch.zeros_like(rows)
        path = []
        for slot in range(slots):
            index = expected[rows, slot, index].argmax(-1)
            path.append(ids[rows, slot, index])
        torch.testing.assert_close(tokens, torch.stack(path, dim=1))

    def test_greedy_lattice(self):
        self._check(batch=3, slots=7, rank=256)
        self._check(batch=2, slots=15, rank=128)

    def test_other_top_k_uses_torch(self):
        self._check(batch=2, slots=3, rank=128, k=8)


if __name__ == "__main__":
    unittest.main()
