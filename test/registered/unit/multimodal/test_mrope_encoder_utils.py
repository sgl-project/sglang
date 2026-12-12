"""CPU coverage for mRoPE DP vision-encoder helpers."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.multimodal.mm_utils import (
    _pad_mrope_vision_embeddings_for_tp_gather,
    gather_dp_encoder_embeddings,
    get_dp_encoder_lb_assignment,
    run_dp_sharded_mrope_vision_model,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _RecordingGather:
    def __init__(self):
        self.input = None

    def all_gather(self, input_, dim):
        self.input = input_
        rank_zero_embeddings = torch.full_like(input_, 99)
        return torch.cat([rank_zero_embeddings, input_], dim=dim)


class _SimulatedAttnTpGroup:
    """Plays each rank in turn: records every rank's collective input on the first
    pass, then returns what the real collective would on the replay."""

    def __init__(self, world_size):
        self.world_size = world_size
        self.rank_in_group = 0
        self.sent = {}
        self.replay = False

    def all_gather(self, input_, dim):
        if self.replay:
            return torch.cat([self.sent[r] for r in range(self.world_size)], dim=dim)
        self.sent[self.rank_in_group] = input_.clone()
        return torch.cat([input_] * self.world_size, dim=dim)

    def broadcast(self, tensor, src):
        if self.replay:
            tensor.copy_(self.sent[src])
        elif self.rank_in_group == src:
            self.sent[src] = tensor.clone()
        return tensor


def run_on_every_rank(group, run):
    """``run()`` once per rank of ``group``, twice over; the replay's results."""
    results = []
    for replay in (False, True):
        group.replay = replay
        results = []
        for rank in range(group.world_size):
            group.rank_in_group = rank
            with get_parallel().override(
                attn_tp_size=group.world_size,
                attn_tp_rank=rank,
                attn_tp_group=group,
            ):
                results.append(run())
    return results


class _Rope2dVisionTower:
    merge_kernel_size = (1, 1)
    config = SimpleNamespace(hidden_size=1)

    def __call__(self, pixel_values, grid_hw, max_seqlen):
        return pixel_values.reshape(-1, 1, 1)


class TestMropeVisionEncoderPadding(CustomTestCase):
    def test_padding_preserves_2d_embedding_prefix(self):
        embeddings = torch.arange(12, dtype=torch.float32).reshape(3, 4)

        padded = _pad_mrope_vision_embeddings_for_tp_gather(embeddings, 5)

        self.assertEqual(padded.shape, (5, 4))
        self.assertTrue(torch.equal(padded[:3], embeddings))

    def test_empty_rank_gets_a_gatherable_shape(self):
        embeddings = torch.empty((0, 3, 4), dtype=torch.bfloat16)

        padded = _pad_mrope_vision_embeddings_for_tp_gather(embeddings, 5)

        self.assertEqual(padded.shape, (5, 3, 4))
        self.assertEqual(padded.dtype, torch.bfloat16)

    def test_dp_encoder_reconstructs_an_underfilled_rope2d_rank(self):
        gather = _RecordingGather()
        pixel_values = torch.tensor([[1], [2], [3], [4], [7]], dtype=torch.float32)

        with get_parallel().override(
            attn_tp_size=2,
            attn_tp_rank=1,
            attn_tp_group=gather,
        ):
            embeddings = run_dp_sharded_mrope_vision_model(
                _Rope2dVisionTower(),
                pixel_values,
                [[2, 2], [1, 1]],
                rope_type="rope_2d",
            )

        self.assertEqual(gather.input.shape, (4, 1, 1))
        self.assertTrue(torch.equal(gather.input[:1], torch.tensor([[[7.0]]])))
        self.assertTrue(torch.equal(embeddings[:4], torch.full((4, 1, 1), 99.0)))
        self.assertTrue(torch.equal(embeddings[4:], torch.tensor([[[7.0]]])))

    def test_gather_returns_every_item_in_order_on_every_rank(self):
        """Items of uneven row counts sharded by size over 4 ranks (some with none)
        come back in the original order, whole, on every rank."""
        for lengths in ([7, 1, 4, 4, 9], [3, 5], [6]):
            with self.subTest(lengths=lengths):
                items = [
                    torch.full((n, 2), float(i)) + torch.arange(n)[:, None] / 100
                    for i, n in enumerate(lengths)
                ]
                order, counts, _ = get_dp_encoder_lb_assignment(lengths, 4)

                def gather():
                    rank = get_parallel().attn_tp_rank
                    start = sum(counts[:rank])
                    mine = order[start : start + counts[rank]]
                    local = torch.cat([items[i] for i in mine] or [items[0][:0]])
                    return gather_dp_encoder_embeddings(
                        local,
                        output_lengths=lengths,
                        item_order=order,
                        rank_item_counts=counts,
                        dtype=local.dtype,
                        device=local.device,
                    )

                for result in run_on_every_rank(_SimulatedAttnTpGroup(4), gather):
                    self.assertTrue(torch.equal(result, torch.cat(items)))


if __name__ == "__main__":
    unittest.main()
