"""Unit tests for CP/TP multi-image LPT sharding in DeepseekV4ForCausalLM."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeItem:
    def __init__(self, n_vit_h: int, n_vit_w: int, patch_dim: int, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.n_vit_h = n_vit_h
        self.n_vit_w = n_vit_w
        self.feature = torch.randn(n_vit_h * n_vit_w, patch_dim, generator=gen)
        self.model_specific_data: dict = {}
        self.reconstruct_calls = 0

    def reconstruct(self, device_index: object) -> None:
        self.reconstruct_calls += 1


class _ToyVision(nn.Module):
    def __init__(self, patch_dim: int, vision_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(patch_dim, vision_dim, bias=False)
        self.calls = 0

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        self.calls += 1
        return self.proj(patches)


class _ToyAligner(nn.Module):
    def __init__(self, vision_dim: int, downsample_ratio: int, dim: int) -> None:
        super().__init__()
        self.r = downsample_ratio
        self.proj = nn.Linear(vision_dim * downsample_ratio**2, dim, bias=False)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        r = self.r
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)
        x = torch.nn.functional.pad(x, (0, -n_w % r, 0, -n_h % r))
        x = torch.nn.functional.unfold(x.unsqueeze(0), r, stride=r)
        x = x.squeeze(0).transpose(0, 1)
        return self.proj(x)


def _build_dummy_vl_holder(seed: int = 7) -> DeepseekV4ForCausalLM:
    torch.manual_seed(seed)
    holder = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
    nn.Module.__init__(holder)
    holder.config = SimpleNamespace(vision_downsample_ratio=2, hidden_size=32)
    holder.vision = _ToyVision(patch_dim=12, vision_dim=16)
    holder.aligner = _ToyAligner(vision_dim=16, downsample_ratio=2, dim=32)
    holder.image_start = nn.Parameter(torch.randn(32))
    holder.image_end = nn.Parameter(torch.randn(32))
    holder.image_newline = nn.Parameter(torch.randn(32))
    return holder


class TestDeepseekV41CPVitShard(CustomTestCase):
    def test_missing_vision_tower_fails_before_reconstruct(self) -> None:
        holder = _build_dummy_vl_holder()
        holder.vision = None
        item = _FakeItem(4, 4, patch_dim=12, seed=1)
        with self.assertRaisesRegex(RuntimeError, "no vision tower"):
            holder.get_image_feature([item])
        self.assertEqual(item.reconstruct_calls, 0)

    def test_lpt_assignment_covers_every_item_deterministically(self) -> None:
        holder = _build_dummy_vl_holder(seed=3)
        self.assertEqual(holder.get_image_feature([]), [])

        shapes = [(4, 4), (12, 10), (6, 8), (12, 10), (2, 4), (10, 8)]
        per_rank, span_lens = DeepseekV4ForCausalLM._plan_sharded_vit_items(
            shapes, downsample_ratio=2, world_size=4
        )
        assigned = sorted(idx for rank_list in per_rank for idx in rank_list)
        self.assertEqual(assigned, list(range(len(shapes))))
        self.assertEqual(len(span_lens), len(shapes))
        # The two largest 12x10 images land on distinct ranks (0 and 1).
        self.assertIn(1, per_rank[0])
        self.assertIn(3, per_rank[1])

    def test_sharded_get_image_feature_matches_single_rank_bit_for_bit(self) -> None:
        shapes_list = [
            [(6, 4)],
            [(6, 4), (8, 6), (4, 4), (10, 8), (6, 6)],
            [
                (4, 4),
                (6, 8),
                (8, 8),
                (10, 6),
                (4, 6),
                (8, 4),
                (6, 6),
                (12, 8),
                (4, 4),
            ],
        ]
        for use_cp, world_size in ((True, 8), (False, 4)):
            for shapes in shapes_list:
                ref_holder = _build_dummy_vl_holder(seed=11)
                ref_items = [
                    _FakeItem(h, w, patch_dim=12, seed=100 + i)
                    for i, (h, w) in enumerate(shapes)
                ]
                single_parallel = SimpleNamespace(
                    attn_cp_size=1,
                    attn_cp_group=SimpleNamespace(world_size=1, rank_in_group=0),
                    attn_tp_group=SimpleNamespace(world_size=1, rank_in_group=0),
                )
                with patch(
                    "sglang.srt.models.deepseek_v4.get_parallel",
                    return_value=single_parallel,
                ):
                    ref_spans = ref_holder.get_image_feature(ref_items)

                rank_holders = [
                    _build_dummy_vl_holder(seed=11) for _ in range(world_size)
                ]
                rank_items = [
                    [
                        _FakeItem(h, w, patch_dim=12, seed=100 + i)
                        for i, (h, w) in enumerate(shapes)
                    ]
                    for _ in range(world_size)
                ]
                staged_buffers: list[torch.Tensor | None] = [None] * world_size

                def _run_rank(rank: int, gathered_buf: torch.Tensor | None):
                    def _all_gather(
                        local_buf: torch.Tensor, dim: int = 0
                    ) -> torch.Tensor:
                        self.assertEqual(dim, 0)
                        staged_buffers[rank] = local_buf.clone()
                        if gathered_buf is None:
                            raise StopIteration
                        return gathered_buf

                    group = SimpleNamespace(
                        world_size=world_size,
                        rank_in_group=rank,
                        all_gather=_all_gather,
                    )
                    par = SimpleNamespace(
                        attn_cp_size=world_size if use_cp else 1,
                        attn_cp_group=group if use_cp else None,
                        attn_tp_group=None if use_cp else group,
                    )
                    with patch(
                        "sglang.srt.models.deepseek_v4.get_parallel",
                        return_value=par,
                    ):
                        return rank_holders[rank].get_image_feature(rank_items[rank])

                if len(shapes) == 1:
                    got = _run_rank(0, None)
                    self.assertEqual(len(got), 1)
                    torch.testing.assert_close(got[0], ref_spans[0], atol=0.0, rtol=0.0)
                    continue

                for r in range(world_size):
                    with self.assertRaises(StopIteration):
                        _run_rank(r, None)

                gathered = torch.cat(
                    [buf for buf in staged_buffers if buf is not None], 0
                )
                total_vision_calls = 0
                for r in range(world_size):
                    rank_holders[r].vision.calls = 0
                    for item in rank_items[r]:
                        item.reconstruct_calls = 0
                    got_spans = _run_rank(r, gathered)
                    total_vision_calls += rank_holders[r].vision.calls
                    self.assertTrue(
                        all(item.reconstruct_calls == 1 for item in rank_items[r])
                    )
                    self.assertEqual(len(got_spans), len(ref_spans))
                    for got_span, ref_span in zip(got_spans, ref_spans):
                        torch.testing.assert_close(
                            got_span, ref_span, atol=0.0, rtol=0.0
                        )
                        self.assertEqual(
                            got_span.untyped_storage().nbytes(),
                            got_span.numel() * got_span.element_size(),
                        )
                self.assertEqual(total_vision_calls, len(shapes))


if __name__ == "__main__":
    unittest.main()
