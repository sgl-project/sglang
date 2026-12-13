"""MXFP8 scale rows share the target's movable entries and BF16 draft bands."""

import unittest

import torch

from sglang.srt.mem_cache.kv.decl import MHAGeometry, kv_layer_decls
from sglang.srt.mem_cache.kv.layout.mha import MHAView
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.layout.fused_draft import (
    FusedDraftPlacement,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.unified_allocator_fixtures import arena_of, token_sub_pool

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _geometry(heads):
    return MHAGeometry(
        head_num=heads,
        head_dim=128,
        v_head_dim=128,
        kv_cache_dtype=torch.float8_e4m3fn,
        is_mxfp8=True,
    )


def _view(heads=1, draft=None):
    placement = (
        None
        if draft is None
        else FusedDraftPlacement.from_counts(
            counts={"full": (1,)}, geometries={"full": draft}
        )
    )
    full = token_sub_pool(
        "full", "down", geometry=_geometry(heads), layer_num=2, fused_draft=placement
    )
    arena = arena_of(
        [full],
        total_bytes=16 * full.layout.entry_bytes,
        device="cpu",
        page_size=2,
        fused_draft=placement,
    )
    return MHAView(
        arena=arena,
        sub_pool="full",
        layout=arena.unit_layout("full"),
        geometry=_geometry(heads),
        model_layer_ids=(0, 1),
        enable_alt_stream=False,
    )


class TestUnifiedMXFP8Views(unittest.TestCase):
    def test_page_move_preserves_payload_and_scales(self):
        view = _view()
        for i, family in enumerate(view._row_buffers(), 1):
            for row in family:
                row.view(torch.uint8)[2:4] = i * 31
        view._arena.move_units("full", torch.tensor([3]), torch.tensor([1]))
        for i, family in enumerate(view._row_buffers(), 1):
            for row in family:
                self.assertTrue(torch.all(row.view(torch.uint8)[6:8] == i * 31))

    def test_block_scales_need_e4m3_heads_of_128_values(self):
        """Planning refuses MXFP8 rows its kernels cannot read: one scale
        byte per 32 E4M3 values of a 128-wide head."""
        for head_dim, dtype in ((64, torch.float8_e4m3fn), (128, torch.float8_e5m2)):
            with self.subTest(head_dim=head_dim, dtype=dtype):
                decls = kv_layer_decls(
                    full_layer_ids=(0, 1),
                    full_geometry=MHAGeometry(
                        head_num=1,
                        head_dim=head_dim,
                        v_head_dim=head_dim,
                        kv_cache_dtype=dtype,
                        is_mxfp8=True,
                    ),
                )
                with self.assertRaisesRegex(ValueError, "MXFP8 requires E4M3"):
                    plan_kv_storage(decls, page_size=2)


if __name__ == "__main__":
    unittest.main()
