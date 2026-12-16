"""ROCm Muse Spark SP prefill, last layer on the logits rows (SGLANG_ROCM_MUSE_LAST_LAYER_LOGITS_ROWS):
the fused BF16 experts run on a row subset with the wide batch's tile (``tile_rows``) give bitwise the
wide run's rows (the subset's own decode tile / split-K would not have to), the zero-filled scatter, and
the last-layer marker.

One ROCm GPU: python3 -m pytest -q test/registered/amd/test_muse_spark_logits_rows_rocm.py
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

M, K, I, H = 4096, 1024, 1024, 1024
E_LOCAL, START, TOPK, NUM_EXPERTS = 8, 8, 8, 32


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip, "requires a ROCm GPU"
)
class TestMuseSparkLogitsRowsRocm(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        g = torch.Generator(device="cuda").manual_seed(0)
        randn = lambda *shape: torch.randn(*shape, device="cuda", generator=g)
        cls.w13 = (randn(E_LOCAL, 2 * I, K) * 0.02).bfloat16()
        cls.w2 = (randn(E_LOCAL, H, I) * 0.02).bfloat16()
        cls.x = (randn(M, K) * 0.5).bfloat16()
        scores, ids = torch.topk(
            torch.rand(M, NUM_EXPERTS, device="cuda", generator=g), TOPK, dim=1
        )
        cls.scores = (scores / scores.sum(1, keepdim=True)).float()
        cls.ids = ids.int()
        # What _post_expert_norm_args / _run_fused_moe read of the post-expert norm.
        cls.norm = SimpleNamespace(
            weight=(randn(H) * 0.1).bfloat16(),
            zero_centered_gamma=True,
            gain_center=1.0,
            eps=1e-8,
        )

    def _experts(self, rows=None, **kwargs):
        from sglang.srt.rocm_muse_spark.model import _run_fused_moe

        sel = (lambda t: t) if rows is None else (lambda t: t.index_select(0, rows))
        return _run_fused_moe(
            sel(self.x),
            sel(self.scores),
            sel(self.ids),
            self.w13,
            self.w2,
            START,
            self.norm,
            **kwargs,
        )

    @torch.no_grad()
    def test_narrowed_rows_match_the_wide_run_bitwise(self):
        from sglang.srt.rocm_muse_spark.sequence_parallel import sp_scatter_rows

        rows = torch.tensor([1023, 2047, 2048, 4095], device="cuda")
        full = self._experts()
        narrow = self._experts(rows, tile_rows=M)
        self.assertEqual(narrow.shape, (len(rows), H))
        self.assertTrue(torch.isfinite(full).all())
        self.assertTrue(torch.equal(full.index_select(0, rows), narrow))
        padded = M + 4
        out = sp_scatter_rows(narrow, rows, padded)
        self.assertEqual(out.shape, (padded, H))
        self.assertTrue(torch.equal(out.index_select(0, rows), narrow))
        keep = torch.zeros(padded, dtype=torch.bool, device="cuda")
        keep[rows] = True
        self.assertEqual(out[~keep].abs().sum().item(), 0.0)

    @torch.no_grad()
    def test_single_row_runs_with_the_wide_tile(self):
        rows = torch.tensor([777], device="cuda")
        full = self._experts()
        self.assertTrue(torch.equal(full[rows], self._experts(rows, tile_rows=M)))

    def test_bind_last_layer_marks_one_moe(self):
        from sglang.srt.rocm_muse_spark.model import _bind_last_layer

        def moe(marked):
            return SimpleNamespace(
                is_moe_layer=True, mlp=SimpleNamespace(_is_last_layer=marked)
            )

        dense = SimpleNamespace(is_moe_layer=False, mlp=None)
        layers = [moe(True), dense, moe(False)]
        _bind_last_layer(SimpleNamespace(layers=layers))
        self.assertEqual(
            [layer.mlp._is_last_layer for layer in (layers[0], layers[2])],
            [False, True],
        )
        layers = [moe(True), dense]
        _bind_last_layer(SimpleNamespace(layers=layers))
        self.assertFalse(layers[0].mlp._is_last_layer)
        _bind_last_layer(SimpleNamespace(layers=[]))


if __name__ == "__main__":
    unittest.main()
