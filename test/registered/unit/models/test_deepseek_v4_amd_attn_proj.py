"""CPU checks for the gfx950 DeepSeek-V4 attention projection GEMMs: the in-place wo_a
shuffle is aiter's (16, 16) layout and survives a group slice, the route tables leave
uncovered rows to the stock path, and the load hook binds only the checked shapes."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.gemm import dsv4_o_proj_gfx950 as o_proj
from sglang.kernels.ops.gemm import dsv4_wqkv_a_gfx950 as wqkv_a
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.models.deepseek_common.amd import deepseek_v4_attn_proj_gfx950 as glue
from sglang.srt.models.deepseek_common.amd import deepseek_v4_wo_a_fp8 as wo_a_fp8
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FP8 = torch.float8_e4m3fn


class _NoCapture(CustomTestCase):
    """The e8m0 scale cache asks whether a graph capture is running; no device here."""

    def setUp(self):
        patcher = mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        )
        patcher.start()
        self.addCleanup(patcher.stop)


def _aiter_shuffle_reference(w: torch.Tensor) -> torch.Tensor:
    """aiter shuffle_weight(w, layout=(16, 16)) for a 1-byte dtype, on uint8 codes."""
    n, d = w.shape
    x = w.view(torch.uint8).view(1, n // 16, 16, d // 32, 2, 16)
    return x.permute(0, 1, 3, 4, 2, 5).contiguous().view(n, d)


def _random_fp8(rows: int, cols: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (rows, cols), generator=g, dtype=torch.uint8).view(FP8)


class TestShuffleWoA(CustomTestCase):
    def test_matches_aiter_layout_for_any_chunk(self):
        w = _random_fp8(256, 128, seed=0)
        ref = _aiter_shuffle_reference(w.clone())
        for chunk in (16, 64, 1024):
            out = w.clone()
            o_proj.shuffle_wo_a_(out, chunk_rows=chunk)
            self.assertTrue(torch.equal(out.view(torch.uint8), ref), chunk)

    def test_group_slice_is_shuffle_of_slice(self):
        """Decode attention TP narrows wo_a by groups; each slice must stay shuffled."""
        groups, rows = 4, 64
        w = _random_fp8(groups * rows, 64, seed=1)
        shuffled = w.clone()
        o_proj.shuffle_wo_a_(shuffled)
        for g in range(groups):
            part = w[g * rows : (g + 1) * rows].clone()
            self.assertTrue(
                torch.equal(
                    shuffled[g * rows : (g + 1) * rows].view(torch.uint8),
                    _aiter_shuffle_reference(part),
                )
            )


class TestRouteTables(CustomTestCase):
    def test_wqkv_a_routes(self):
        self.assertEqual(wqkv_a._route(1)[0], "fused")
        self.assertEqual(wqkv_a._route(77)[0], "fused")
        self.assertEqual(wqkv_a._route(113)[0], "splitk")
        self.assertEqual(wqkv_a._route(257)[0], "asm")
        self.assertEqual(wqkv_a._route(2048)[0], "asm")
        for m in (78, 112, 330, 801, 1344, 1600, 2049, 8192):
            self.assertIsNone(wqkv_a._route(m)[0], m)

    def test_wqkv_a_route_ranges_do_not_overlap(self):
        spans = sorted(
            [(lo, hi) for lo, hi, _ in wqkv_a.FUSED_ROUTES + wqkv_a.SPLITK_ROUTES]
            + [(lo, hi) for lo, hi, _, _ in wqkv_a.ASM_ROUTES]
        )
        for (_, hi), (lo, _) in zip(spans, spans[1:]):
            self.assertLess(hi, lo)

    def test_wqkv_a_rejects_other_shapes(self):
        x = torch.zeros(4, wqkv_a.K, dtype=torch.bfloat16)
        w = torch.zeros(wqkv_a.N, wqkv_a.K, dtype=FP8)
        s = torch.ones(wqkv_a.N // 128, wqkv_a.K // 128)
        self.assertIsNone(wqkv_a.wqkv_a_gemm(x.float(), w, s))
        self.assertIsNone(wqkv_a.wqkv_a_gemm(x, w[:1024], s[:8]))
        self.assertIsNone(wqkv_a.wqkv_a_gemm(x, w, s.double()))
        self.assertIsNone(
            wqkv_a.wqkv_a_gemm(torch.zeros(78, wqkv_a.K).bfloat16(), w, s)
        )

    def test_o_proj_tables_are_sorted_and_total(self):
        for table in (o_proj.WO_A_TILES, o_proj.WO_B_TILES):
            for key, rows in table.items():
                bounds = [r[0] for r in rows]
                self.assertEqual(bounds, sorted(set(bounds)), key)
                self.assertEqual(bounds[-1], o_proj._INF, key)
        for g in o_proj.WO_A_TILES:
            self.assertIn(
                o_proj.WO_A_CAPTURE_SAFE[g], dict(o_proj.WO_A_TILES[g]).values()
            )
            # the capture fallback must not need split-K counters
            self.assertIn("_sk1", o_proj.WO_A_CAPTURE_SAFE[g])

    def test_wo_b_stock_rows(self):
        self.assertIsNone(o_proj.wo_b_tile(16384, 100))
        self.assertIsNone(o_proj.wo_b_tile(16384, 1500))
        self.assertIsNone(o_proj.wo_b_tile(2048, 513))
        self.assertIsNone(o_proj.wo_b_tile(4096, 1))
        self.assertIsNone(o_proj.wo_b_tile(16384, 0))
        self.assertTrue(o_proj.wo_b_tile(16384, 4096).startswith(o_proj._8W))
        self.assertTrue(o_proj.wo_b_tile(2048, 1).startswith(o_proj._BMM))


class TestE8m0WeightScale(_NoCapture):
    def test_power_of_two_scales_convert_exactly(self):
        s = torch.tensor([[1.0, 0.5, 2.0**-20], [4.0, 2.0**10, 1.0]])
        e = o_proj._scale_to_e8m0(s)
        self.assertEqual(e.dtype, torch.float8_e8m0fnu)
        self.assertTrue(torch.equal(e.view(torch.uint8).float() - 127, torch.log2(s)))

    def test_non_power_of_two_or_zero_is_rejected(self):
        self.assertIsNone(o_proj._scale_to_e8m0(torch.tensor([1.0, 0.75])))
        self.assertIsNone(o_proj._scale_to_e8m0(torch.tensor([1.0, 0.0])))
        self.assertIsNone(o_proj._scale_to_e8m0(torch.tensor([1.0, -2.0])))

    def test_cache_returns_one_copy_per_tensor(self):
        s = torch.full((56, 16), 0.25)
        a = o_proj.e8m0_weight_scale(s)
        self.assertIs(o_proj.e8m0_weight_scale(s), a)
        self.assertIsNot(o_proj.e8m0_weight_scale(s.clone()), a)


def _linear(n, k, *, shuffled=True, scale=None):
    return SimpleNamespace(
        weight=torch.nn.Parameter(torch.zeros(n, k, dtype=FP8), requires_grad=False),
        weight_scale_inv=torch.full((n // 128, k // 128), 0.5)
        if scale is None
        else scale,
        aiter_bpreshuffled=shuffled,
    )


def _attn(groups=16, wo_b_k=16384, *, wo_a_fp8=True, block128=True, scale=None):
    w = _random_fp8(groups * 1024, 4096, seed=groups)
    return SimpleNamespace(
        fuse_wqa_wkv=True,
        wqkv_a=_linear(wqkv_a.N, wqkv_a.K),
        wo_b=_linear(o_proj.WO_B_N, wo_b_k, scale=scale),
        wo_a=SimpleNamespace(
            weight=torch.nn.Parameter(w, requires_grad=False), aiter_bpreshuffled=False
        ),
        n_local_groups=groups,
        o_lora_rank=1024,
        wo_a_fp8=wo_a_fp8,
        wo_a_fp8_block128=block128,
        use_mega_attention=False,
        wo_a_preshuffled=False,
    )


class TestLoadHook(_NoCapture):
    def test_wqkv_a_binds_checked_shape_only(self):
        attn = _attn()
        self.assertTrue(glue._bind_wqkv_a(attn))
        self.assertIs(attn.wqkv_a.weight._attn_proj_gemm, wqkv_a.wqkv_a_gemm)
        other = _attn()
        other.wqkv_a = _linear(2048, 4096)
        self.assertFalse(glue._bind_wqkv_a(other))
        unshuffled = _attn()
        unshuffled.wqkv_a = _linear(wqkv_a.N, wqkv_a.K, shuffled=False)
        self.assertFalse(glue._bind_wqkv_a(unshuffled))

    def test_wo_a_shuffled_once_when_every_group_count_has_tiles(self):
        attn = _attn(groups=16)
        ref = _aiter_shuffle_reference(attn.wo_a.weight.data.clone())
        self.assertEqual(glue._wo_a_groups(attn, decode_tp=8), [16, 2])
        self.assertTrue(attn.wo_a_preshuffled)
        self.assertTrue(torch.equal(attn.wo_a.weight.data.view(torch.uint8), ref))
        glue._wo_a_groups(attn, decode_tp=8)  # a second call must not shuffle again
        self.assertTrue(torch.equal(attn.wo_a.weight.data.view(torch.uint8), ref))

    def test_wo_a_untouched_outside_tables(self):
        for attn, tp in (
            (_attn(groups=16), 4),  # G 4 slice has no tile
            (_attn(groups=8), None),
            (_attn(groups=16, block128=False), None),
            (_attn(groups=16, wo_a_fp8=False), None),
        ):
            before = attn.wo_a.weight.data.clone()
            self.assertEqual(glue._wo_a_groups(attn, decode_tp=tp), [])
            self.assertFalse(attn.wo_a_preshuffled)
            self.assertTrue(
                torch.equal(
                    attn.wo_a.weight.data.view(torch.uint8), before.view(torch.uint8)
                )
            )

    def test_wo_b_binds_power_of_two_scales_in_table(self):
        attn = _attn(wo_b_k=16384)
        self.assertEqual(glue._wo_b_ks(attn, decode_tp=8), [16384, 2048])
        self.assertIs(attn.wo_b.weight._attn_proj_gemm, o_proj.wo_b_gemm)
        self.assertEqual(glue._wo_b_ks(_attn(wo_b_k=2048), decode_tp=None), [2048])
        self.assertEqual(glue._wo_b_ks(_attn(wo_b_k=16384), decode_tp=4), [])
        odd = torch.full((o_proj.WO_B_N // 128, 128), 0.3)
        attn = _attn(wo_b_k=16384, scale=odd)
        self.assertEqual(glue._wo_b_ks(attn, decode_tp=None), [])
        self.assertFalse(hasattr(attn.wo_b.weight, "_attn_proj_gemm"))

    def test_flags_off_is_a_no_op(self):
        attn = _attn()
        before = attn.wo_a.weight.data.clone()
        glue.prepare_attn_proj_gemms([attn])
        self.assertFalse(attn.wo_a_preshuffled)
        self.assertFalse(hasattr(attn.wqkv_a.weight, "_attn_proj_gemm"))
        self.assertTrue(
            torch.equal(
                attn.wo_a.weight.data.view(torch.uint8), before.view(torch.uint8)
            )
        )


class _Stock(Exception):
    pass


class TestFp8UtilsDispatch(CustomTestCase):
    def _call(self, weight, **kwargs):
        x = torch.zeros(2, 3, 256, dtype=torch.bfloat16)
        with (
            mock.patch.object(fp8_utils, "_use_aiter_bpreshuffle_gfx95", True),
            mock.patch.object(
                fp8_utils, "use_aiter_triton_gemm_w8a8_tuned_gfx950", side_effect=_Stock
            ),
        ):
            return fp8_utils.aiter_w8a8_block_fp8_linear(
                x, weight, [128, 128], torch.ones(1, 2), **kwargs
            )

    def test_bound_gemm_takes_the_call(self):
        weight = torch.nn.Parameter(
            torch.zeros(128, 256, dtype=FP8), requires_grad=False
        )
        weight._attn_proj_gemm = mock.Mock(return_value=torch.ones(6, 128))
        out = self._call(weight)
        self.assertEqual(tuple(out.shape), (2, 3, 128))
        self.assertEqual(
            tuple(weight._attn_proj_gemm.call_args.args[0].shape), (6, 256)
        )

    def test_bound_gemm_steps_aside_for_a_claiming_override(self):
        weight = torch.nn.Parameter(
            torch.zeros(128, 256, dtype=FP8), requires_grad=False
        )
        weight._attn_proj_gemm = mock.Mock(return_value=torch.ones(6, 128))
        claims = mock.Mock(return_value=True)
        with fp8_utils.bpreshuffle_gemm_override(lambda *a: None, claims=claims):
            with self.assertRaises(_Stock):
                self._call(weight)
        weight._attn_proj_gemm.assert_not_called()
        self.assertEqual(claims.call_args.args[1], 6)
        with fp8_utils.bpreshuffle_gemm_override(
            lambda *a: None, claims=lambda w, r: False
        ):
            self.assertEqual(tuple(self._call(weight).shape), (2, 3, 128))

    def test_bias_keeps_stock(self):
        weight = torch.nn.Parameter(
            torch.zeros(128, 256, dtype=FP8), requires_grad=False
        )
        weight._attn_proj_gemm = mock.Mock(return_value=torch.ones(6, 128))
        with self.assertRaises(_Stock):
            self._call(weight, bias=torch.zeros(128))
        weight._attn_proj_gemm.assert_not_called()


class TestWoAPreshuffledDispatch(CustomTestCase):
    def test_prequant_routes_preshuffled_weight_to_flydsl_bmm(self):
        t, g = 3, 2
        o_fp8 = torch.zeros(t, g * 4096, dtype=FP8)
        o_scale = torch.zeros(t, g * 32, dtype=torch.uint8)
        weight = torch.zeros(g, 1024, 4096, dtype=FP8)
        scale = torch.zeros(g, 8, 32, dtype=torch.uint8)
        sentinel = torch.ones(t, g, 1024)
        with mock.patch.object(
            wo_a_fp8, "wo_a_bmm_preshuffled", return_value=sentinel
        ) as bmm:
            out = wo_a_fp8.apply_wo_a_fp8_mxscale_prequant(
                o_fp8, o_scale, weight, scale, preshuffled=True
            )
        self.assertIs(out, sentinel)
        args = bmm.call_args.args
        self.assertEqual(tuple(args[0].shape), (t, g, 4096))
        self.assertEqual(tuple(args[1].shape), (t, g, 32))


if __name__ == "__main__":
    unittest.main()
