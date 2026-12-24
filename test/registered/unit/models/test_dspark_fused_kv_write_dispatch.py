"""DSpark routes context KV writes to the fused kernel or the pool's native store by cache dtype."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.speculative.dspark.fused_kv_write import (
    supports_fused_kv_write_dtype,
)
from sglang.srt.models.dspark import DSparkDraftMixin, FusedKvWriteBundle
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

LAYERS, HEADS, HEAD_DIM, BS, WIDTH = 2, 2, 8, 2, 3
KV = HEADS * HEAD_DIM
ROWS = BS * WIDTH


def _bundle(kv_cache_dtype):
    is_fp8 = kv_cache_dtype != torch.bfloat16
    return FusedKvWriteBundle(
        project=lambda x: x + 1,
        meta=torch.zeros(LAYERS, 4, dtype=torch.int64),
        k_norm_weights=torch.ones(LAYERS, HEAD_DIM),
        cos_sin=torch.zeros(16, HEAD_DIM),
        eps=1e-6,
        num_layers=LAYERS,
        kv_size=KV,
        head_dim=HEAD_DIM,
        rotary_dim=HEAD_DIM,
        is_neox_style=True,
        kv_cache_dtype=kv_cache_dtype,
        k_scales=torch.tensor([0.5, 0.25]) if is_fp8 else None,
        v_scales=torch.tensor([2.0, 4.0]) if is_fp8 else None,
        k_scale_is_tensor=is_fp8,
    )


class TestWriteTargetHiddenKvDtypeGate(CustomTestCase):
    """An FP8 fused write only matches the prefix-valid store; plain FP8 stores stay native."""

    def setUp(self):
        self.k_all = torch.randn(LAYERS, ROWS, HEADS, HEAD_DIM)
        self.v_all = torch.randn(LAYERS, ROWS, HEADS, HEAD_DIM)
        self.routes = [Mock() for _ in range(LAYERS)]
        self.radix = [
            SimpleNamespace(layer_id=i, k_scale=0.5, v_scale=2.0) for i in range(LAYERS)
        ]
        self.pool = SimpleNamespace(
            layer_router=SimpleNamespace(layer=lambda lid: self.routes[lid])
        )
        self.hidden = torch.randn(ROWS, 2 * KV)
        # Disjoint ranges so a write reading the wrong location source cannot pass.
        self.positions = torch.arange(ROWS) + 100
        self.cache_loc = torch.arange(ROWS) + 200
        self.cache_loc_2d = (torch.arange(ROWS) + 300).view(BS, WIDTH)
        self.commit_lens = torch.tensor([3, 1], dtype=torch.int32)

    def _write(self, bundle, *, prefix_write):
        draft = SimpleNamespace(
            layers=[
                SimpleNamespace(self_attn=SimpleNamespace(attn=r)) for r in self.radix
            ],
            _fused_kv_write_bundle=lambda pool: bundle,
            _stacked_ctx_kv_params=lambda: {},
            _project_ctx_kv_stacked=lambda **kw: (self.k_all, self.v_all),
        )
        with patch("sglang.srt.models.dspark.fused_kv_norm_rope_write") as fused:
            DSparkDraftMixin.write_target_hidden_kv(
                draft,
                target_hidden=self.hidden,
                pool=self.pool,
                positions=self.positions,
                cache_loc=self.cache_loc,
                cache_loc_2d=self.cache_loc_2d if prefix_write else None,
                commit_lens=self.commit_lens if prefix_write else None,
                target_hidden_is_projected=True,
            )
        return fused

    def test_fp8_prefix_write_dispatches_scales_and_commit_mask(self):
        bundle = _bundle(torch.float8_e4m3fn)
        fused = self._write(bundle, prefix_write=True)
        fused.assert_called_once()
        args, kwargs = fused.call_args
        self.assertTrue(torch.equal(args[0], self.hidden + 1))
        self.assertIs(args[4], self.positions)
        self.assertTrue(torch.equal(args[5], self.cache_loc_2d.reshape(-1)))
        self.assertIs(kwargs["commit_lens"], self.commit_lens)
        self.assertEqual(kwargs["locs_row_width"], WIDTH)
        self.assertEqual(kwargs["kv_cache_dtype"], torch.float8_e4m3fn)
        self.assertEqual(kwargs["k_scales"].tolist(), [0.5, 0.25])
        self.assertEqual(kwargs["v_scales"].tolist(), [2.0, 4.0])
        self.assertEqual(
            (kwargs["k_scale_is_tensor"], kwargs["v_scale_is_tensor"]), (True, False)
        )
        for route in self.routes:
            route.store.assert_not_called()
            route.store_prefix.assert_not_called()

    def test_fp8_unmasked_write_uses_native_store_with_layer_scales(self):
        fused = self._write(_bundle(torch.float8_e4m3fn), prefix_write=False)
        fused.assert_not_called()
        for i, route in enumerate(self.routes):
            route.store.assert_called_once()
            args = route.store.call_args.args
            self.assertIs(args[0], self.radix[i])
            self.assertIs(args[1].loc, self.cache_loc)
            self.assertTrue(torch.equal(args[2], self.k_all[i]))
            self.assertTrue(torch.equal(args[3], self.v_all[i]))
            self.assertEqual(args[4:6], (0.5, 2.0))

    def test_bf16_unmasked_write_stays_fused(self):
        fused = self._write(_bundle(torch.bfloat16), prefix_write=False)
        fused.assert_called_once()
        args, kwargs = fused.call_args
        self.assertIs(args[4], self.positions)
        self.assertIs(args[5], self.cache_loc)
        self.assertIsNone(kwargs["commit_lens"])
        self.assertIsNone(kwargs["locs_row_width"])
        self.assertEqual(kwargs["kv_cache_dtype"], torch.bfloat16)
        for route in self.routes:
            route.store.assert_not_called()


class TestFusedKvWriteFp8PlatformGate(CustomTestCase):
    """FP8 stays ROCm-only: on CUDA an FP8 bundle would disable the verify side-stream overlap."""

    def test_fp8_accepted_on_rocm_and_rejected_on_cuda(self):
        cuda = torch.device("cuda")
        for hip, expected in (("7.0", True), (None, False)):
            for dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
                with (
                    self.subTest(hip=hip, dtype=dtype),
                    patch.object(torch.version, "hip", hip),
                ):
                    self.assertEqual(
                        supports_fused_kv_write_dtype(dtype, cuda), expected
                    )
                    self.assertTrue(supports_fused_kv_write_dtype(torch.bfloat16, cuda))


if __name__ == "__main__":
    unittest.main()
