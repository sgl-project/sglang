import types
import unittest

import torch

from sglang.kernels.ops.attention.mimo_fused_rope_cache import (
    try_mimo_fused_rope_cache,
)
from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=45, suite="base-b-test-1-gpu-small-amd-mi35x")


def _cos_sin_cache(length=128):
    angles = torch.randn(length, 32, device="cuda", dtype=torch.float32)
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)


def _reference(q, k, v, positions, cos_sin, v_scale):
    q_expected = q.clone()
    k_expected = k.clone()
    v_expected = (v.float() * v_scale).bfloat16()
    selected = cos_sin.index_select(0, positions)
    cos, sin = selected.chunk(2, dim=-1)
    for tensor in (q_expected, k_expected):
        view = tensor.view(tensor.shape[0], -1, 192)
        first = view[..., :32].float()
        second = view[..., 32:64].float()
        view[..., :32] = (first * cos[:, None] - second * sin[:, None]).bfloat16()
        view[..., 32:64] = (second * cos[:, None] + first * sin[:, None]).bfloat16()
    return q_expected, k_expected, v_expected


@unittest.skipUnless(is_gfx95_supported(), "gfx950 only")
class TestMiMoFusedRopeCache(CustomTestCase):
    def setUp(self):
        self._env = envs.SGLANG_ROCM_MIMO_FUSED_FRONT.override(True)
        self._env.__enter__()
        torch.manual_seed(0)

    def tearDown(self):
        self._env.__exit__(None, None, None)

    def _case(self, m, shuffle_cache=False, cache_scales=False):
        q = torch.randn(m, 16, 192, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(m, 1, 192, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(m, 1, 128, device="cuda", dtype=torch.bfloat16)
        positions = torch.arange(7, 7 + m, device="cuda", dtype=torch.int64)
        slots = torch.arange(3, 3 + m, device="cuda", dtype=torch.int64)
        cos_sin = _cos_sin_cache(7 + m)
        if shuffle_cache:
            page_size, x = 16, 8
            num_blocks = max(2, (3 + m + page_size - 1) // page_size)
            key_cache = torch.full(
                (num_blocks, 1, 192 // x, page_size, x),
                -17,
                device="cuda",
                dtype=torch.bfloat16,
            )
            value_cache = torch.full(
                (num_blocks, 1, page_size // x, 128, x),
                -17,
                device="cuda",
                dtype=torch.bfloat16,
            )
        else:
            page_size = 1
            num_blocks = max(32, 3 + m)
            key_cache = torch.full(
                (num_blocks, page_size, 1, 192),
                -17,
                device="cuda",
                dtype=torch.bfloat16,
            )
            value_cache = torch.full(
                (num_blocks, page_size, 1, 128),
                -17,
                device="cuda",
                dtype=torch.bfloat16,
            )
        rotary = types.SimpleNamespace(
            head_size=192,
            rotary_dim=64,
            is_neox_style=True,
            cos_sin_cache=cos_sin,
        )
        k_scale = torch.ones((), device="cuda") if cache_scales else None
        v_scale = torch.ones((), device="cuda") if cache_scales else None
        args = {
            "k_scale": k_scale,
            "v_scale": v_scale,
            "key_cache": key_cache,
            "value_cache": value_cache,
            "slot_mapping": slots,
            "swa_slot_mapping": None,
        }
        return q, k, v, positions, rotary, args

    @staticmethod
    def _cached(cache, slots, *, value):
        page_size = (
            cache.shape[1]
            if cache.ndim == 4
            else (cache.shape[2] * cache.shape[4] if value else cache.shape[3])
        )
        blocks = torch.div(slots, page_size, rounding_mode="floor")
        pages = slots % page_size
        if cache.ndim == 5:
            if value:
                x = cache.shape[4]
                return cache[blocks, 0, pages // x, :, pages % x].unsqueeze(1)
            return cache[blocks, 0, :, pages, :].reshape(slots.numel(), 1, -1)
        return cache[blocks, pages]

    @staticmethod
    def _store_expected(cache, slots, values, *, value):
        page_size = (
            cache.shape[1]
            if cache.ndim == 4
            else (cache.shape[2] * cache.shape[4] if value else cache.shape[3])
        )
        blocks = torch.div(slots, page_size, rounding_mode="floor")
        pages = slots % page_size
        if cache.ndim == 5:
            x = cache.shape[4]
            if value:
                cache[blocks, 0, pages // x, :, pages % x] = values[:, 0]
            else:
                cache[blocks, 0, :, pages, :] = values.reshape(slots.numel(), -1, x)
        else:
            cache[blocks, pages] = values

    def test_matches_reference(self):
        for m in (1, 4, 16, 32, 120, 128):
            for shuffle_cache in (False, True):
                for cache_scales in (False, True):
                    with self.subTest(
                        m=m,
                        shuffle_cache=shuffle_cache,
                        cache_scales=cache_scales,
                    ):
                        q, k, v, positions, rotary, args = self._case(
                            m, shuffle_cache, cache_scales
                        )
                        expected = _reference(
                            q, k, v, positions, rotary.cos_sin_cache, 0.612
                        )
                        slots = args["slot_mapping"]
                        key_expected = args["key_cache"].clone()
                        value_expected = args["value_cache"].clone()
                        self._store_expected(
                            key_expected, slots, expected[1], value=False
                        )
                        self._store_expected(
                            value_expected, slots, expected[2], value=True
                        )
                        self.assertTrue(
                            try_mimo_fused_rope_cache(
                                q, k, v, positions, rotary, 0.612, args
                            )
                        )
                        torch.testing.assert_close(q, expected[0], atol=2e-2, rtol=2e-2)
                        torch.testing.assert_close(k, expected[1], atol=2e-2, rtol=2e-2)
                        self.assertTrue(torch.equal(v, expected[2]))
                        self.assertTrue(torch.equal(args["key_cache"], key_expected))
                        self.assertTrue(
                            torch.equal(args["value_cache"], value_expected)
                        )

    def test_swa_table_and_padding(self):
        q, k, v, positions, rotary, args = self._case(4)
        args["slot_mapping"] = torch.tensor(
            [3, -1, 7, 5], dtype=torch.int64, device="cuda"
        )
        swa = torch.full((32,), -1, dtype=torch.int64, device="cuda")
        swa[3], swa[7], swa[5] = 11, 13, 17
        args["swa_slot_mapping"] = swa
        key_before = args["key_cache"].clone()
        value_before = args["value_cache"].clone()
        expected = _reference(q, k, v, positions, rotary.cos_sin_cache, 1.0)

        self.assertTrue(
            try_mimo_fused_rope_cache(q, k, v, positions, rotary, 1.0, args)
        )
        physical = torch.tensor([11, 13, 17], dtype=torch.int64, device="cuda")
        self.assertTrue(
            torch.equal(
                self._cached(args["key_cache"], physical, value=False),
                expected[1][[0, 2, 3]],
            )
        )
        self.assertTrue(
            torch.equal(
                self._cached(args["value_cache"], physical, value=True),
                expected[2][[0, 2, 3]],
            )
        )
        key_expected, value_expected = key_before, value_before
        key_expected[physical, 0] = expected[1][[0, 2, 3]]
        value_expected[physical, 0] = expected[2][[0, 2, 3]]
        self.assertTrue(torch.equal(args["key_cache"], key_expected))
        self.assertTrue(torch.equal(args["value_cache"], value_expected))

    def test_folded_value_scale_is_one(self):
        q, k, v, positions, rotary, args = self._case(4)
        expected_v = v.clone()
        self.assertTrue(
            try_mimo_fused_rope_cache(q, k, v, positions, rotary, 1.0, args)
        )
        self.assertTrue(torch.equal(v, expected_v))

    def test_graph_replay(self):
        q, k, v, positions, rotary, args = self._case(120, shuffle_cache=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            accepted = try_mimo_fused_rope_cache(
                q, k, v, positions, rotary, 0.612, args
            )
        self.assertTrue(accepted)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(q).all())
        self.assertTrue(torch.isfinite(k).all())
        self.assertTrue(torch.isfinite(v).all())
        self.assertTrue(
            torch.equal(
                self._cached(args["key_cache"], args["slot_mapping"], value=False),
                k,
            )
        )
        self.assertTrue(
            torch.equal(
                self._cached(args["value_cache"], args["slot_mapping"], value=True),
                v,
            )
        )


if __name__ == "__main__":
    unittest.main()
