"""DeepSeek-V4.1 opus sparse attention on gfx950: a Reuse layer takes the compressed top-k CSR the
layer before it built, compress ratio 4 builds its own, and an index rewrite drops the cached one.
The attention kernel is replaced by a recorder of the CSR it is handed."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd-mi35x")

N, HEADS, WIDTH, PAGES, PAGE_SIZE = 24, 8, 512, 64, 64


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "gfx950 opus V4.1 attention")
class TestOpusTopkCsrCache(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.attention.dsv4 import opus_v41_attention_hip as m
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
            DSV4AttnMetadata,
        )

        cls.m = m
        cls.metadata = DSV4AttnMetadata
        bpt = KVLayout.V41_NEW.bytes_per_token
        cls.cache = torch.zeros(
            PAGES, PAGE_SIZE, 1, bpt, dtype=torch.uint8, device="cuda"
        )
        cls.swa = cls._lists(128, seed=0)
        cls.q = torch.randn(N, HEADS, 512, dtype=torch.bfloat16, device="cuda")

    @staticmethod
    def _lists(width, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        idx = torch.randint(
            0,
            PAGES * PAGE_SIZE,
            (N, width),
            dtype=torch.int32,
            device="cuda",
            generator=g,
        )
        length = torch.randint(
            0, width + 1, (N,), dtype=torch.int32, device="cuda", generator=g
        )
        return idx, length

    def _prefix_csr(self, csr_cache, ratio, topk):
        """The compressed source's (CSR indices, indptr) one layer's attention call is handed."""
        seen = []

        def kernel(q8, q_scale, pv, ps, prefix_idx, prefix_ptr, *_):
            seen.append((prefix_idx, prefix_ptr))
            return q8

        with mock.patch.object(self.m, "aiter_mla_sparse_prefill_v41", lambda: kernel):
            self.m.opus_v41_sparse_attention(
                self.q,
                self.cache,
                *self.swa,
                None,
                1.0,
                extra_k_cache=None if topk is None else self.cache,
                extra_indices=None if topk is None else topk[0],
                extra_topk_length=None if topk is None else topk[1],
                csr_cache=csr_cache,
                compress_ratio=ratio,
            )
        return seen[0]

    def _assert_fresh(self, csr, topk):
        idx, ptr = self.m.dense_to_csr(*topk)
        self.assertTrue(torch.equal(csr[1], ptr))
        total = int(ptr[-1])
        self.assertTrue(torch.equal(csr[0][:total], idx[:total]))

    def test_reuse_layer_takes_the_cached_csr(self):
        for ratio in (1, 2):
            csr_cache, topk = {}, self._lists(WIDTH, seed=ratio)
            first = self._prefix_csr(csr_cache, ratio, topk)
            reuse = self._prefix_csr(csr_cache, ratio, topk)
            self.assertIs(reuse[0], first[0], ratio)
            self.assertIs(reuse[1], first[1], ratio)
            self._assert_fresh(reuse, topk)

    def test_ratio4_builds_its_own(self):
        csr_cache, topk = {}, self._lists(WIDTH, seed=4)
        first = self._prefix_csr(csr_cache, 4, topk)
        second = self._prefix_csr(csr_cache, 4, topk)
        self.assertIsNot(second[1], first[1])
        self.assertFalse(any("opus_topk_csr" in key for key in csr_cache))
        self._assert_fresh(second, topk)

    def test_no_cache_dict_builds_every_call(self):
        topk = self._lists(WIDTH, seed=5)
        first = self._prefix_csr(None, 1, topk)
        second = self._prefix_csr(None, 1, topk)
        self.assertIsNot(second[1], first[1])
        self._assert_fresh(second, topk)

    def test_index_rewrite_drops_the_cached_csr(self):
        csr_cache = {}
        topk1, topk2 = self._lists(WIDTH, seed=11), self._lists(WIDTH, seed=12)
        kept = self._prefix_csr(csr_cache, 1, topk1)
        stale = self._prefix_csr(csr_cache, 2, topk2)
        new_idx, new_len = self._lists(WIDTH, seed=13)
        topk2[0].copy_(new_idx)
        topk2[1].copy_(new_len)
        self.metadata.drop_folded_sparse_indices(
            SimpleNamespace(_aiter_sparse_masked_indices=csr_cache), 2
        )
        rebuilt = self._prefix_csr(csr_cache, 2, topk2)
        self.assertIsNot(rebuilt[1], stale[1])
        self._assert_fresh(rebuilt, topk2)
        self.assertIs(self._prefix_csr(csr_cache, 1, topk1)[1], kept[1])

    def test_swa_only_rows_share_one_empty_indptr(self):
        csr_cache = {}
        calls = [self._prefix_csr(csr_cache, None, None)[1] for _ in range(2)]
        self.assertIs(calls[1], calls[0])
        self.assertEqual(calls[0].shape, (N + 1,))
        self.assertFalse(bool(calls[0].any()))


if __name__ == "__main__":
    unittest.main()
