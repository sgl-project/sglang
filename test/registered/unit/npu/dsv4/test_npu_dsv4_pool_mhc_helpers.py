"""CPU unit tests for DSV4 pool/layout/mHC and MLA KV buffer helpers."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.dsv4 import (  # noqa: E402
    dsv4_memory_pool as dsv4_pool_mod,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (  # noqa: E402
    get_a3_c2_state_bank_count,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (  # noqa: E402
    DSV41NPUIndexerPool,
    DSV4NPUTokenToKVPool,
    NPUDeepSeekV4IndexerPool,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_mhc import post_torch  # noqa: E402
from sglang.srt.hardware_backend.npu.memory_pool_npu import (  # noqa: E402
    NPUMLATokenToKVPool,
)


class TestDSV4PoolMhcAndMlaHelpers(CustomTestCase):
    def test_dsv41_indexer_pool_contiguous_page_row_buffers(self):
        pool = object.__new__(DSV41NPUIndexerPool)
        buf = torch.zeros((4, 2, 8), dtype=torch.bfloat16)
        pool.index_k_buffer = [buf]

        with patch.object(dsv4_pool_mod, "is_npu_arch35", return_value=False):
            rows = pool.contiguous_page_row_buffers()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].dtype, torch.uint8)
        self.assertEqual(tuple(rows[0].shape), (4, 32))
        self.assertEqual(rows[0].data_ptr(), buf.data_ptr())

        sentinel = [torch.empty((4, 16), dtype=torch.uint8)]
        with (
            patch.object(dsv4_pool_mod, "is_npu_arch35", return_value=True),
            patch.object(
                NPUDeepSeekV4IndexerPool,
                "contiguous_page_row_buffers",
                return_value=sentinel,
            ) as super_fn,
        ):
            arch35_rows = pool.contiguous_page_row_buffers()
        self.assertIs(arch35_rows, sentinel)
        super_fn.assert_called_once()

    def test_dsv4_kv_pool_get_kv_layer_ids(self):
        pool = object.__new__(DSV4NPUTokenToKVPool)
        pool.c4_kv_pool = None
        self.assertEqual(pool.get_kv_layer_ids(), [])

        pool.c4_kv_pool = SimpleNamespace(kv_buffer=["b0", "b1"])
        pool.sources_by_ratio = {4: [10, 20]}
        pool._indexer_pool = lambda ratio: SimpleNamespace(
            index_k_buffer=["k0", "k1"],
            index_scale_buffer=["s0", "s1"],
        )
        self.assertEqual(pool.get_kv_layer_ids(), [10, 20, 10, 20, 10, 20])

    def test_get_a3_c2_state_bank_count(self):
        with patch(
            "sglang.srt.layers.dp_attention.get_eager_max_batch_size",
            return_value=4,
        ) as fn:
            self.assertEqual(get_a3_c2_state_bank_count(8), 8)
            fn.assert_called_once_with(7)

        with patch(
            "sglang.srt.layers.dp_attention.get_eager_max_batch_size",
            return_value=16,
        ):
            self.assertEqual(get_a3_c2_state_bank_count(8), 16)

    def test_dsv4_mhc_post_torch(self):
        gen = torch.Generator().manual_seed(0)
        batch, streams, hidden = 3, 4, 8
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                x = torch.randn(batch, hidden, generator=gen).to(dtype)
                residual = torch.randn(batch, streams, hidden, generator=gen).to(dtype)
                post_mix = torch.randn(batch, streams, generator=gen).to(dtype)
                comb = torch.randn(batch, streams, streams, generator=gen).to(dtype)

                out = post_torch(x, residual, post_mix, comb)
                expected = (
                    torch.bmm(comb.float().transpose(1, 2), residual.float())
                    + post_mix.float().unsqueeze(-1) * x.float().unsqueeze(1)
                ).to(dtype)
                self.assertEqual(out.dtype, dtype)
                self.assertEqual(tuple(out.shape), (batch, streams, hidden))
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_npu_mla_pool_set_mla_kv_buffer(self):
        pool = object.__new__(NPUMLATokenToKVPool)
        pool._raise_if_native_kv_cache_disabled = MagicMock()
        pool._set_kv_buffer_npu = MagicMock()

        layer = SimpleNamespace(layer_id=5)
        loc = torch.tensor([1, 3], dtype=torch.int64)
        k_nope = torch.zeros((2, 16), dtype=torch.bfloat16)
        k_rope = torch.zeros((2, 8), dtype=torch.bfloat16)

        pool.set_mla_kv_buffer(layer, loc, k_nope, k_rope)
        pool._raise_if_native_kv_cache_disabled.assert_called_once_with()
        args = pool._set_kv_buffer_npu.call_args.args
        self.assertIs(args[0], layer)
        self.assertEqual(args[1], 5)
        torch.testing.assert_close(args[2], loc)
        self.assertIs(args[3], k_nope)
        self.assertIs(args[4], k_rope)

        pool.set_mla_kv_buffer(layer, loc, k_nope, k_rope, layer_id_override=9)
        self.assertEqual(pool._set_kv_buffer_npu.call_args.args[1], 9)

        pool._set_kv_buffer_npu.reset_mock()
        pool._raise_if_native_kv_cache_disabled.side_effect = RuntimeError("disabled")
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            pool.set_mla_kv_buffer(layer, loc, k_nope, k_rope)
        pool._set_kv_buffer_npu.assert_not_called()


if __name__ == "__main__":
    unittest.main()
