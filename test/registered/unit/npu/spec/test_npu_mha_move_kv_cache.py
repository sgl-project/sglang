import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")


def _make_mha_pool(*, dtype: torch.dtype, with_mxfp8_scales: bool = False):
    pool = NPUMHATokenToKVPool.__new__(NPUMHATokenToKVPool)
    pool.layer_num = 2
    pool.page_size = 4
    pool.head_num = 2
    pool.head_dim = 64
    pool.v_head_dim = 64
    pool.is_modelslim_mxfp8 = with_mxfp8_scales
    num_slots = 2 * 4
    layer_ids = torch.arange(2, dtype=torch.int64).view(2, 1, 1, 1)
    slot_ids = torch.arange(num_slots, dtype=torch.int64).view(1, num_slots, 1, 1)
    head_ids = torch.arange(2, dtype=torch.int64).view(1, 1, 2, 1)
    # Keep values within signed int8 range (-128..127) while keeping every
    # (layer, slot, head) and K/V pair distinct across slots.
    base = (
        (layer_ids * 16 + slot_ids + head_ids * 32)
        .expand(2, num_slots, 2, 64)
        .reshape(2, 2, 4, 2, 64)
    )
    pool._hicache_k_buffer = base.to(dtype)
    pool._hicache_v_buffer = (base + 64).to(dtype)
    if with_mxfp8_scales:
        pool._hicache_k_scale_buffer = torch.arange(
            2 * 2 * 4 * 2 * 1 * 2, dtype=torch.uint8
        ).view(2, 2, 4, 2, 1, 2)
        pool.k_scale_buffer = list(pool._hicache_k_scale_buffer.unbind(0))
    return pool


class TestNPUMHAMoveKVCache(CustomTestCase):
    def test_empty_tgt_loc_skips_native_kernel_for_fp16_and_bf16(self):
        for dtype in (torch.float16, torch.bfloat16):
            pool = _make_mha_pool(dtype=dtype)
            move_rows = Mock()
            fake_ops = SimpleNamespace(move_kv_cache_rows=move_rows)
            fake_pkg = SimpleNamespace(operators=SimpleNamespace(mem_cache=fake_ops))
            with patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu": fake_pkg,
                    "sgl_kernel_npu.operators": fake_pkg.operators,
                    "sgl_kernel_npu.operators.mem_cache": fake_ops,
                },
            ):
                empty = torch.empty((0,), dtype=torch.int64)
                pool._move_kv_cache_impl(empty, empty)
            move_rows.assert_not_called()

    def test_compaction_moves_mxfp8_k_scales_with_overlapping_slots(self):
        pool = _make_mha_pool(dtype=torch.uint8, with_mxfp8_scales=True)
        src_loc = torch.tensor([2, 3, 5], dtype=torch.int64)
        tgt_loc = torch.tensor([1, 2, 4], dtype=torch.int64)

        expected_k = pool._hicache_k_buffer.flatten(1, 2)[:, src_loc].clone()
        expected_v = pool._hicache_v_buffer.flatten(1, 2)[:, src_loc].clone()
        expected_scales = pool._hicache_k_scale_buffer.flatten(1, 2)[:, src_loc].clone()

        pool._move_kv_cache_impl(tgt_loc, src_loc)

        self.assertTrue(
            torch.equal(pool._hicache_k_buffer.flatten(1, 2)[:, tgt_loc], expected_k)
        )
        self.assertTrue(
            torch.equal(pool._hicache_v_buffer.flatten(1, 2)[:, tgt_loc], expected_v)
        )
        self.assertTrue(
            torch.equal(
                pool._hicache_k_scale_buffer.flatten(1, 2)[:, tgt_loc], expected_scales
            )
        )
        for layer_id in range(pool.layer_num):
            self.assertTrue(
                torch.equal(
                    pool.k_scale_buffer[layer_id].flatten(0, 1)[tgt_loc],
                    expected_scales[layer_id],
                )
            )

    def test_fallback_accepts_int32_and_non_1d_indices(self):
        pool = _make_mha_pool(dtype=torch.int8, with_mxfp8_scales=False)
        src_loc = torch.tensor([[4, 6]], dtype=torch.int32)
        tgt_loc = torch.tensor([[1, 2]], dtype=torch.int32)

        flat_src = src_loc.flatten().long()
        flat_tgt = tgt_loc.flatten().long()
        expected_k = pool._hicache_k_buffer.flatten(1, 2)[:, flat_src].clone()
        expected_v = pool._hicache_v_buffer.flatten(1, 2)[:, flat_src].clone()

        pool._move_kv_cache_impl(tgt_loc, src_loc)

        self.assertTrue(
            torch.equal(pool._hicache_k_buffer.flatten(1, 2)[:, flat_tgt], expected_k)
        )
        self.assertTrue(
            torch.equal(pool._hicache_v_buffer.flatten(1, 2)[:, flat_tgt], expected_v)
        )
