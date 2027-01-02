# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Unit tests for DeepEP Waterfill Triton kernels."""

import unittest

import torch

from sglang.kernels.ops.moe.deepep_waterfill_kernels import (
    LOCAL_SHARED_MARKER,
    _LOCAL_PREF_DENOM,
    _LOCAL_PREF_NUMER,
    _count_routed_per_rank_kernel,
    materialize_waterfill_dispatch_fused,
)

try:
    from sglang.test.ci.ci_register import register_cuda_ci
    from sglang.test.test_utils import CustomTestCase

    register_cuda_ci(
        est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small"
    )
except ImportError:
    CustomTestCase = unittest.TestCase

DEVICE = "cuda"


def _reference_count_routed_per_rank(
    topk_ids: torch.Tensor, num_routed_experts: int, world_size: int
) -> torch.Tensor:
    old_epr = num_routed_experts // world_size
    ids = topk_ids.to(torch.int64).cpu()
    counts = torch.zeros(world_size, dtype=torch.int64)
    valid = ids >= 0
    ranks = (ids // old_epr).clamp(0, world_size - 1)
    for r in range(world_size):
        counts[r] = (valid & (ranks == r)).sum()
    return counts


def _reference_waterfill_expand(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    rank_load: torch.Tensor,
    num_routed_experts: int,
    world_size: int,
    source_rank: int,
    shared_weight: float,
    allow_all_ranks: bool = False,
    target_total: int = 0,
):
    """Exact 64-bit CPU reference matching _waterfill_expand_kernel."""
    num_tokens, topk = topk_ids.shape
    old_epr = num_routed_experts // world_size
    new_epr = old_epr + 1

    ids_cpu = topk_ids.to(torch.int64).cpu().tolist()
    weights_cpu = topk_weights.cpu()
    rl_cpu = [int(x) for x in rank_load.to(torch.int64).cpu().tolist()]

    total_effective_k = sum(rl_cpu)
    total_tokens_global_k = total_effective_k // topk
    derived_target_total = (
        total_effective_k + total_tokens_global_k + world_size - 1
    ) // world_size
    eff_target = target_total if target_total > 0 else derived_target_total

    exp_ids = torch.empty((num_tokens, topk + 1), dtype=topk_ids.dtype)
    exp_weights = torch.empty((num_tokens, topk + 1), dtype=topk_weights.dtype)

    for t in range(num_tokens):
        row = ids_cpu[t]
        best_count = rl_cpu[source_rank]
        best_rank = source_rank
        has_valid = False

        if allow_all_ranks:
            candidates = set(range(world_size))
            for r in range(world_size):
                tc = rl_cpu[r]
                if tc * _LOCAL_PREF_NUMER < best_count * _LOCAL_PREF_DENOM:
                    best_count = tc
                    best_rank = r
        else:
            candidates = {source_rank}

        for k in range(topk):
            eid = row[k]
            if eid >= 0:
                has_valid = True
                if not allow_all_ranks:
                    tr = max(0, min(eid // old_epr, world_size - 1))
                    candidates.add(tr)
                    tc = rl_cpu[tr]
                    if tc * _LOCAL_PREF_NUMER < best_count * _LOCAL_PREF_DENOM:
                        best_count = tc
                        best_rank = tr

        weights_per_rank = []
        total_w = 0
        for r in range(world_size):
            w = max(0, eff_target - rl_cpu[r])
            if r != source_rank:
                w = (w * _LOCAL_PREF_DENOM) // _LOCAL_PREF_NUMER
            if r in candidates:
                weights_per_rank.append(w)
                total_w += w
            else:
                weights_per_rank.append(0)

        if total_w > 0:
            seed = (t & 0xFFFFFFFF) ^ (((source_rank & 0xFFFFFFFF) * 0x9E3779B9) & 0xFFFFFFFF)
            seed = ((seed * 1664525) + 1013904223) & 0xFFFFFFFF
            u = seed % total_w
            chosen = source_rank
            cum = 0
            for r in range(world_size):
                w = weights_per_rank[r]
                if r in candidates and cum <= u < cum + w:
                    chosen = r
                cum += w
            best_rank = chosen

        shared_id = (
            best_rank * new_epr + old_epr if has_valid else LOCAL_SHARED_MARKER
        )
        for k in range(topk):
            eid = row[k]
            if eid >= 0:
                exp_ids[t, k] = eid + (eid // old_epr)
                exp_weights[t, k] = weights_cpu[t, k]
            else:
                exp_ids[t, k] = eid
                exp_weights[t, k] = 0.0
        exp_ids[t, topk] = shared_id
        exp_weights[t, topk] = shared_weight if has_valid else 0.0

    return exp_ids, exp_weights


class TestDeepEPWaterfillKernels(CustomTestCase):
    def _assert_matches_reference(
        self,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        rank_load: torch.Tensor,
        num_routed_experts: int,
        world_size: int,
        source_rank: int,
        shared_weight: float = 0.5,
        allow_all_ranks: bool = False,
        target_total: int = 0,
    ):
        out_ids, out_weights = materialize_waterfill_dispatch_fused(
            topk_ids,
            topk_weights,
            rank_load,
            num_routed_experts,
            world_size,
            source_rank,
            shared_weight,
            allow_all_ranks=allow_all_ranks,
            target_total=target_total,
        )
        ref_ids, ref_weights = _reference_waterfill_expand(
            topk_ids,
            topk_weights,
            rank_load,
            num_routed_experts,
            world_size,
            source_rank,
            shared_weight,
            allow_all_ranks=allow_all_ranks,
            target_total=target_total,
        )
        self.assertTrue(
            torch.equal(out_ids.cpu(), ref_ids),
            f"Expanded IDs mismatch for ws={world_size}, allow_all={allow_all_ranks}",
        )
        torch.testing.assert_close(out_weights.cpu(), ref_weights, rtol=0, atol=0)
        return out_ids, out_weights

    def test_large_world_size_ep32_ep64_ep128(self):
        """Regression test for signed int32 bitmask overflow at world_size >= 32."""
        torch.manual_seed(42)
        for ws in (32, 64, 128):
            epr = 2
            num_experts = ws * epr
            num_tokens = 128
            topk = 8
            topk_ids = torch.randint(
                0, num_experts, (num_tokens, topk), dtype=torch.int32, device=DEVICE
            )
            # Ensure high ranks (>= 32, >= 64) are actively routed.
            topk_ids[:, 0] = (ws - 1) * epr
            topk_ids[:, 1] = (ws - 2) * epr
            topk_weights = torch.rand(
                (num_tokens, topk), dtype=torch.float32, device=DEVICE
            )
            rank_load = torch.full((ws,), 1000, dtype=torch.int64, device=DEVICE)
            rank_load[ws - 4 :] = 10

            for allow_all in (True, False):
                for src_rank in (0, 1, ws - 1):
                    out_ids, _ = self._assert_matches_reference(
                        topk_ids,
                        topk_weights,
                        rank_load,
                        num_experts,
                        ws,
                        src_rank,
                        shared_weight=0.5,
                        allow_all_ranks=allow_all,
                        target_total=1200,
                    )
                    # Verify high ranks (>= 32) are actually selected for shared expert.
                    new_epr = epr + 1
                    chosen_ranks = out_ids[:, topk] // new_epr
                    self.assertTrue(
                        (chosen_ranks >= ws - 4).any().item(),
                        f"Expected ranks >= {ws - 4} to be selected for ws={ws}, allow_all={allow_all}",
                    )

    def test_non_power_of_two_world_size(self):
        """Regression test for tl.arange(0, world_size) crash on non-power-of-2 EP."""
        torch.manual_seed(7)
        for ws in (1, 3, 6, 12, 24, 48):
            epr = 4
            num_experts = ws * epr
            num_tokens = 96
            topk = 4
            topk_ids = torch.randint(
                0, num_experts, (num_tokens, topk), dtype=torch.int32, device=DEVICE
            )
            topk_weights = torch.rand(
                (num_tokens, topk), dtype=torch.float32, device=DEVICE
            )
            rank_load = (
                torch.arange(1, ws + 1, dtype=torch.int64, device=DEVICE) * 17
            )
            for allow_all in (True, False):
                self._assert_matches_reference(
                    topk_ids,
                    topk_weights,
                    rank_load,
                    num_experts,
                    ws,
                    source_rank=ws // 2,
                    shared_weight=1.0,
                    allow_all_ranks=allow_all,
                )

    def test_zero_total_weight_no_mod_by_zero(self):
        """Regression test for modulo-by-zero when total_w == 0."""
        torch.manual_seed(13)
        ws = 8
        epr = 8
        num_experts = ws * epr
        num_tokens = 256
        topk = 4
        topk_ids = torch.randint(
            0, num_experts, (num_tokens, topk), dtype=torch.int32, device=DEVICE
        )
        topk_weights = torch.rand(
            (num_tokens, topk), dtype=torch.float32, device=DEVICE
        )
        # All ranks are strictly above target_total -> total_w == 0 for every token.
        rank_load = torch.tensor(
            [500, 200, 600, 700, 800, 900, 1000, 1100],
            dtype=torch.int64,
            device=DEVICE,
        )
        for allow_all in (True, False):
            for target_total in (1, 100):
                self._assert_matches_reference(
                    topk_ids,
                    topk_weights,
                    rank_load,
                    num_experts,
                    ws,
                    source_rank=0,
                    shared_weight=0.75,
                    allow_all_ranks=allow_all,
                    target_total=target_total,
                )

    def test_non_contiguous_inputs_expand_and_count(self):
        """Regression test for hardcoded stride assumptions on sliced/transposed views."""
        torch.manual_seed(99)
        ws = 8
        num_experts = 64
        buf_ids = torch.randint(
            0, num_experts, (260, 15), dtype=torch.int32, device=DEVICE
        )
        buf_w = torch.rand((260, 15), dtype=torch.float32, device=DEVICE)
        ids_strided = buf_ids[::2, ::2][:, :6]
        w_strided = buf_w[::2, ::2][:, :6]
        self.assertFalse(ids_strided.is_contiguous())
        self.assertFalse(w_strided.is_contiguous())

        rl_buf = torch.arange(1, 2 * ws + 1, dtype=torch.int64, device=DEVICE) * 50
        rl_strided = rl_buf[::2]
        self.assertFalse(rl_strided.is_contiguous())

        for allow_all in (True, False):
            out_s_ids, out_s_w = self._assert_matches_reference(
                ids_strided,
                w_strided,
                rl_strided,
                num_experts,
                ws,
                source_rank=0,
                shared_weight=0.5,
                allow_all_ranks=allow_all,
            )
            out_c_ids, out_c_w = materialize_waterfill_dispatch_fused(
                ids_strided.contiguous(),
                w_strided.contiguous(),
                rl_strided.contiguous(),
                num_experts,
                ws,
                0,
                0.5,
                allow_all_ranks=allow_all,
            )
            self.assertTrue(torch.equal(out_s_ids, out_c_ids))
            torch.testing.assert_close(out_s_w, out_c_w, rtol=0, atol=0)

        # Also test transposed (column-major) view.
        ids_t = torch.randint(
            0, num_experts, (6, 130), dtype=torch.int32, device=DEVICE
        ).t()
        w_t = torch.rand((6, 130), dtype=torch.float32, device=DEVICE).t()
        self.assertFalse(ids_t.is_contiguous())
        self._assert_matches_reference(
            ids_t,
            w_t,
            rl_strided,
            num_experts,
            ws,
            source_rank=3,
            shared_weight=0.5,
            allow_all_ranks=False,
        )

        # Test _count_routed_per_rank_kernel directly on strided and transposed views.
        for view in (ids_strided, ids_t):
            counts = torch.zeros(ws, dtype=torch.int64, device=DEVICE)
            num_tokens, topk = view.shape
            BLOCK_SIZE = 256
            grid = ((num_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE,)
            _count_routed_per_rank_kernel[grid](
                view,
                counts,
                num_tokens,
                view.stride(0),
                view.stride(1),
                topk,
                num_experts // ws,
                ws,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            ref_counts = _reference_count_routed_per_rank(view, num_experts, ws)
            self.assertTrue(torch.equal(counts.cpu(), ref_counts))

    def test_large_rank_load_int64_no_overflow(self):
        """Regression test for int32 overflow in rank_load, w_vec, total_w, cum."""
        torch.manual_seed(123)
        ws = 8
        num_experts = 64
        num_tokens = 128
        topk = 4
        topk_ids = torch.randint(
            0, num_experts, (num_tokens, topk), dtype=torch.int32, device=DEVICE
        )
        topk_weights = torch.rand(
            (num_tokens, topk), dtype=torch.float32, device=DEVICE
        )
        # Values > 2^31 where w_vec * 10 and total_w overflow int32.
        rank_load = torch.tensor(
            [
                3_000_000_000,
                2_500_000_000,
                3_500_000_000,
                2_800_000_000,
                3_100_000_000,
                2_600_000_000,
                3_200_000_000,
                2_900_000_000,
            ],
            dtype=torch.int64,
            device=DEVICE,
        )
        for allow_all in (True, False):
            self._assert_matches_reference(
                topk_ids,
                topk_weights,
                rank_load,
                num_experts,
                ws,
                source_rank=2,
                shared_weight=0.5,
                allow_all_ranks=allow_all,
                target_total=4_000_000_000,
            )

        # Also test int32 rank_load where target_count * 11 overflows int32.
        rl_i32 = torch.tensor(
            [300_000_000, 250_000_000, 400_000_000, 210_000_000] * 2,
            dtype=torch.int32,
            device=DEVICE,
        )
        self._assert_matches_reference(
            topk_ids,
            topk_weights,
            rl_i32,
            num_experts,
            ws,
            source_rank=0,
            shared_weight=0.5,
            allow_all_ranks=False,
        )

    def test_empty_and_invalid_tokens_and_dtypes(self):
        """Test empty batch, invalid (-1) expert IDs, and multiple dtypes."""
        ws = 8
        num_experts = 64
        rl = torch.full((ws,), 100, dtype=torch.int64, device=DEVICE)

        # Empty batch
        empty_ids = torch.empty((0, 8), dtype=torch.int32, device=DEVICE)
        empty_w = torch.empty((0, 8), dtype=torch.bfloat16, device=DEVICE)
        out_ids, out_w = materialize_waterfill_dispatch_fused(
            empty_ids, empty_w, rl, num_experts, ws, 0, 0.5
        )
        self.assertEqual(out_ids.shape, (0, 9))
        self.assertEqual(out_w.shape, (0, 9))
        self.assertEqual(out_ids.dtype, torch.int32)
        self.assertEqual(out_w.dtype, torch.bfloat16)

        # Mix of all-invalid rows and partially-invalid rows across dtypes
        for id_dtype in (torch.int32, torch.int64):
            for w_dtype in (torch.float32, torch.bfloat16, torch.float16):
                ids = torch.tensor(
                    [
                        [-1, -1, -1, -1],
                        [0, -1, 17, -1],
                        [63, 32, 15, 8],
                    ],
                    dtype=id_dtype,
                    device=DEVICE,
                )
                w = torch.tensor(
                    [
                        [0.2, 0.3, 0.4, 0.1],
                        [0.5, 0.5, 0.25, 0.75],
                        [0.25, 0.25, 0.25, 0.25],
                    ],
                    dtype=w_dtype,
                    device=DEVICE,
                )
                self._assert_matches_reference(
                    ids, w, rl, num_experts, ws, source_rank=1, allow_all_ranks=False
                )

    def test_input_validation(self):
        """Regression test for input validation (ValueError instead of ZeroDivisionError)."""
        ids = torch.zeros((4, 4), dtype=torch.int32, device=DEVICE)
        w = torch.ones((4, 4), dtype=torch.float32, device=DEVICE)
        rl = torch.ones((8,), dtype=torch.int64, device=DEVICE)

        with self.assertRaises(ValueError):
            materialize_waterfill_dispatch_fused(ids, w, rl, 64, 0, 0, 0.5)
        with self.assertRaises(ValueError):
            materialize_waterfill_dispatch_fused(ids, w, rl, 64, -2, 0, 0.5)
        with self.assertRaises(ValueError):
            materialize_waterfill_dispatch_fused(ids, w, rl, 65, 8, 0, 0.5)
        with self.assertRaises(ValueError):
            materialize_waterfill_dispatch_fused(ids, w, rl, 64, 8, 8, 0.5)
        with self.assertRaises(ValueError):
            materialize_waterfill_dispatch_fused(ids, w, rl, 64, 8, -1, 0.5)
        with self.assertRaises(ValueError):
            materialize_waterfill_dispatch_fused(
                ids, w[:, :2], rl, 64, 8, 0, 0.5
            )
        with self.assertRaises(ValueError):
            materialize_waterfill_dispatch_fused(
                ids, w, rl[:4], 64, 8, 0, 0.5
            )
        with self.assertRaises(ValueError):
            materialize_waterfill_dispatch_fused(
                torch.empty((4, 0), dtype=torch.int32, device=DEVICE),
                torch.empty((4, 0), dtype=torch.float32, device=DEVICE),
                rl,
                64,
                8,
                0,
                0.5,
            )


if __name__ == "__main__":
    unittest.main()
