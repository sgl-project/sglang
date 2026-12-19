import unittest

import torch

from sglang.kernels.ops.moe.deepep_waterfill_kernels import (
    _LOCAL_PREF_DENOM,
    _LOCAL_PREF_NUMER,
    LOCAL_SHARED_MARKER,
    _count_routed_per_rank_kernel,
    materialize_waterfill_dispatch_fused,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Python reference matching the Waterfill dispatch specification."""
    num_tokens, topk = topk_ids.shape
    old_epr = num_routed_experts // world_size
    new_epr = old_epr + 1
    ids_cpu = topk_ids.detach().cpu().to(torch.int64)
    w_cpu = topk_weights.detach().cpu()
    load = rank_load.detach().cpu().to(torch.int64).tolist()

    total_effective_k = sum(load[:world_size])
    total_tokens_global_k = total_effective_k // topk
    derived_target = (
        total_effective_k + total_tokens_global_k + world_size - 1
    ) // world_size
    eff_target = target_total if target_total > 0 else derived_target

    out_ids = torch.empty((num_tokens, topk + 1), dtype=topk_ids.dtype)
    out_w = torch.empty((num_tokens, topk + 1), dtype=topk_weights.dtype)

    for t in range(num_tokens):
        row_ids = ids_cpu[t].tolist()
        best_count = load[source_rank]
        best_rank = source_rank
        has_valid = False

        if allow_all_ranks:
            candidates = set(range(world_size))
            for r in range(world_size):
                if load[r] * _LOCAL_PREF_NUMER < best_count * _LOCAL_PREF_DENOM:
                    best_count = load[r]
                    best_rank = r
            for eid in row_ids:
                if eid >= 0:
                    has_valid = True
        else:
            candidates = {source_rank}
            for eid in row_ids:
                if eid >= 0:
                    has_valid = True
                    tr = min(max(eid // old_epr, 0), world_size - 1)
                    candidates.add(tr)
                    if load[tr] * _LOCAL_PREF_NUMER < best_count * _LOCAL_PREF_DENOM:
                        best_count = load[tr]
                        best_rank = tr

        weights = []
        total_w = 0
        for r in range(world_size):
            w_r = max(eff_target - load[r], 0)
            if r != source_rank:
                w_r = (w_r * _LOCAL_PREF_DENOM) // _LOCAL_PREF_NUMER
            if r not in candidates:
                w_r = 0
            weights.append(w_r)
            total_w += w_r

        if total_w > 0:
            seed = (t ^ ((source_rank * 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
            seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
            u = seed % total_w
            chosen = source_rank
            cum = 0
            for r in range(world_size):
                w_r = weights[r]
                if r in candidates and cum <= u < cum + w_r:
                    chosen = r
                cum += w_r
            best_rank = chosen

        shared_id = best_rank * new_epr + old_epr if has_valid else LOCAL_SHARED_MARKER
        for k in range(topk):
            eid = row_ids[k]
            out_ids[t, k] = eid + (eid // old_epr) if eid >= 0 else eid
            out_w[t, k] = w_cpu[t, k] if eid >= 0 else 0.0
        out_ids[t, topk] = shared_id
        out_w[t, topk] = shared_weight if has_valid else 0.0

    return out_ids.to(topk_ids.device), out_w.to(topk_weights.device)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDeepEPWaterfillKernels(unittest.TestCase):
    def test_ep32_ep64_ep128_no_bitmask_overflow(self):
        """world_size >= 32 (32/64/128-GPU EP) must not overflow the candidate
        rank mask and must route shared experts to high ranks (>= 32)."""
        torch.manual_seed(42)
        for world_size in (32, 64, 128, 160):
            for allow_all in (True, False):
                with self.subTest(world_size=world_size, allow_all=allow_all):
                    num_tokens = 128
                    topk = 8
                    epr = 2
                    num_experts = world_size * epr
                    source_rank = world_size - 1
                    topk_ids = torch.randint(
                        0,
                        num_experts,
                        (num_tokens, topk),
                        dtype=torch.int32,
                        device="cuda",
                    )
                    topk_weights = torch.rand(
                        (num_tokens, topk), dtype=torch.float32, device="cuda"
                    )
                    # Make the highest ranks lightly loaded so waterfill must pick them.
                    rank_load = torch.full(
                        (world_size,), 1000, dtype=torch.int64, device="cuda"
                    )
                    rank_load[world_size - 4 :] = 10

                    got_ids, got_w = materialize_waterfill_dispatch_fused(
                        topk_ids,
                        topk_weights,
                        rank_load,
                        num_routed_experts=num_experts,
                        world_size=world_size,
                        source_rank=source_rank,
                        shared_weight=0.5,
                        allow_all_ranks=allow_all,
                        target_total=1200,
                    )
                    ref_ids, ref_w = _reference_waterfill_expand(
                        topk_ids,
                        topk_weights,
                        rank_load,
                        num_routed_experts=num_experts,
                        world_size=world_size,
                        source_rank=source_rank,
                        shared_weight=0.5,
                        allow_all_ranks=allow_all,
                        target_total=1200,
                    )
                    self.assertTrue(torch.equal(got_ids, ref_ids))
                    self.assertTrue(torch.equal(got_w, ref_w))
                    # Verify high ranks (>= 31) were actually assigned.
                    shared_ranks = got_ids[:, topk] // (epr + 1)
                    self.assertTrue(bool((shared_ranks >= 31).any().item()))

    def test_non_power_of_two_world_size(self):
        """Non-power-of-2 EP sizes (3, 6, 12, 24, 48) must not crash tl.arange."""
        torch.manual_seed(7)
        for world_size in (3, 6, 12, 24, 48):
            for allow_all in (True, False):
                with self.subTest(world_size=world_size, allow_all=allow_all):
                    num_tokens = 96
                    topk = 4
                    epr = 4
                    num_experts = world_size * epr
                    topk_ids = torch.randint(
                        0,
                        num_experts,
                        (num_tokens, topk),
                        dtype=torch.int32,
                        device="cuda",
                    )
                    topk_weights = torch.rand(
                        (num_tokens, topk), dtype=torch.float32, device="cuda"
                    )
                    rank_load = (
                        torch.arange(
                            1, world_size + 1, dtype=torch.int64, device="cuda"
                        )
                        * 17
                    )
                    got_ids, got_w = materialize_waterfill_dispatch_fused(
                        topk_ids,
                        topk_weights,
                        rank_load,
                        num_routed_experts=num_experts,
                        world_size=world_size,
                        source_rank=world_size // 2,
                        shared_weight=1.0,
                        allow_all_ranks=allow_all,
                        target_total=0,
                    )
                    ref_ids, ref_w = _reference_waterfill_expand(
                        topk_ids,
                        topk_weights,
                        rank_load,
                        num_routed_experts=num_experts,
                        world_size=world_size,
                        source_rank=world_size // 2,
                        shared_weight=1.0,
                        allow_all_ranks=allow_all,
                        target_total=0,
                    )
                    self.assertTrue(torch.equal(got_ids, ref_ids))
                    self.assertTrue(torch.equal(got_w, ref_w))

    def test_zero_total_weight_no_div_by_zero(self):
        """When all candidate ranks exceed target_total (total_w == 0), the
        kernel must not divide/modulo by zero and must match best_rank fallback."""
        torch.manual_seed(11)
        world_size = 16
        num_tokens = 128
        topk = 8
        epr = 4
        num_experts = world_size * epr
        topk_ids = torch.randint(
            0, num_experts, (num_tokens, topk), dtype=torch.int32, device="cuda"
        )
        topk_weights = torch.rand(
            (num_tokens, topk), dtype=torch.float32, device="cuda"
        )
        rank_load = torch.arange(
            500, 500 + world_size * 20, 20, dtype=torch.int64, device="cuda"
        )
        for allow_all in (True, False):
            got_ids, got_w = materialize_waterfill_dispatch_fused(
                topk_ids,
                topk_weights,
                rank_load,
                num_routed_experts=num_experts,
                world_size=world_size,
                source_rank=5,
                shared_weight=0.75,
                allow_all_ranks=allow_all,
                target_total=100,  # Strictly below every rank's load -> total_w == 0
            )
            ref_ids, ref_w = _reference_waterfill_expand(
                topk_ids,
                topk_weights,
                rank_load,
                num_routed_experts=num_experts,
                world_size=world_size,
                source_rank=5,
                shared_weight=0.75,
                allow_all_ranks=allow_all,
                target_total=100,
            )
            self.assertTrue(torch.equal(got_ids, ref_ids))
            self.assertTrue(torch.equal(got_w, ref_w))

    def test_non_contiguous_strides_count_and_expand(self):
        """Strided/sliced views of topk_ids and topk_weights must produce
        identical counts and expanded outputs to contiguous tensors."""
        torch.manual_seed(99)
        world_size = 8
        num_tokens = 130
        topk = 6
        epr = 8
        num_experts = world_size * epr

        ids_backing = torch.randint(
            0,
            num_experts,
            (num_tokens * 2, topk * 2 + 3),
            dtype=torch.int32,
            device="cuda",
        )
        w_backing = torch.rand(
            (num_tokens * 2, topk * 2 + 3), dtype=torch.float32, device="cuda"
        )
        topk_ids_strided = ids_backing[::2, ::2][:, :topk]
        topk_w_strided = w_backing[::2, ::2][:, :topk]
        self.assertFalse(topk_ids_strided.is_contiguous())
        self.assertFalse(topk_w_strided.is_contiguous())

        # Verify _count_routed_per_rank_kernel respects strides.
        counts_strided = torch.zeros(world_size, dtype=torch.int64, device="cuda")
        counts_contig = torch.zeros(world_size, dtype=torch.int64, device="cuda")
        grid = ((num_tokens + 255) // 256,)
        _count_routed_per_rank_kernel[grid](
            topk_ids_strided,
            counts_strided,
            num_tokens,
            topk,
            epr,
            world_size,
            topk_ids_strided.stride(0),
            topk_ids_strided.stride(1),
            BLOCK_SIZE=256,
        )
        topk_ids_contig = topk_ids_strided.contiguous()
        _count_routed_per_rank_kernel[grid](
            topk_ids_contig,
            counts_contig,
            num_tokens,
            topk,
            epr,
            world_size,
            topk_ids_contig.stride(0),
            topk_ids_contig.stride(1),
            BLOCK_SIZE=256,
        )
        self.assertTrue(torch.equal(counts_strided, counts_contig))

        # Verify materialize_waterfill_dispatch_fused respects strides.
        got_s_ids, got_s_w = materialize_waterfill_dispatch_fused(
            topk_ids_strided,
            topk_w_strided,
            counts_strided,
            num_routed_experts=num_experts,
            world_size=world_size,
            source_rank=3,
            shared_weight=0.5,
            allow_all_ranks=False,
            target_total=0,
        )
        got_c_ids, got_c_w = materialize_waterfill_dispatch_fused(
            topk_ids_contig,
            topk_w_strided.contiguous(),
            counts_contig,
            num_routed_experts=num_experts,
            world_size=world_size,
            source_rank=3,
            shared_weight=0.5,
            allow_all_ranks=False,
            target_total=0,
        )
        self.assertTrue(torch.equal(got_s_ids, got_c_ids))
        self.assertTrue(torch.equal(got_s_w, got_c_w))

    def test_large_int64_rank_load_and_invalid_tokens(self):
        """Large int64 loads (> 2^31) and all-negative padding tokens."""
        world_size = 16
        num_tokens = 64
        topk = 4
        epr = 4
        num_experts = world_size * epr
        topk_ids = torch.randint(
            0, num_experts, (num_tokens, topk), dtype=torch.int32, device="cuda"
        )
        topk_ids[0::4, :] = -1
        topk_weights = torch.rand(
            (num_tokens, topk), dtype=torch.float32, device="cuda"
        )
        rank_load = torch.full(
            (world_size,), 3_000_000_000, dtype=torch.int64, device="cuda"
        )
        rank_load[12:] = 100_000_000
        got_ids, got_w = materialize_waterfill_dispatch_fused(
            topk_ids,
            topk_weights,
            rank_load,
            num_routed_experts=num_experts,
            world_size=world_size,
            source_rank=0,
            shared_weight=1.0,
            allow_all_ranks=True,
            target_total=3_500_000_000,
        )
        ref_ids, ref_w = _reference_waterfill_expand(
            topk_ids,
            topk_weights,
            rank_load,
            num_routed_experts=num_experts,
            world_size=world_size,
            source_rank=0,
            shared_weight=1.0,
            allow_all_ranks=True,
            target_total=3_500_000_000,
        )
        self.assertTrue(torch.equal(got_ids, ref_ids))
        self.assertTrue(torch.equal(got_w, ref_w))
        self.assertTrue(bool((got_ids[0::4, topk] == LOCAL_SHARED_MARKER).all().item()))
        self.assertTrue(bool((got_w[0::4, :] == 0.0).all().item()))

    def test_empty_batch_and_validation(self):
        empty_ids = torch.empty((0, 8), dtype=torch.int32, device="cuda")
        empty_w = torch.empty((0, 8), dtype=torch.float32, device="cuda")
        rank_load = torch.zeros(8, dtype=torch.int64, device="cuda")
        out_ids, out_w = materialize_waterfill_dispatch_fused(
            empty_ids, empty_w, rank_load, 64, 8, 0, 1.0
        )
        self.assertEqual(out_ids.shape, (0, 9))
        self.assertEqual(out_w.shape, (0, 9))
        with self.assertRaises(ValueError):
            materialize_waterfill_dispatch_fused(
                empty_ids, empty_w, rank_load, 64, 0, 0, 1.0
            )
        with self.assertRaises(ValueError):
            materialize_waterfill_dispatch_fused(
                empty_ids, empty_w, rank_load, 65, 8, 0, 1.0
            )


if __name__ == "__main__":
    unittest.main()
