import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.environ import envs
from sglang.srt.eplb.covariance import (
    load_gram,
    plan_placement,
    plan_swaps,
    transfer_groups,
)
from sglang.srt.eplb.covariance_init import (
    _gram_to_correlation,
    compute_probe_grams,
    solve_layer_dispersion,
)
from sglang.srt.eplb.covariance_runtime import (
    PLAN_LEAD,
    CovarianceRuntime,
    _count_stats,
    _old_slots_for_layers,
    _perm_layer_groups,
    _perm_transfer_layout,
    _plan,
    _shard_counts,
    _shard_gram_gpu,
    _signature,
    _transfer_layout,
)
from sglang.srt.eplb.covariance_transfer import (
    plan_all_packed_transfers,
    source_slots_for_dst,
)
from sglang.srt.eplb.expert_distribution import _CircularBuffer
from sglang.srt.eplb.expert_location import ExpertLocationMetadata
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _worker(rank, path, transfer):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=path, rank=rank, world_size=3, timeout=timedelta(seconds=40)
    )
    runtime = CovarianceRuntime(128, 16, 0, 1, transfer=transfer)
    try:
        # Both lanes hit their exact safe maximum. Include a padded layer.
        limit = 32767 // 3
        x = torch.tensor(
            [limit, limit, rank, limit - rank, 17, 0], dtype=torch.int32
        ).repeat(5, 4, 1)
        stats = _count_stats(x, rank, 3)
        compact, _, phase, _ = _shard_counts(x, rank, 3, stats)
        assert phase == "reduce_scatter"
        stats[1] += 1
        wide, _, _, _ = _shard_counts(x, rank, 3, stats)
        torch.testing.assert_close(compact.int(), wide)
        assert compact.nbytes * 2 == wide.nbytes
        # Uneven layer partition, odd local capacity and a single
        # non-owner contribution on one source exercise both transports.
        for amount in (32767, 32768):
            owner = torch.zeros(5, 4, 9, dtype=torch.int32)
            owner[..., rank * 3 : (rank + 1) * 3] = amount - rank
            stats = _count_stats(owner, rank, 3)
            shard, _, phase, size = _shard_counts(owner, rank, 3, stats)
            assert phase == "owner_exchange" and size == 6 * 4 * 3 * (
                2 if amount == 32767 else 4
            )
            assert shard[0, 0].tolist() == [
                amount - r for r in range(3) for _ in range(3)
            ]
            if rank == 2:
                assert shard[1].sum() == 0
            if rank == 0:
                owner[0, 0, 4] += 5
            stats = _count_stats(owner, rank, 3)
            shard, _, phase, _ = _shard_counts(owner, rank, 3, stats)
            assert phase == "reduce_scatter" and shard.dtype == torch.int32
            if rank == 0:
                assert shard[0, 0, 4] == amount + 4
        rows = torch.tensor([[4, 0, 3, 5, 1, 2], [1, 2, 3, 5, 4, 0]])
        inverse = rows.argsort(1)
        padded = torch.full((2, 6, 6), -1)
        padded[..., 0] = inverse
        meta = ExpertLocationMetadata(
            rows.clone(),
            rows.clone(),
            padded.clone(),
            padded.clone(),
            torch.ones_like(rows),
            3,
            inverse.clone(),
        )
        gate = meta.mega_gate_maps("static")[0]
        location = gate.data_ptr()
        # Non-contiguous weights plus a differently sized/dtyped scale.
        local = slice(rank * 2, rank * 2 + 2)
        weights = {
            i: [
                r[local, None, None].expand(2, 2, 3).clone().transpose(1, 2),
                r[local, None].to(torch.uint8),
            ]
            for i, r in enumerate(rows)
        }
        x = torch.tensor(
            [[99, 99, 0, 0, 46, 46], [0, 0, 99, 99, 46, 46]], dtype=torch.int32
        )
        counts = x.repeat(64, 1).repeat(2, 1, 1)
        recorder = SimpleNamespace(
            snapshot_physical_counts=lambda: counts.clone(),
            reset_physical_counts=Mock(),
        )
        cycle = runtime.rebalance(recorder, meta, weights)
        for _ in range(PLAN_LEAD + 1):
            next(cycle)
            torch.testing.assert_close(meta.physical_to_logical_map, rows)
            torch.testing.assert_close(weights[0][0][:, 0, 0], rows[0, local])
        next(cycle)
        assert not torch.equal(meta.physical_to_logical_map[0], rows[0])
        torch.testing.assert_close(meta.physical_to_logical_map[1], rows[1])
        assert list(cycle) == []
        recorder.reset_physical_counts.assert_called_once()
        installed = meta.physical_to_logical_map
        assert gate.data_ptr() == location
        torch.testing.assert_close(gate[..., 0].long(), installed.argsort(1))
        torch.testing.assert_close(
            meta.logical_to_all_physical_map_cpu[..., 0], installed.argsort(1)
        )
        torch.testing.assert_close(meta.physical_to_logical_map_cpu, installed)
        for i, r in enumerate(installed):
            torch.testing.assert_close(
                weights[i][0], r[local, None, None].expand(2, 3, 2)
            )
            torch.testing.assert_close(weights[i][1][:, 0].long(), r[local])
        # No moves or reset on a balanced window.
        counts.fill_(1)
        assert len(list(runtime.rebalance(recorder, meta, weights))) == PLAN_LEAD
        recorder.reset_physical_counts.assert_called_once()
        # Only one DP source exceeds the range. Every rank must use
        # full-width reduction without extra planning delay.
        counts.fill_(limit + 1 if rank == 2 else 1)
        assert len(list(runtime.rebalance(recorder, meta, weights))) == PLAN_LEAD
        recorder.reset_physical_counts.assert_called_once()
        # Even a rank with no payload must veto a divergent layout.
        if rank == 2:
            meta.physical_to_logical_map_cpu[0] = rows[0]
        try:
            list(runtime.rebalance(recorder, meta, weights))
        except RuntimeError as exc:
            assert "ranks disagree" in str(exc)
        else:
            raise AssertionError("Expected collective rejection")
    finally:
        runtime.worker.shutdown()
        dist.destroy_process_group()


class TestCovariance(unittest.TestCase):
    def test_two_node_prefill_guard(self):
        model = SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v3", architectures=["DeepseekV3ForCausalLM"]
            ),
            hf_text_config=SimpleNamespace(
                num_hidden_layers=12, first_k_dense_replace=2, moe_layer_freq=2
            ),
        )
        moe = SimpleNamespace(
            moe_a2a_backend="deepep_v2",
            ep_dispatch_algorithm="static",
            expert_distribution_recorder_mode="stat",
            expert_distribution_recorder_buffer_size=32,
            elastic_ep_backend=None,
            eplb_algorithm="covariance",
            eplb_rebalance_num_iterations=32,
            eplb_rebalance_layers_per_chunk=4,
        )
        parallel = SimpleNamespace(
            nnodes=2,
            tp_size=16,
            attn_dp_size=8,
            attn_tp_size=2,
            moe_ep_size=16,
            moe_ep_rank=0,
        )
        role = SimpleNamespace(
            disaggregation_mode="prefill", enable_pd_role_switch=False
        )
        with (
            patch("sglang.srt.runtime_context.get_disagg", return_value=role),
            patch("sglang.srt.weight_cache.utils.assert_weight_cache_inactive"),
            patch.object(dist, "get_world_size", return_value=16),
            patch.object(dist, "get_rank", return_value=0),
            envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(False),
        ):
            runtime = CovarianceRuntime.from_config(model, moe, parallel)
            self.addCleanup(runtime.worker.shutdown)
            self.assertTrue(runtime.prefill)
            self.assertEqual(runtime.routed_layers, (2, 4, 6, 8, 10))
            self.assertEqual(runtime.ranks_per_node, 8)
            with (
                patch.object(parallel, "attn_dp_size", 2),
                patch.object(parallel, "attn_tp_size", 8),
            ):
                tp8 = CovarianceRuntime.from_config(model, moe, parallel)
                self.addCleanup(tp8.worker.shutdown)
                self.assertTrue(tp8.prefill)
                self.assertEqual(tp8.ranks_per_node, 8)
            for target, key, value in [
                (model.hf_config, "architectures", ["UnregisteredModel"]),
                (model.hf_text_config, "moe_layer_freq", 0),
                (model.hf_text_config, "moe_layer_freq", None),
                (model.hf_text_config, "first_k_dense_replace", 12),
                (model.hf_text_config, "moe_layer_freq", 16),
                (parallel, "nnodes", 1),
                (parallel, "moe_ep_size", 8),
                (parallel, "attn_tp_size", 8),
                (role, "disaggregation_mode", "decode"),
                (role, "enable_pd_role_switch", True),
                (moe, "moe_a2a_backend", "deepep"),
            ]:
                with self.subTest(key=key), patch.object(target, key, value):
                    with self.assertRaises(ValueError):
                        CovarianceRuntime.from_config(model, moe, parallel)

    def test_prefill_dense_prefix(self):
        rows = torch.arange(4).repeat(3, 1)
        meta = SimpleNamespace(
            num_local_physical_experts=2,
            num_logical_experts=4,
            physical_to_logical_map_cpu=rows,
            physical_to_logical_map=rows,
            logical_to_rank_dispatch_physical_map=rows.clone(),
            ep_size=2,
        )
        weights = {2: [torch.ones(2, 3, dtype=torch.uint8)]}
        counts = torch.zeros((2, 8, 4), dtype=torch.int32)
        args = (counts, None, 0, 2, 128, 8, 0, meta, weights, False, 1, 0)
        plan, _, _ = _plan(*args, routed_layers=(2,))
        torch.testing.assert_close(plan[:2], rows[:2].int())
        counts[1, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, "dense layer"):
            _plan(*args, routed_layers=(2,))
        with self.assertRaisesRegex(ValueError, "Routed layer IDs"):
            _signature(meta, weights, 2, routed_layers=(1, 2))

    def test_cross_node_payback(self):
        # The best swap can go to rank 0 or 3. The latter shares rank
        # 2's node. Equal gains use the first physical pair by default.
        counts = np.tile([0, 0, 40, 40, 90, 90, 0, 0], (128, 1))
        args = counts, 4, 0, 128, 1, 0
        self.assertEqual(plan_swaps(*args), [(0, 4)])
        self.assertEqual(
            plan_swaps(*args, ranks_per_node=2, cross_node_cost=1), [(4, 6)]
        )
        self.assertEqual(
            plan_swaps(*args, ranks_per_node=4, cross_node_cost=10000), [(0, 4)]
        )
        self.assertEqual(plan_swaps(*args, ranks_per_node=1, cross_node_cost=10000), [])
        for size, cost in [(3, 1), (0, 1), (2, -1)]:
            with self.assertRaises(ValueError):
                plan_swaps(*args, ranks_per_node=size, cross_node_cost=cost)

    def test_net_gain_matches_exhaustive_search(self):
        # Evaluate every swap from the per-step rank loads directly. The
        # planner uses a Gram matrix and only one candidate per rank pair.
        rng = np.random.default_rng(405)
        counts = rng.poisson(
            [2, 8, 5, 12, 18, 10, 24, 22, 28, 70, 83, 65], size=(128, 12)
        )
        total = counts.sum(1)
        forecast = total.sum() / 4

        def variance(x):
            loads = x.reshape(-1, 4, 3).sum(2)
            return np.average(
                ((4 * loads / total[:, None] - 1) ** 2).mean(1), weights=total
            )

        before = variance(counts)
        for surcharge in (0, 100, 1000, 10000):
            candidates = {}
            for i in range(12):
                for j in range(i + 1, 12):
                    if i // 3 == j // 3:
                        continue
                    x = counts.copy()
                    x[:, [i, j]] = x[:, [j, i]]
                    after = variance(x)
                    if before - after <= max(
                        2 / (12 * np.sqrt(128)), 0.5 * before / np.sqrt(128)
                    ):
                        continue
                    cost = 2 * (15 + surcharge * (i // 6 != j // 6))
                    candidates[i, j] = (
                        forecast * (np.sqrt(before) - np.sqrt(after)) - cost
                    )
            best = max(candidates, key=candidates.get)
            actual = plan_swaps(
                counts, 4, 0, 128, 1, 15, ranks_per_node=2, cross_node_cost=surcharge
            )
            self.assertEqual(actual, [best] if candidates[best] > 0 else [])

    def test_adaptive_cutovers(self):
        self.assertEqual(transfer_groups({}, 8, 3, None), [])
        plan = {
            0: [(0, 3), (6, 9)],
            1: [(12, 15), (18, 21)],
            2: [(0, 3)],
            3: [(6, 9)],
            4: [(12, 15)],
            5: [(18, 21)],
        }
        capped = transfer_groups(plan, 8, 3, 2)
        self.assertEqual(len(capped), 3)
        self.assertTrue(all(len(x) == 2 for x in capped))
        packed = transfer_groups(plan, 8, 3, None)
        self.assertEqual(packed, [[0, 1], [2, 3, 4, 5]])
        self.assertEqual(
            transfer_groups(dict(reversed(list(plan.items()))), 8, 3, None), packed
        )

    def test_adaptive_respects_individual_rank_limits(self):
        rng = np.random.default_rng(1216)
        for _ in range(40):
            plan = {}
            for layer in range(40):
                # Every rank owns four slots. Use a distinct slot per pair.
                pairs = []
                for offset in range(rng.integers(1, 5)):
                    a, b = rng.choice(8, 2, replace=False)
                    pairs.append((4 * a + offset, 4 * b + offset))
                plan[layer] = pairs

            def loads(chunk, plan=plan):
                groups = transfer_groups(plan, 8, 4, chunk)
                self.assertEqual(
                    sorted(i for group in groups for i in group), list(plan)
                )
                return np.stack(
                    [
                        np.bincount(
                            np.array([pair for i in group for pair in plan[i]]).ravel()
                            // 4,
                            minlength=8,
                        )
                        for group in groups
                    ]
                )

            base, packed = loads(2), loads(None)
            self.assertLessEqual(len(packed), len(base))
            self.assertTrue(np.all(packed.max(0) <= base.max(0)))
            self.assertLessEqual(packed.sum(1).max(), base.sum(1).max())
            self.assertLessEqual(packed.max(1).sum(), base.max(1).sum())

    def test_group_disjoint_senders(self):
        plan = {3: [(4, 6)], 0: [(0, 2)], 1: [(0, 2)], 2: [(4, 6)]}
        balanced = transfer_groups(plan, 4, 2, 2)
        self.assertEqual(balanced, [[0, 2], [1, 3]])
        self.assertEqual(
            transfer_groups(dict(reversed(list(plan.items()))), 4, 2, 2), balanced
        )
        self.assertEqual(transfer_groups(plan, 4, 2, 1), [[0], [1], [2], [3]])
        self.assertEqual(transfer_groups({}, 4, 2, 2), [])

    def test_transfer_layout(self):
        weights = {
            0: [
                torch.ones(2, 3, dtype=torch.uint8),
                torch.ones(2, 4, dtype=torch.float64),
            ],
            1: [torch.ones(2, 17, dtype=torch.uint8)],
        }
        plan = {0: [(0, 5), (3, 1)], 1: [(4, 0)]}
        sizes = [
            _transfer_layout([0, 1], plan, weights, 2, rank, 3)[0] for rank in range(3)
        ]
        self.assertEqual(sizes, [[0, 48, 80], [48, 0, 0], [80, 0, 0]])

    def test_normalized_work(self):
        x = np.array([[0, 0, 0, 0], [0, 1, 128, 129], [256, 257, 0, 1]])
        work = np.array([[0, 2, 2, 3], [3, 4, 0, 2]])
        total = work.sum(1)
        expected = (
            sum(np.outer(row, row) / t for row, t in zip(work, total)) * 4 / total.sum()
        )
        np.testing.assert_allclose(load_gram(x, 2, 128), expected)
        np.testing.assert_allclose(load_gram(x, 2, 0).sum(), 4)

    def test_same_marginals_and_payback(self):
        x = np.tile([[100, 100, 0, 0], [0, 0, 100, 100]], (64, 1))
        for tile in (0, 16, 128):
            assert len(plan_swaps(x, 2, tile, 128, 4, 1500)) == 1
            for y in (x[:, [0, 2, 1, 3]], x * 0, np.array([[100, 100, 99, 99]])):
                assert not plan_swaps(y, 2, tile, 128, 4, 1500)
            assert not plan_swaps(x, 2, tile, 128, 4, 100000)

    def test_replicated_slots_remain_pinned(self):
        layout = np.array([0, 1, 2, 3, 0, 4])
        counts = np.tile([[200, 200, 200, 0, 0, 0], [0, 0, 0, 200, 200, 200]], (64, 1))
        pairs = plan_swaps(counts, 2, 16, 128, 4, 0, layout)
        self.assertTrue(pairs)
        self.assertFalse({0, 4}.intersection(sum(pairs, ())))
        rows = torch.from_numpy(layout[None].copy())
        padded = torch.full((1, 5, 6), -1)
        padded[..., 0] = torch.tensor([4, 1, 2, 3, 5])
        padded[0, 0, 1] = 0
        valid = (padded != -1).sum(-1)
        meta = ExpertLocationMetadata(
            rows, rows, padded, padded, valid, 2, padded[..., 0].clone()
        )
        gate = meta.mega_gate_maps("static")[0]
        meta.install_slot_swaps([0], {0: pairs})
        torch.testing.assert_close(gate[..., 0].long(), padded[..., 0])
        self.assertEqual(padded[0, 0].tolist(), [4, 0, -1, -1, -1, -1])
        self.assertEqual(rows[0, gate[0, :, 0].long()].tolist(), list(range(5)))

    def test_recent_hotspot(self):
        # The same marginal counts favor different swaps as the hot rank changes.
        steps = np.repeat(
            [[100, 100, 10, 10, 0, 0], [10, 10, 100, 100, 0, 0]], 64, axis=0
        )
        for counts, hot in ((steps, 1), (steps[::-1], 0)):
            pairs = plan_swaps(counts, 3, 16, 128, 1, 0, recent=True)
            self.assertEqual(len(pairs), 1)
            self.assertEqual({i // 2 for i in pairs[0]}, {hot, 2})
            padded = np.pad(counts, ((128, 0), (0, 0)))
            self.assertEqual(pairs, plan_swaps(padded, 3, 16, 128, 1, 0, recent=True))
            self.assertFalse(plan_swaps(counts, 3, 16, 128, 4, 100000, recent=True))

    def test_objective(self):
        x = np.random.default_rng(42).integers(0, 20, (128, 12))
        x[:, :4] += 100
        for tile in (0, 16):
            gram = load_gram(x, 3, tile)

            def score(perm, gram=gram):
                mat = np.eye(3)[perm // 4]
                return np.trace(mat.T @ gram @ mat) / 3 - 1

            choices = []
            for i in range(12):
                for j in range(i + 1, 12):
                    perm = np.arange(12)
                    perm[[i, j]] = perm[[j, i]]
                    choices.append(score(perm))
            pairs = plan_swaps(x, 3, tile, 128, 4, 0)
            perm = np.arange(12)
            self.assertGreater(len(pairs), 1)
            self.assertEqual(len(set(sum(pairs, ()))), 2 * len(pairs))
            for i, j in pairs:
                before = score(perm)
                perm[[i, j]] = perm[[j, i]]
                self.assertLess(score(perm), before)
                if (i, j) == pairs[0]:
                    self.assertAlmostEqual(score(perm), min(choices))

    def test_single_threshold_boundary(self):
        # Exact binary threshold boundary from vllm#73582:
        # x = (3, 3, 1, 1) -> normalized (0.75, 0.75, 0.25, 0.25) has Delta V = 0.25.
        # Floor = 2 / (E * sqrt(N)) = 0.5 / sqrt(N). At N=4 floor=0.25 (not >), at N=9 floor=0.167 (<).
        layout = np.arange(4, dtype=np.int64)
        c4 = np.tile([3, 3, 1, 1], (4, 1))
        self.assertIsNone(plan_placement(c4, 2, 0, layout))
        c9 = np.tile([3, 3, 1, 1], (9, 1))
        new_map = plan_placement(c9, 2, 0, layout)
        self.assertIsNotNone(new_map)
        self.assertEqual(sorted(new_map.tolist()), [0, 1, 2, 3])
        # Verify the heavy pair (0, 1) was split across the two ranks.
        self.assertEqual(
            len(
                {
                    int(np.where(new_map == 0)[0][0]) // 2,
                    int(np.where(new_map == 1)[0][0]) // 2,
                }
            ),
            2,
        )

    def test_plan_placement_pinned_replicas(self):
        layout = np.array([0, 1, 2, 3, 0, 4], dtype=np.int64)
        counts = np.tile([[200, 200, 200, 0, 0, 0], [0, 0, 0, 200, 200, 200]], (64, 1))
        new_map = plan_placement(counts, 2, 16, layout)
        self.assertIsNotNone(new_map)
        self.assertEqual(new_map[0], 0)
        self.assertEqual(new_map[4], 0)

    def test_packed_transfer_planner(self):
        # 3 ranks, capacity=2, 4 layers: layer 0 has a 3-cycle, layer 1 unchanged,
        # layers 2 & 3 each swap 1 slot per rank -> layers 0+2 pack into batch 0 (2/2),
        # layer 3 spills into batch 1.
        old_map = np.tile(np.arange(6, dtype=np.int64), (4, 1))
        new_map = old_map.copy()
        new_map[0] = [4, 1, 0, 3, 2, 5]  # 3-cycle: slots 0, 2, 4 move (1 per rank)
        new_map[2] = [0, 3, 2, 1, 4, 5]  # swap slot 1 <-> 3 (ranks 0 & 1: now 2/2)
        new_map[3] = [2, 1, 0, 3, 4, 5]  # swap slot 0 <-> 2 (would exceed rank 0 cap=2)
        for rank in range(3):
            batches = plan_all_packed_transfers(old_map, new_map, rank, 2)
            self.assertEqual(len(batches), 2)
            self.assertEqual(batches[0].layer_ids, [0, 2])
            self.assertEqual(batches[1].layer_ids, [3])

    def test_gpu_bmm_gram_parity(self):
        rng = np.random.default_rng(123)
        shard = torch.from_numpy(rng.integers(0, 64, size=(4, 64, 12), dtype=np.int32))
        for bm in (0, 16, 128):
            g_bmm, act_bmm = _shard_gram_gpu(shard, world=3, block_m=bm)
            for layer in range(4):
                g_cpu = load_gram(shard[layer].numpy(), 3, bm)
                np.testing.assert_allclose(
                    g_bmm[layer].numpy(), g_cpu, rtol=1e-5, atol=1e-5
                )
                self.assertEqual(
                    int(act_bmm[layer]),
                    int(np.count_nonzero(shard[layer].numpy().sum(axis=1))),
                )

    def test_load_time_dispersion(self):
        torch.manual_seed(0)
        base = torch.randn(8, 64)
        gates = [
            base.repeat_interleave(4, dim=0) + 0.1 * torch.randn(32, 64)
            for _ in range(4)
        ]
        biases = [torch.randn(32) * 0.05 for _ in range(4)]
        for mode in ("relu", "lolo_relu", "topk", "cov_topk", "local"):
            grams = compute_probe_grams(
                gates, torch.device("cpu"), mode=mode, top_k=4, biases=biases
            )
            preserve = mode == "cov_topk"
            perm = solve_layer_dispersion(
                grams[0].numpy(), ep_size=4, layer_id=0, preserve_variance=preserve
            )
            self.assertEqual(sorted(perm.tolist()), list(range(32)))
            g = _gram_to_correlation(grams[0].numpy(), normalize=not preserve)
            lin_home = np.arange(32) // 8
            lin_obj = g[lin_home[:, None] == lin_home[None, :]].sum()
            new_home = np.empty(32, dtype=int)
            new_home[perm] = np.arange(32) // 8
            new_obj = g[new_home[:, None] == new_home[None, :]].sum()
            self.assertLess(new_obj, lin_obj)

    def test_source_slots_with_pinned_replicas(self):
        old_map = np.array([[0, 1, 2, 3, 0, 4]], dtype=np.int64)
        new_map = np.array([[0, 3, 2, 1, 0, 4]], dtype=np.int64)
        dst = np.flatnonzero(old_map[0] != new_map[0])
        self.assertEqual(dst.tolist(), [1, 3])
        src = source_slots_for_dst(old_map[0], new_map[0], dst)
        self.assertEqual(src.tolist(), [3, 1])

        batches_r0 = plan_all_packed_transfers(old_map, new_map, rank=0, num_local=3)
        batches_r1 = plan_all_packed_transfers(old_map, new_map, rank=1, num_local=3)
        self.assertEqual(batches_r0[0].sends, [(0, 1, 1, 0)])
        self.assertEqual(batches_r1[0].sends, [(0, 0, 0, 0)])

        weights = {0: [torch.arange(3, dtype=torch.int32).unsqueeze(1)]}
        s_sizes, _, r_sizes, _ = _perm_transfer_layout(
            [0], old_map, new_map, weights, capacity=3, rank=0, world=2
        )
        self.assertEqual(s_sizes, [0, 16])
        self.assertEqual(r_sizes, [0, 16])
        self.assertEqual(
            _perm_layer_groups([0], old_map, new_map, world=2, capacity=3, chunk=2),
            [[0]],
        )

    def test_prepare_indices_isolated_per_batch(self):
        # Two consecutive batches with discontiguous local rows must not alias
        # the same pinned host indices buffer.
        old_map = np.tile(np.arange(6, dtype=np.int64), (2, 1))
        new_map = np.array(
            [
                [3, 1, 5, 0, 4, 2],  # rank 0 receives into rows [0, 2] (discontiguous)
                [4, 1, 3, 2, 0, 5],  # rank 0 receives into rows [0, 2] (discontiguous)
            ],
            dtype=np.int64,
        )
        batches = plan_all_packed_transfers(old_map, new_map, rank=0, num_local=3)
        self.assertEqual(len(batches), 2)
        weights = {
            0: [torch.zeros(3, 4, dtype=torch.int32)],
            1: [torch.zeros(3, 4, dtype=torch.int32)],
        }
        comm = SimpleNamespace(scatter=[None])
        batches[0].prepare_indices(weights, comm)
        snap0 = batches[0].indices.clone()
        batches[1].prepare_indices(weights, comm)
        self.assertIsNot(batches[0].indices, batches[1].indices)
        self.assertNotEqual(
            batches[0].indices.data_ptr(), batches[1].indices.data_ptr()
        )
        torch.testing.assert_close(batches[0].indices, snap0)

    def test_circular_buffer_sliding_window_permute(self):
        # Verify in-place permutation preserves exact logical history across
        # wrap-around and pinned replicas while leaving untouched layers intact.
        buf = _CircularBuffer(
            item_shape=(2, 6), buffer_size=4, dtype=torch.int32, device="cpu"
        )
        old_map = np.array([[0, 1, 2, 3, 0, 4], [5, 4, 3, 2, 1, 0]], dtype=np.int64)
        new_map = np.array([[0, 3, 2, 1, 0, 4], [5, 4, 3, 2, 1, 0]], dtype=np.int64)
        for step in range(5):  # wrap cursor once (cursor == 1)
            row0 = torch.tensor(
                [10 + step, 20 + step, 30 + step, 40 + step, 50 + step, 60 + step],
                dtype=torch.int32,
            )
            row1 = row0 + 100
            buf.append(torch.stack([row0, row1]))
        before = buf.snapshot_by_layer().clone()
        old_slots = _old_slots_for_layers([0], old_map, new_map)
        buf.permute_layers([0], old_slots)
        after = buf.snapshot_by_layer()
        # Layer 0 swapped slot 1 <-> 3; replicas (0, 4) and others stay put.
        expected_l0 = before[0][:, [0, 3, 2, 1, 4, 5]]
        torch.testing.assert_close(after[0], expected_l0)
        torch.testing.assert_close(after[1], before[1])

    def test_max_plan_layer_skips_pruned_tail(self):
        rows = torch.arange(4).repeat(2, 1)
        meta = SimpleNamespace(
            num_local_physical_experts=2,
            num_logical_experts=4,
            physical_to_logical_map_cpu=rows,
            physical_to_logical_map=rows,
            logical_to_rank_dispatch_physical_map=rows.clone(),
            ep_size=2,
        )
        weights = {
            0: [torch.ones(2, 3, dtype=torch.uint8)],
            1: [torch.ones(2, 3, dtype=torch.uint8)],
        }
        skewed = torch.tensor([[100, 100, 0, 0], [0, 0, 100, 100]], dtype=torch.int32)
        counts = skewed.repeat(16, 1).repeat(2, 1, 1)
        plan, _, _ = _plan(
            counts,
            None,
            0,
            2,
            0,
            32,
            0,
            meta,
            weights,
            False,
            None,
            0,
            max_plan_layer=1,
        )
        self.assertFalse(torch.equal(plan[0], rows[0].int()))
        torch.testing.assert_close(plan[1], rows[1].int())

    def test_inkling_tp_count_scale_and_block_m(self):
        model = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="inkling_mm_model"),
            hf_text_config=SimpleNamespace(num_hidden_layers=66),
        )
        moe = SimpleNamespace(
            moe_a2a_backend="none",
            ep_dispatch_algorithm="dynamic",
            expert_distribution_recorder_mode="stat",
            expert_distribution_recorder_buffer_size=256,
            elastic_ep_backend=None,
            eplb_algorithm="covariance",
            eplb_rebalance_num_iterations=64,
            eplb_rebalance_layers_per_chunk=None,
        )
        parallel = SimpleNamespace(
            nnodes=1,
            tp_size=8,
            attn_dp_size=1,
            attn_tp_size=8,
            moe_ep_size=8,
            moe_ep_rank=0,
        )
        role = SimpleNamespace(disaggregation_mode="null", enable_pd_role_switch=False)
        with (
            patch("sglang.srt.runtime_context.get_disagg", return_value=role),
            patch("sglang.srt.weight_cache.utils.assert_weight_cache_inactive"),
            patch.object(dist, "get_world_size", return_value=8),
            patch.object(dist, "get_rank", return_value=0),
            envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(False),
            envs.SGLANG_EPLB_COV_BLOCK_M.override(0),
        ):
            runtime = CovarianceRuntime.from_config(model, moe, parallel)
            self.addCleanup(runtime.worker.shutdown)
            self.assertEqual(runtime.block_m, 128)
            self.assertEqual(runtime.count_scale, 8)
            self.assertTrue(runtime.include_prefill)

    @unittest.skipUnless(dist.is_gloo_available(), "Gloo required")
    def test_three_ranks(self):
        for transfer in ("auto", "default", "batched", "peer"):
            with (
                self.subTest(transfer=transfer),
                tempfile.TemporaryDirectory() as directory,
            ):
                mp.spawn(
                    _worker,
                    args=((Path(directory) / "store").as_uri(), transfer),
                    nprocs=3,
                )


if __name__ == "__main__":
    unittest.main()
