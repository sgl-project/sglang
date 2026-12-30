"""Unit tests for balanced_packing — no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest

import torch

from sglang.srt.eplb.eplb_algorithms import EplbAlgorithm, rebalance_experts
from sglang.srt.eplb.eplb_algorithms.deepseek import balanced_packing
from sglang.test.test_utils import CustomTestCase


class TestBalancedPacking(CustomTestCase):
    """Tests for balanced_packing(weight, num_packs).

    Invariants:
    - Output shapes match input: both [X, n].
    - pack_index values are in [0, num_packs).
    - Each pack receives exactly n // num_packs items per layer.
    - rank_in_pack values are in [0, groups_per_pack).
    - Each (pack, rank) slot is used exactly once per layer.
    - Packs are as weight-balanced as possible (greedy optimality).
    """

    # ------------------------------------------------------------------ helpers

    def _check_shapes(self, weight, pack_index, rank_in_pack):
        self.assertEqual(pack_index.shape, weight.shape)
        self.assertEqual(rank_in_pack.shape, weight.shape)

    def _check_pack_index_range(self, pack_index, num_packs):
        self.assertTrue(torch.all(pack_index >= 0))
        self.assertTrue(torch.all(pack_index < num_packs))

    def _check_items_per_pack(self, pack_index, num_packs, groups_per_pack):
        """Every pack must hold exactly groups_per_pack items in every layer."""
        for layer in range(pack_index.shape[0]):
            counts = torch.bincount(pack_index[layer], minlength=num_packs)
            self.assertTrue(
                torch.all(counts == groups_per_pack),
                f"layer {layer}: pack counts {counts.tolist()} != {groups_per_pack}",
            )

    def _check_rank_in_pack_range(self, rank_in_pack, groups_per_pack):
        self.assertTrue(torch.all(rank_in_pack >= 0))
        self.assertTrue(torch.all(rank_in_pack < groups_per_pack))

    def _check_unique_slots(self, pack_index, rank_in_pack, num_packs, groups_per_pack):
        """Each (pack, rank) slot is occupied exactly once per layer."""
        num_layers = pack_index.shape[0]
        for layer in range(num_layers):
            slots = set(zip(pack_index[layer].tolist(), rank_in_pack[layer].tolist()))
            self.assertEqual(len(slots), num_packs * groups_per_pack)

    # ------------------------------------------------------------------ tests

    def test_unique_pack_rank_slots(self):
        """Each (pack, rank) slot is used exactly once per layer."""
        weight = torch.rand(3, 8)
        num_packs = 4
        pack_index, rank_in_pack = balanced_packing(weight, num_packs=num_packs)
        self._check_unique_slots(pack_index, rank_in_pack, num_packs, groups_per_pack=2)

    def test_balance_property(self):
        """Heavier items are spread across packs to minimize max pack weight."""
        # Weights: [9, 1, 1, 1] with 2 packs → optimal: {9,1} and {1,1}, not {9,1,1} and {1}
        weight = torch.tensor([[9.0, 1.0, 1.0, 1.0]])
        pack_index, _ = balanced_packing(weight, num_packs=2)
        pack_weights = torch.zeros(2)
        for i, p in enumerate(pack_index[0].tolist()):
            pack_weights[p] += weight[0, i]
        # Max pack weight should be 10 (9+1), not 11 (9+1+1)
        self.assertEqual(pack_weights.max().item(), 10.0)

    def test_matches_reference_greedy(self):
        """Identical to the per-layer Python greedy, ties and integer weights included."""
        gen = torch.Generator().manual_seed(0)
        cases = [
            torch.rand(7, 24, generator=gen),
            torch.randint(0, 4, (5, 32), generator=gen).float(),  # many ties
            torch.zeros(3, 16),
            torch.randint(0, 10_000, (4, 48), generator=gen),  # int64 token counts
            torch.rand(40, 416, generator=gen) * 1000,  # 40 layers x 416 experts
        ]
        for weight in cases:
            for num_packs in (2, 4, 8):
                if weight.shape[1] % num_packs:
                    continue
                with self.subTest(shape=tuple(weight.shape), num_packs=num_packs):
                    expected = _reference_balanced_packing(weight, num_packs)
                    actual = balanced_packing(weight, num_packs)
                    self.assertTrue(torch.equal(actual[0], expected[0]))
                    self.assertTrue(torch.equal(actual[1], expected[1]))


class TestLocalityPacking(CustomTestCase):
    def test_three_rank_cycle_keeps_all_weights_local(self):
        # With one expert per rank, restoring the whole cycle preserves the
        # peak load. Locking both slots after the first swap leaves two moves.
        previous = torch.tensor([[1, 2, 0]])
        layout, _, _ = rebalance_experts(
            torch.tensor([[[12, 8, 4]]]),
            num_physical_experts=3,
            num_local_physical_experts=1,
            num_groups=None,
            num_nodes=1,
            algorithm=EplbAlgorithm.deepseek_locality,
            previous_layout=previous,
        )
        self.assertTrue(torch.equal(layout, previous))

    def test_retiring_replica_can_keep_the_surviving_copy_local(self):
        # The flat proposal [0, 1, 2, 0] moves experts 1 and 2 off their
        # owners. They can swap without touching either new copy of 0.
        layout, _, _ = rebalance_experts(
            torch.tensor([[[10, 6, 4]]]),
            num_physical_experts=4,
            num_local_physical_experts=1,
            num_groups=None,
            num_nodes=1,
            algorithm=EplbAlgorithm.deepseek_locality,
            previous_layout=torch.tensor([[1, 2, 1, 0]]),
        )
        self.assertEqual(layout.tolist(), [[0, 2, 1, 0]])

    def test_retiring_copy_can_avoid_a_remote_import(self):
        # Keeping 5 on the second node would import 3 into its old slot
        # on the first. They have equal load and can both stay local.
        layout, _, _ = rebalance_experts(
            torch.tensor([[[3, 13, 14, 2, 9, 2]]]),
            num_physical_experts=8,
            num_local_physical_experts=2,
            num_groups=None,
            num_nodes=2,
            algorithm=EplbAlgorithm.deepseek_locality,
            previous_layout=torch.tensor([[2, 0, 1, 5, 4, 5, 3, 3]]),
        )
        self.assertIn(5, layout[0, :4].tolist())
        self.assertIn(3, layout[0, 4:].tolist())

    def test_node_exchanges_use_available_headroom(self):
        """Allow reciprocal pairs to return home even when a single swap would overload a rank."""
        for nodes, weights in (
            (2, [5, 4, 8, 1]),
            (2, [8, 10, 21, 19, 29, 13, 7, 1]),
            (4, [4, 10, 11, 5, 17, 2, 6, 7]),
        ):
            with self.subTest(nodes=nodes, weights=weights):
                n = len(weights)
                previous = torch.arange(n).view(1, n)
                layout, _, _ = rebalance_experts(
                    torch.tensor([[weights]]),
                    num_physical_experts=n,
                    num_local_physical_experts=2,
                    num_groups=None,
                    num_nodes=nodes,
                    algorithm=EplbAlgorithm.deepseek_locality,
                    previous_layout=previous,
                )
                per_node = n // nodes
                self.assertTrue(torch.equal(layout // per_node, previous // per_node))

    def test_node_exchanges_respect_flat_peak(self):
        gen = torch.Generator().manual_seed(42)
        counts = torch.randint(0, 8, (1, 8, 64), generator=gen)
        previous = torch.arange(72).remainder(64).repeat(8, 1)

        def plan(nodes, previous_layout=previous):
            layout, _, copies = rebalance_experts(
                counts,
                num_physical_experts=72,
                num_local_physical_experts=9,
                num_groups=None,
                num_nodes=nodes,
                algorithm=EplbAlgorithm.deepseek_locality,
                previous_layout=previous_layout,
            )
            loads = (counts[0].double() / copies).gather(1, layout)
            return layout, loads.view(8, 8, 9).sum(-1)

        def imports(layout, nodes):
            old = previous.view(8, nodes, -1).unsqueeze(-2)
            return (layout.view(8, nodes, -1, 1) != old).all(-1).sum(-1)

        before, _ = plan(1)
        _, flat = plan(2, previous_layout=None)
        peak = flat.amax(-1)
        for nodes in (2, 4):
            with self.subTest(nodes=nodes):
                after, loads = plan(nodes)
                self.assertTrue(torch.all(loads <= peak[:, None] + 1e-10))
                old_cross, new_cross = imports(before, nodes), imports(after, nodes)
                self.assertTrue(torch.all(new_cross <= old_cross))
                self.assertLess(new_cross.sum(), old_cross.sum())

    def test_node_moves_reach_the_per_load_lower_bound(self):
        """Each node needs to import only the deficit at each load for singletons."""
        counts = torch.randint(
            0, 8, (1, 8, 64), generator=torch.Generator().manual_seed(42)
        )
        previous = torch.arange(64).repeat(8, 1)
        layout, _, _ = rebalance_experts(
            counts,
            num_physical_experts=64,
            num_local_physical_experts=8,
            num_groups=None,
            num_nodes=4,
            algorithm=EplbAlgorithm.deepseek_locality,
            previous_layout=previous,
        )

        def histogram(mapping):
            loads = counts[0].gather(1, mapping).view(8, 4, 16)
            return torch.nn.functional.one_hot(loads, num_classes=8).sum(dim=2)

        deficit = (histogram(layout) - histogram(previous)).clamp_min(0).sum(-1)
        imported = (layout // 16 != previous // 16).view(8, 4, 16).sum(-1)
        self.assertTrue(torch.equal(imported, deficit))

    def test_migration_savings_preserve_peak_and_replica_indices(self):
        """The inverse must cover every slot exactly once after rank and slot swaps."""
        gen = torch.Generator().manual_seed(17)
        for width in (32, 40):
            with self.subTest(width=width):
                counts = torch.randint(0, 32, (1, 6, 32), generator=gen)
                previous = torch.arange(width).remainder(32).repeat(6, 1)
                args = (counts, width, width // 4, None, 1)
                base, _, copies = rebalance_experts(*args, EplbAlgorithm.deepseek)
                layout, inverse, new_copies = rebalance_experts(
                    *args, EplbAlgorithm.deepseek_locality, previous_layout=previous
                )
                # A layer's exchanges must not depend on its neighbors.
                first, _, _ = rebalance_experts(
                    counts[:, :1],
                    *args[1:],
                    EplbAlgorithm.deepseek_locality,
                    previous_layout=previous[:1],
                )
                self.assertTrue(torch.equal(layout[:1], first))
                self.assertTrue(torch.equal(new_copies, copies))
                replicated = (copies > 1).gather(1, base)
                self.assertTrue(torch.equal(layout[replicated], base[replicated]))
                layer, expert, replica = (inverse >= 0).nonzero(as_tuple=True)
                slots = inverse[layer, expert, replica]
                self.assertTrue(torch.equal(layout[layer, slots], expert))
                self.assertTrue(
                    torch.equal(
                        (layer * width + slots).sort().values,
                        torch.arange(layout.numel()),
                    )
                )

                def metrics(mapping):
                    loads = (counts[0].double() / copies).gather(1, mapping)
                    peak = loads.view(6, 4, -1).sum(-1).amax(-1)
                    old = previous.view(6, 4, -1)
                    remote = (mapping.view(6, 4, -1, 1) != old.unsqueeze(-2)).all(-1)
                    return peak, remote.sum()

                old_peak, old_remote = metrics(base)
                new_peak, new_remote = metrics(layout)
                self.assertTrue(torch.all(new_peak <= old_peak + 1e-10))
                self.assertLess(new_remote, old_remote)


def _reference_balanced_packing(weight, num_packs):
    """The original per-layer Python greedy."""
    num_layers, num_groups = weight.shape
    groups_per_pack = num_groups // num_packs
    indices_list = weight.float().sort(-1, descending=True).indices.tolist()
    weight_list = weight.tolist()
    pack_index_list = [[-1] * num_groups for _ in range(num_layers)]
    rank_in_pack_list = [[-1] * num_groups for _ in range(num_layers)]
    for i in range(num_layers):
        pack_weights = [0] * num_packs
        pack_items = [0] * num_packs
        for group in indices_list[i]:
            pack = min(
                (j for j in range(num_packs) if pack_items[j] < groups_per_pack),
                key=pack_weights.__getitem__,
            )
            pack_index_list[i][group] = pack
            rank_in_pack_list[i][group] = pack_items[pack]
            pack_weights[pack] += weight_list[i][group]
            pack_items[pack] += 1
    return (
        torch.tensor(pack_index_list, dtype=torch.int64),
        torch.tensor(rank_in_pack_list, dtype=torch.int64),
    )


if __name__ == "__main__":
    unittest.main()
