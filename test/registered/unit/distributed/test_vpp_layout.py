"""Layer partition coverage and immutable rank ownership, without an accelerator."""

import unittest
from dataclasses import FrozenInstanceError

from sglang.srt.distributed.vpp_layout import VPPLayout
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestVPPLayout(CustomTestCase):
    def test_interleaved_ownership_covers_every_layer_once(self):
        """Stage order and rank order differ but neither may lose or duplicate layers."""
        for layers, ranks, virtual, partition in (
            (40, 2, 2, (10, 10, 9, 11)),
            (11, 2, 2, None),
            (17, 3, 2, None),
            (8, 2, 1, None),
        ):
            with self.subTest(layers=layers, ranks=ranks, virtual=virtual):
                layout = VPPLayout(layers, ranks, virtual, partition)
                self.assertEqual(
                    [i for stage in layout.stages for i in stage.layer_ids],
                    list(range(layers)),
                )
                owners = [layout.layer_ids_for_rank(rank) for rank in range(ranks)]
                self.assertEqual(
                    sorted(i for ids in owners for i in ids), list(range(layers))
                )
                for rank in range(ranks):
                    self.assertEqual(
                        tuple(s.stage_id for s in layout.stages_for_rank(rank)),
                        tuple(range(rank, layout.logical_size, ranks)),
                    )
                    self.assertEqual(len(owners[rank]), len(set(owners[rank])))
                if partition is None:
                    self.assertEqual(tuple(sorted(layout.partition)), layout.partition)
                    self.assertLessEqual(
                        max(layout.partition) - min(layout.partition), 1
                    )
        layout = VPPLayout(40, 2, partition=(10, 10, 9, 11))
        self.assertEqual(
            layout.layer_ids_for_rank(0), tuple(range(10)) + tuple(range(20, 29))
        )
        self.assertEqual(
            layout.layer_ids_for_rank(1), tuple(range(10, 20)) + tuple(range(29, 40))
        )

    def test_invalid_layouts_and_indices_fail_before_construction(self):
        for kwargs in (
            dict(num_hidden_layers=True, physical_size=2),
            dict(num_hidden_layers=3, physical_size=2),
            dict(num_hidden_layers=8, physical_size=0),
            dict(num_hidden_layers=8, physical_size=2, virtual_stages=1.5),
            dict(num_hidden_layers=8, physical_size=2, partition=(2, 6)),
            dict(num_hidden_layers=8, physical_size=2, partition=(0, 2, 3, 3)),
            dict(num_hidden_layers=8, physical_size=2, partition=(True, 2, 2, 3)),
            dict(num_hidden_layers=8, physical_size=2, partition=(1, 2, 2, 2)),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                VPPLayout(**kwargs)
        layout = VPPLayout(8, 2)
        for index in (-1, True, 1.5, 4):
            with self.subTest(index=index), self.assertRaises(ValueError):
                layout.stage(index)
        for rank in (-1, True, 1.5, 2):
            with self.subTest(rank=rank), self.assertRaises(ValueError):
                layout.layer_ids_for_rank(rank)

    def test_partition_input_cannot_change_cached_ownership(self):
        partition = [1, 2, 2, 3]
        layout = VPPLayout(8, 2, partition=partition)
        before = layout.layer_ids_for_rank(0)
        partition[0] = 8
        self.assertEqual(layout.partition, (1, 2, 2, 3))
        self.assertEqual(layout.layer_ids_for_rank(0), before)
        with self.assertRaises(FrozenInstanceError):
            layout.stages[0].end_layer = 8


if __name__ == "__main__":
    unittest.main()
