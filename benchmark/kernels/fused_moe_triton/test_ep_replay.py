# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from ep_replay import EPReplay, load_samples


class TestEPReplay(unittest.TestCase):
    def test_contiguous_placement(self):
        """Each routed expert belongs to one rank and shared slots exist on all ranks."""
        for ep in (1, 2, 8):
            ids = torch.arange(-1, 288 + 2, dtype=torch.int32)
            for rank in range(ep):
                local = 288 // ep
                mapping = torch.full((290,), -1, dtype=ids.dtype)
                mapping[rank * local : (rank + 1) * local] = torch.arange(
                    local, dtype=ids.dtype
                )
                mapping[-2:] = torch.arange(local, local + 2, dtype=ids.dtype)
                expected = torch.where(ids < 0, -1, mapping[ids.clamp_min(0)])
                self.assertTrue(
                    torch.equal(EPReplay(rank, ep, local, 2).map_ids(ids), expected)
                )

    def test_no_local_routes(self):
        ids = torch.tensor([[0, 2, 3, -1], [36, 37, 38, 39]])
        self.assertTrue(EPReplay(2, 8, 36).map_ids(ids).eq(-1).all())

    def test_invalid_inputs(self):
        for rank in [-1, 8]:
            with self.assertRaises(ValueError):
                EPReplay(rank, 8, 36)
        for ids in [torch.tensor([288]), torch.tensor([-2]), torch.tensor([1.5])]:
            with self.assertRaises(ValueError):
                EPReplay(1, 8, 36).map_ids(ids)

    def test_capture_file_selection(self):
        replay = EPReplay(4, 8, 36)
        with TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                load_samples(folder, 1, 2, "cpu", replay)
            for index, layer, x in [(1, 1, 144), (0, 10, 150), (0, 2, 145)]:
                torch.save(
                    torch.tensor([[x, 9], [-1, 2]]),
                    Path(folder) / f"topk_ids_layer{layer}_idx{index}.pt",
                )
            samples = load_samples(folder, 1, 2, "cpu", replay, num_samples=3)
            self.assertEqual(
                [s.tolist() for s in samples], [[[1, -1]], [[6, -1]], [[0, -1]]]
            )
            self.assertTrue(all(s.dtype == torch.int32 for s in samples))
            for rows, width in [(1, 3), (3, 2), (1, 1)]:
                with self.assertRaises(ValueError):
                    load_samples(folder, rows, width, "cpu", replay)

    def test_short_capture_and_limit(self):
        """Replay a short capture in order for the entire benchmark, then stop."""
        with TemporaryDirectory() as folder:

            def write(idx):
                path = Path(folder) / f"topk_ids_layer{3 + idx % 42}_idx{idx // 42}.pt"
                torch.save(torch.tensor([[idx, 1]], dtype=torch.int64), path)

            for i in range(84):
                write(i)
            # Two snapshots from 42 layers. The folded mode accepts extra columns.
            ids = load_samples(folder, 1, 1, "cpu")
            self.assertEqual([t.item() for t in ids], list(range(84)) + list(range(16)))
            local = load_samples(folder, 1, 2, "cpu", EPReplay(1, 8, 36))
            self.assertEqual(len(local), 100)
            self.assertIs(local[84], local[0])
            self.assertIs(local[99], local[15])
            self.assertEqual(local[44].tolist(), [[8, -1]])
            for i in range(84, 105):
                write(i)
            ids = load_samples(folder, 1, 1, "cpu")
            self.assertEqual([t.item() for t in ids], list(range(100)))

    def test_malformed_capture(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "topk_ids_layer3_idx0.pt"
            for invalid in (torch.zeros((2, 2)), torch.arange(4), {"ids": [123]}):
                torch.save(invalid, path)
                for replay in (None, EPReplay(4, 8, 36)):
                    with self.assertRaisesRegex(ValueError, path.name):
                        load_samples(folder, 1, 2, "cpu", replay)


if __name__ == "__main__":
    unittest.main()
