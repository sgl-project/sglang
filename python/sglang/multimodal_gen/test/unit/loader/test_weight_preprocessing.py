# SPDX-License-Identifier: Apache-2.0

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from sglang.multimodal_gen.runtime.loader.weight_preprocessing import (
    rehearse_preprocessing,
)

LAYERS = 40


def _merge_and_rename(weights):
    first = {}
    for name, tensor in weights:
        layer = name.split(".")[0]
        if name.endswith(".unused"):
            continue
        if name.endswith(".a"):
            first[layer] = tensor
        elif name.endswith(".b"):
            yield f"{layer}.ab", torch.cat((first.pop(layer), tensor))
        else:
            yield name.replace("weight", "proj.weight"), tensor
    yield "created", torch.arange(4)
    yield "last", tensor + 1


class TestWeightPreprocessing(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = str(Path(folder.name) / "model.safetensors")
        save_file(
            {
                f"{layer:02}.{kind}": torch.full((256,), layer + index / 4)
                for layer in range(LAYERS)
                for index, kind in enumerate(("a", "b", "unused", "weight"))
            },
            self.file,
        )

    def _rehearse(self, preprocess):
        return rehearse_preprocessing(preprocess, [self.file], lambda name: True)

    def test_performing_what_was_rehearsed_changes_no_weight(self):
        rehearsal = self._rehearse(_merge_and_rename)
        *layers, last = [f"{layer:02}" for layer in range(LAYERS)]
        self.assertEqual(
            rehearsal.passed_on, {f"{x}.weight": f"{x}.proj.weight" for x in layers}
        )
        self.assertEqual(
            rehearsal.changed,
            {f"{x}.{kind}" for x in (*layers, last) for kind in "ab"}
            | {f"{last}.weight"},
        )
        # All results, the pair of the last layer, and the weight passed on before it.
        self.assertEqual(rehearsal.peak_bytes, (2 * LAYERS + 2 + 1) * 1024)
        self.assertEqual(rehearsal.freed_bytes, -(1024 + 32))

        weights = load_file(self.file)
        reads = []

        def read(key_filter):
            reads.append([name for name in sorted(weights) if key_filter(name)])
            return ((name, weights[name]) for name in reads[-1])

        loaded = dict(rehearsal.perform(_merge_and_rename, read))
        self.assertEqual(
            reads, [sorted(rehearsal.changed), sorted(rehearsal.passed_on)]
        )
        expected = dict(_merge_and_rename(sorted(weights.items())))
        self.assertEqual(loaded.keys(), expected.keys())
        for name, tensor in expected.items():
            torch.testing.assert_close(loaded[name], tensor, rtol=0, atol=0, msg=name)

    def test_no_rehearsal_when_shapes_do_not_tell_the_result(self):
        for preprocess in (
            lambda weights: (x for x in weights if x[1].max() > 1),
            lambda weights: ((n, torch.zeros(4, device=t.device)) for n, t in weights),
        ):
            self.assertIsNone(self._rehearse(preprocess))


if __name__ == "__main__":
    unittest.main()
