"""Verify the GLM LoopLM weight remap against a real checkpoint index.

The expanded-slot remap is only correct if every tensor in the checkpoint
lands on exactly one target or draft parameter name, and if the slots that
receive nothing are exactly the later-cycle aliases (which share the cycle-0
storage). This reads only ``model.safetensors.index.json`` and ``config.json``
-- no weights, no GPU -- so it is cheap to run against a local checkpoint.

Run:
    GLM_LOOP_CKPT=/path/to/GLM-5-checkpoint \
        python test/manual/models/test_glm_loop_checkpoint_map.py
"""

import json
import os
import re
import sys
import unittest
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../python"))

CKPT = os.environ.get("GLM_LOOP_CKPT", "")
LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")


def _read_json(name):
    with open(os.path.join(CKPT, name)) as handle:
        return json.load(handle)


@unittest.skipUnless(
    bool(CKPT) and os.path.isfile(os.path.join(CKPT, "model.safetensors.index.json")),
    "set GLM_LOOP_CKPT to a local GLM LoopLM checkpoint directory",
)
class TestGlmLoopCheckpointMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.configs.glm_loop import GlmLoopConfig, resolve_glm_loop_layout
        from sglang.srt.models.glm_loop import (
            iter_glm_loop_nextn_weights,
            iter_glm_loop_weights,
        )

        cls.config = GlmLoopConfig(**_read_json("config.json"))
        cls.layout = resolve_glm_loop_layout(cls.config)
        index = _read_json("model.safetensors.index.json")
        cls.names = sorted(index["weight_map"])
        pairs = [(name, None) for name in cls.names]
        cls.target = [name for name, _ in iter_glm_loop_weights(pairs, cls.layout)]
        cls.draft = [name for name, _ in iter_glm_loop_nextn_weights(pairs, cls.layout)]

    def test_every_tensor_lands_exactly_once(self):
        self.assertEqual(len(self.target) + len(self.draft), len(self.names))
        self.assertEqual(
            [name for name, count in Counter(self.target).items() if count > 1], []
        )
        self.assertEqual(
            [name for name, count in Counter(self.draft).items() if count > 1], []
        )

    def test_unfilled_slots_are_exactly_the_aliases(self):
        slots = {
            int(LAYER_RE.match(name).group(1))
            for name in self.target
            if LAYER_RE.match(name)
        }
        missing = set(range(self.layout.effective_layers)) - slots
        self.assertEqual(missing, {dst for dst, _ in self.layout.alias_pairs})

    def test_a_coda_slot_carries_a_whole_layer(self):
        """The coda shift must not drop or duplicate a parameter."""

        def suffixes(slot):
            prefix = f"model.layers.{slot}."
            return {
                name[len(prefix) :] for name in self.target if name.startswith(prefix)
            }

        cycle0 = suffixes(self.layout.first_cycle_start)
        coda = suffixes(self.layout.first_coda_slot)
        self.assertTrue(cycle0)
        self.assertEqual(cycle0, coda)

    def test_damp_gates_cover_every_cycle(self):
        from sglang.srt.models.glm_loop import glm_loop_damp_gate_cycles

        self.assertEqual(
            glm_loop_damp_gate_cycles(self.target),
            set(range(self.layout.cycles)),
        )

    def test_draft_holds_only_the_mtp_layer(self):
        prefix = f"model.layers.{self.layout.effective_layers}."
        self.assertTrue(self.draft)
        for name in self.draft:
            self.assertTrue(name.startswith(prefix), name)

    def test_quantization_exclusions_name_built_modules(self):
        """An exclusion must address an effective slot or the vision tower;
        a leftover checkpoint prefix would silently quantize the layer."""
        excluded = self.config.quantization_config["modules_to_not_convert"]
        for name in excluded:
            self.assertFalse(name.startswith("model.language_model."), name)
            self.assertFalse(name.startswith("model.visual."), name)
            match = LAYER_RE.match(name + ".")
            if match is not None:
                slot = int(match.group(1))
                self.assertLessEqual(slot, self.layout.effective_layers, name)


if __name__ == "__main__":
    unittest.main()
