# SPDX-License-Identifier: Apache-2.0
"""What a weight layout refuses, on modules small enough to read.

The layouts of real models are compared with ``load_weights`` in ``unit/models``.
"""

import itertools
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.model_loader.weight_layout import (
    ByDtype,
    Concat,
    Experts,
    Hook,
    Init,
    LoadPlan,
    ModelLayout,
    Shards,
    get_weight_layout,
)
from sglang.srt.model_loader.weight_layout import plan as plan_module
from sglang.srt.model_loader.weight_layout import (
    weight_hook,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@weight_hook("test.negate@1")
def _negate(weight):
    return -weight


class _Model(nn.Module):
    # "norm" has the same name in the checkpoint.
    weight_layout = ModelLayout(
        when={"model_type": "tiny"},
        weights={
            "embed": "tok",
            "layers.{layer}": "blocks.{layer}",
            "layers.{layer}.weight": Concat(
                "blocks.{layer}.top", "blocks.{layer}.bottom"
            ),
            "layers.{layer}.bias": Hook("test.negate@1", "blocks.{layer}.bias"),
        },
    )

    def __init__(self, model_type="tiny"):
        super().__init__()
        self.config = SimpleNamespace(model_type=model_type)
        self.embed = nn.Embedding(4, 2)
        self.layers = nn.ModuleList(nn.Linear(2, 2) for _ in range(2))
        self.norm = nn.RMSNorm(2)
        # A parameter's own loader may write in place, and would repeat a single value.
        self.norm.weight.weight_loader = lambda param, loaded: param.copy_(loaded)
        self.head = nn.Linear(2, 4, bias=False)
        self.head.weight = self.embed.weight


def _checkpoint(offset=0.0):
    weights = {
        "tok.weight": torch.arange(8.0).reshape(4, 2) + offset,
        "norm.weight": torch.tensor([1.0, 2.0]) + offset,
    }
    for i in range(2):
        weights[f"blocks.{i}.top"] = torch.full((1, 2), 10.0 + i + offset)
        weights[f"blocks.{i}.bottom"] = torch.full((1, 2), 20.0 + i + offset)
        weights[f"blocks.{i}.bias"] = torch.full((2,), 30.0 + i + offset)
    return weights


def _plan(model, checkpoint, weights=None):
    declared = get_weight_layout(model)
    layout = ModelLayout(
        weights={**declared.weights, **(weights or {})},
    )
    headers = {name: tensor.to("meta") for name, tensor in checkpoint.items()}
    return LoadPlan(model=model, layout=layout, checkpoint=headers)


class TestWeightLayout(CustomTestCase):
    def test_refuses_what_does_not_fit(self):
        """Each of these would otherwise load wrong or leave a parameter unset."""
        cases = (
            # A changed entry, a changed tensor (None removes it), and the reason.
            ({}, {"blocks.1.top": None}, "layers.1.weight: .* no blocks.1.top"),
            ({}, {"blocks.1.new": torch.ones(1)}, "blocks.1.new: nothing reads it"),
            ({}, {"tok.weight": torch.ones(4, 3)}, r"\(4, 3\) does not match \(4, 2\)"),
            ({}, {"blocks.0.top": torch.ones(2, 2)}, r"\(3, 2\) does not match"),
            ({}, {"norm.weight": torch.ones(1)}, r"\(1,\) does not match \(2,\)"),
            (
                {},
                {"tok.weight": torch.ones(4, 2, dtype=torch.int8)},
                "torch.int8 cannot be stored as torch.float32",
            ),
            (
                {"layers.{layer}.bias": "blocks.{layer}.bias"},
                {"blocks.0.bias": None},
                "layers.0.bias: the checkpoint has no blocks.0.bias",
            ),
            # The head is tied to the embedding, so its own copy has no reader.
            ({}, {"head.weight": torch.ones(4, 2)}, "head.weight: nothing reads it"),
            (
                {"layers.{same}": "blocks.{same}"},
                {},
                r"layers.0: layers.\{layer\} and layers.\{same\} both fit",
            ),
            (
                {"norm.weight": ByDtype(fp8="norm.weight", bf16="norm.weight")},
                {},
                "norm.weight: the model built it as torch.float32, and ByDtype has no",
            ),
            # A hook makes one parameter, and this key names a module.
            (
                {"embed": Hook("test.negate@1", "tok")},
                {},
                "embed.weight: Hook.* fills one parameter, so its key must name one",
            ),
        )
        for weights, tensors, reason in cases:
            with self.subTest(reason=reason):
                checkpoint = {**_checkpoint(), **tensors}
                checkpoint = {k: v for k, v in checkpoint.items() if v is not None}
                with self.assertRaisesRegex(ValueError, reason):
                    _plan(_Model(), checkpoint, weights)

    def test_the_longest_key_decides_and_names_change_the_rest(self):
        def load_shard(param, loaded, shard):
            param.data.chunk(2)[shard].copy_(loaded)

        class Fused(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace()
                self.layers = nn.ModuleList(
                    nn.ModuleDict({"fused": nn.Linear(2, 4), "odd": nn.Linear(2, 2)})
                    for _ in range(2)
                )
                for layer in self.layers:
                    for param in layer["fused"].parameters():
                        param.weight_loader = load_shard

        layout = ModelLayout(
            names={
                "fused": Shards({0: "a", 1: "b"}),
                "bias": "offset",
                "odd": "never.used",
            },
            weights={
                "layers.{layer}": "blocks.{layer}",
                "layers.{layer}.odd": "blocks.{layer}.even",
                # A number is more specific than {layer}, and a key is taken as written.
                "layers.1.odd": "last",
                "layers.1.odd.bias": "last.bias",
            },
        )
        # Where each parameter comes from. A fused one has two pieces.
        expected = {
            f"layers.{i}.fused.{leaf}": [f"blocks.{i}.{p}.{stored}" for p in "ab"]
            for i in range(2)
            for leaf, stored in (("weight", "weight"), ("bias", "offset"))
        }
        expected |= {
            "layers.0.odd.weight": ["blocks.0.even.weight"],
            "layers.0.odd.bias": ["blocks.0.even.offset"],
            "layers.1.odd.weight": ["last.weight"],
            "layers.1.odd.bias": ["last.bias"],
        }
        checkpoint = {
            name: torch.full((2, 2) if name.endswith("weight") else (2,), float(i))
            for i, name in enumerate(itertools.chain(*expected.values()))
        }
        model = Fused()
        headers = {name: tensor.to("meta") for name, tensor in checkpoint.items()}
        plan = LoadPlan(model=model, layout=layout, checkpoint=headers)
        plan.load(checkpoint.items())
        for path, names in expected.items():
            pieces = torch.cat([checkpoint[name] for name in names])
            self.assertTrue(torch.equal(model.get_parameter(path), pieces), path)

    def test_a_tied_parameter_uses_the_name_that_the_checkpoint_has(self):
        """The case that the model did not build plays no part in the choice."""
        weights = {
            "embed.weight": "absent",
            "head.weight": ByDtype(fp32="tok.weight", bf16="other"),
        }
        self.assertIn(
            "embed.weight <- tied to head.weight",
            _plan(_Model(), _checkpoint(), weights).describe(),
        )

    def test_skips_what_another_pipeline_stage_loads(self):
        """Neither the norm nor the names inside a layer have an entry to say so."""
        model = _Model()
        model.norm = PPMissingLayer()
        model.layers[0] = PPMissingLayer()
        plan = _plan(model, _checkpoint())
        self.assertEqual(
            sorted(plan.reads),
            ["blocks.1.bias", "blocks.1.bottom", "blocks.1.top", "tok.weight"],
        )

    def test_a_plan_loads_again_and_takes_each_tensor_once(self):
        model = _Model()
        plan = _plan(model, _checkpoint())
        for offset in (0.0, 100.0):
            # A piece can arrive before the rest of its parameter.
            plan.load(reversed(_checkpoint(offset).items()))
            torch.testing.assert_close(
                model.layers[1].weight,
                torch.tensor([[11.0] * 2, [21.0] * 2]) + offset,
            )
            torch.testing.assert_close(
                model.layers[1].bias, -torch.full((2,), 31.0 + offset)
            )
            torch.testing.assert_close(
                model.norm.weight, torch.tensor([1.0, 2.0]) + offset
            )
        weights = _checkpoint()
        with self.assertRaisesRegex(RuntimeError, "tok.weight arrived twice"):
            plan.load([*weights.items(), ("tok.weight", weights["tok.weight"])])
        del weights["blocks.1.bottom"]
        with self.assertRaisesRegex(RuntimeError, "blocks.1.bottom"):
            plan.load(weights.items())

    def test_the_reader_waits_for_steps_that_hold_tensors(self):
        model = _Model()
        started, go_on, taken = threading.Event(), threading.Event(), []

        def store_slowly(param, loaded):
            started.set()
            go_on.wait()
            param.copy_(loaded)

        def read():
            weights = _checkpoint()
            for name in sorted(weights, key="norm.weight".__ne__):
                taken.append(name)
                yield name, weights[name]

        model.norm.weight.weight_loader = store_slowly
        plan = _plan(model, _checkpoint())
        with patch.object(plan_module, "_MAX_UNFINISHED", 1):
            loading = threading.Thread(target=plan.load, args=(read(),))
            loading.start()
            try:
                self.assertTrue(started.wait(timeout=10))
                loading.join(timeout=0.2)
                self.assertLess(len(taken), len(_checkpoint()))
            finally:
                go_on.set()
                loading.join()
        torch.testing.assert_close(model.norm.weight, torch.tensor([1.0, 2.0]))

    def test_applies_only_to_its_own_class_and_config(self):
        class Subclass(_Model):
            """Its checkpoint may differ from the parent's."""

        self.assertIsNone(get_weight_layout(Subclass()))
        self.assertIsNone(get_weight_layout(_Model(model_type="other")))
        # A dict asks for values inside a config attribute, which can be a dict itself.
        inside = ModelLayout(when={"quantization": {"method": "fp8"}})
        for quantization, applies in (
            ({"method": "fp8", "block": 32}, True),
            (SimpleNamespace(method="fp8"), True),
            ({"method": "fp4"}, False),
            (None, False),
        ):
            config = SimpleNamespace(quantization=quantization)
            self.assertEqual(inside.applies_to(config), applies, quantization)

    def test_a_malformed_layout_fails_where_it_is_written(self):
        for weights, reason in (
            ({"a": {"b": "c"}}, "a: .* is not a source"),
            ({"a": "b", "a?": "c"}, "a is listed twice"),
            ({"a?.b": "c"}, "is not a module or parameter"),
            ({"a": "b "}, "is not a checkpoint name"),
            ({"a": "b.{layer}"}, "uses .*layer.*, but its key does not"),
            ({"a.{n}.b.{n}": "c"}, "has a placeholder twice"),
            (
                {"a": Experts("e.{layer}.{expert}", w1="x", w2="y")},
                "uses .'layer'., but its key does not",
            ),
        ):
            with self.subTest(reason), self.assertRaisesRegex(Exception, reason):
                ModelLayout(weights=weights)
        for build, reason in (
            (lambda: Concat("a"), "at least 2 names"),
            (lambda: ByDtype(fp8="a"), "at least 2 dtypes"),
            (lambda: ByDtype(fp8="a", fp9="a"), "not .'fp9'"),
            (lambda: Init(""), "needs a reason"),
            (lambda: Experts("e.{layer}", w1="x", w2="y"), "needs an {expert}"),
            (lambda: Experts("e.{expert}", w1="w 1", w2="w2"), "'w 1' is not a check"),
            (lambda: ModelLayout(names={"a.b": "c"}), "not one part of a path"),
            (lambda: weight_hook("test.negate@1")(_negate), "already registered"),
        ):
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                build()

    def test_describes_where_each_parameter_comes_from(self):
        checkpoint = _checkpoint()
        del checkpoint["norm.weight"]
        plan = _plan(_Model(), checkpoint, {"norm": Init("a reason"), "nrom": "x"})
        self.assertEqual(
            sorted(plan.describe().splitlines()),
            [
                "embed.weight <- tok.weight",
                "head.weight <- tied to embed.weight",
                "layers.{0-1}.bias <- test.negate@1(blocks.{0-1}.bias)  (x2)",
                "layers.{0-1}.weight <- "
                "Concat(blocks.{0-1}.top, blocks.{0-1}.bottom)  (x2)",
                "norm.weight <- Init(a reason)",
                "nrom: matches nothing in this build",
            ],
        )


if __name__ == "__main__":
    unittest.main()
