import unittest
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.distributed.vpp_layout import VPPLayout
from sglang.srt.layers.layer_boundary import append_stages, declare_attn, declare_ffn
from sglang.srt.layers.offloader import BaseOffloader
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.layers.utils.layer_list import (
    make_layers,
    make_pp_layers,
    make_vpp_layers,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

NUM_LAYERS = 6


def _layer(idx, prefix):
    return nn.Linear(1, 1)


def _stage():
    """Build the layers here; return the stage range and the indices built."""
    layers, start, end = make_pp_layers(NUM_LAYERS, _layer, prefix="model.layers")
    built = [
        i for i, layer in enumerate(layers) if not isinstance(layer, PPMissingLayer)
    ]
    return (start, end), built


class TestMakePPLayers(CustomTestCase):
    def test_each_stage_builds_its_own_slice(self):
        for pp_rank, stage in ((0, (0, 3)), (1, (3, 6))):
            with (
                self.subTest(pp_rank=pp_rank),
                published_topology(pp_size=2, ranks=dict(world_rank=pp_rank)),
            ):
                self.assertEqual(_stage(), (stage, list(range(*stage))))

    def test_a_single_stage_scope_builds_every_layer(self):
        # A draft is built with its pipeline narrowed to one stage.
        with published_topology(pp_size=2, ranks=dict(world_rank=1)):
            with get_parallel().override(pp_size=1, pp_rank=0):
                stage, built = _stage()
        self.assertEqual(stage, (0, NUM_LAYERS))
        self.assertEqual(built, list(range(NUM_LAYERS)))


def _declared_stages(idx):
    return (declare_attn(), declare_ffn())


class _DeclaredLayer(nn.Module):
    def __init__(self, idx, prefix):
        super().__init__()
        self.prefix = prefix
        self.weight = nn.Parameter(torch.tensor([float(idx)]))
        self.attention, self.ffn = append_stages(
            (declare_attn(), nn.Identity()), (declare_ffn(), nn.Identity())
        )


class TestMakeVPPLayers(CustomTestCase):
    def test_global_parameter_names_and_stage_boundaries_match_separate_pp_stages(self):
        """Two local chunks must not bind directly across the chunk on another rank."""
        layout = VPPLayout(8, 2, partition=(1, 2, 2, 3))
        with published_topology(pp_size=2):
            for rank in range(2):
                layers = make_vpp_layers(
                    layout,
                    rank,
                    _DeclaredLayer,
                    prefix="model.layers",
                    stage_facts=_declared_stages,
                )
                expected_ids = layout.layer_ids_for_rank(rank)
                self.assertEqual(
                    [
                        i
                        for i, layer in enumerate(layers)
                        if not isinstance(layer, PPMissingLayer)
                    ],
                    list(expected_ids),
                )
                self.assertEqual(
                    set(layers.state_dict()), {f"{i}.weight" for i in expected_ids}
                )
                for stage in layout.stages_for_rank(rank):
                    with patch(
                        "sglang.srt.distributed.get_pp_indices",
                        return_value=(stage.start_layer, stage.end_layer),
                    ):
                        reference, _, _ = make_layers(
                            8,
                            _DeclaredLayer,
                            pp_rank=0,
                            pp_size=4,
                            prefix="model.layers",
                            stage_facts=_declared_stages,
                        )
                    for idx in stage.layer_ids:
                        self.assertEqual(layers[idx].prefix, f"model.layers.{idx}")
                        for name in ("attention", "ffn"):
                            actual = getattr(layers[idx], name).plan
                            expected = getattr(reference[idx], name).plan
                            self.assertEqual(actual.enters_stack, expected.enters_stack)
                            self.assertEqual(actual.terminal, expected.terminal)
                            self.assertEqual(actual.edges, expected.edges)

    def test_offloader_failure_closes_the_suspended_stage_stack(self):
        """A partial wrapping failure must not leak the active stack into later builds."""

        class FailingOffloader(BaseOffloader):
            def wrap_modules(self, modules, **kwargs):
                next(modules)
                raise RuntimeError("wrap failed")

        layout = VPPLayout(8, 2)
        from sglang.srt.layers.layer_boundary import factories

        with published_topology(pp_size=2):
            with (
                patch(
                    "sglang.srt.layers.offloader.get_offloader",
                    return_value=FailingOffloader(),
                ),
                self.assertRaisesRegex(RuntimeError, "wrap failed"),
            ):
                make_vpp_layers(layout, 0, _DeclaredLayer, stage_facts=_declared_stages)
            self.assertIsNone(factories._stack)
            rebuilt = make_vpp_layers(
                layout, 0, _DeclaredLayer, stage_facts=_declared_stages
            )
            self.assertEqual(
                set(rebuilt.state_dict()),
                {"0.weight", "1.weight", "4.weight", "5.weight"},
            )


if __name__ == "__main__":
    unittest.main()
