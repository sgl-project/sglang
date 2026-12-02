"""Unit tests for expanded dense KdaDwdp projection binding (MLA, latent, gate)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from sglang.srt.layers.communication.kda_dwdp.manager import DwdpWeights, KdaDwdp
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _fake_linear(cls, shape, *, unquant: bool = True, output_sizes=None):
    obj = object.__new__(cls)
    nn.Module.__init__(obj)
    obj.weight = nn.Parameter(torch.empty(shape, dtype=torch.bfloat16))
    obj.quant_method = UnquantizedLinearMethod() if unquant else object()
    obj.tp_group = SimpleNamespace(rank_in_group=0, world_size=2)
    if cls is MergedColumnParallelLinear:
        obj.output_sizes = list(output_sizes)
        obj.output_partition_sizes = [s // 2 for s in output_sizes]
    elif cls is ColumnParallelLinear:
        obj.output_size_per_partition = shape[0]
    elif cls is RowParallelLinear:
        obj.input_size_per_partition = shape[1]
    return obj


class _FakeGate(nn.Module):
    def __init__(self, rows: int, cols: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((rows, cols), dtype=torch.bfloat16))


class _FakeStore:
    def __init__(
        self, *, unit_layers, slot_numel, num_slots, dtype, device, dummy_load
    ):
        self.unit_layers = list(unit_layers)
        self.slot_numel = slot_numel
        self.num_slots = num_slots
        self.dtype = dtype
        self.layouts = [None] * len(self.unit_layers)
        self.loaded = []

    def add_unit(self, u, layout):
        self.layouts[u] = layout

    def param_view(self, u, i):
        shape = self.layouts[u].specs[i].shape
        return torch.zeros(shape, dtype=self.dtype)

    def load(self, u, i, tensor, row_offset=0):
        self.loaded.append((u, i, tuple(tensor.shape), row_offset))


class TestKdaDwdpExtraProjections(CustomTestCase):
    def _make_family(
        self,
        *,
        group_size=4,
        layers=(3, 7),
        release_after_attn=False,
        num_model_layers=None,
    ):
        return DwdpWeights(
            "test",
            layers,
            group=None,
            group_rank=0,
            group_size=group_size,
            device=torch.device("cpu"),
            dummy_load=True,
            release_after_attn=release_after_attn,
            num_model_layers=num_model_layers,
        )

    def test_can_bind_proj_eligibility(self):
        fam = self._make_family(group_size=4)
        self.assertTrue(
            fam.can_bind_proj(_fake_linear(ColumnParallelLinear, (16, 8)), kind="col")
        )
        self.assertFalse(
            fam.can_bind_proj(
                _fake_linear(ColumnParallelLinear, (16, 8), unquant=False), kind="col"
            )
        )
        self.assertFalse(
            fam.can_bind_proj(_fake_linear(ColumnParallelLinear, (10, 8)), kind="col")
        )
        self.assertTrue(
            fam.can_bind_proj(
                _fake_linear(
                    MergedColumnParallelLinear, (16, 8), output_sizes=[16, 16]
                ),
                kind="col",
            )
        )
        self.assertTrue(
            fam.can_bind_proj(_fake_linear(RowParallelLinear, (8, 16)), kind="row")
        )
        self.assertTrue(
            fam.can_bind_proj(
                _fake_linear(ReplicatedLinear, (16, 8)), kind="replicated"
            )
        )
        self.assertTrue(fam.can_bind_proj(_FakeGate(16, 8), kind="replicated"))
        self.assertFalse(fam.can_bind_proj(_FakeGate(10, 8), kind="replicated"))
        self.assertFalse(fam.can_bind_proj(None, kind="col"))

    def test_bind_projs_mixed_and_1d_row_sharded_out_proj(self):
        fam = self._make_family(group_size=4, layers=(3,))
        g_proj = _fake_linear(ColumnParallelLinear, (16, 8))
        q_b_proj = _fake_linear(ColumnParallelLinear, (12, 4))
        o_proj = _fake_linear(RowParallelLinear, (8, 16))
        wq_b = _fake_linear(ReplicatedLinear, (8, 4))
        gate = _FakeGate(12, 8)
        owner = SimpleNamespace()

        with (
            patch(
                "sglang.srt.layers.communication.kda_dwdp.manager.ShardStore",
                _FakeStore,
            ),
            patch(
                "sglang.srt.layers.communication.kda_dwdp.manager.get_group_rank_size",
                return_value=(1, 2),
            ),
        ):
            fam.bind_projs(
                3,
                owner=owner,
                col_projs=(g_proj, q_b_proj),
                row_projs=(o_proj,),
                replicated_projs=(wq_b, gate),
            )

        self.assertTrue(fam.is_bound)
        layout = fam._store.layouts[0]
        # Every tensor (including o_proj, whose rows=8 divide group_size=4) is 1D row-sharded.
        self.assertEqual([s.row_blocks for s in layout.specs], [1, 1, 1, 1, 1])

        # Exercise each generated weight_loader.
        g_proj.weight.weight_loader(g_proj.weight, torch.zeros((32, 8)))
        q_b_proj.weight.weight_loader(q_b_proj.weight, torch.zeros((24, 4)))
        o_proj.weight.weight_loader(o_proj.weight, torch.zeros((8, 32)))
        wq_b.weight.weight_loader(wq_b.weight, torch.zeros((8, 4)))
        gate.weight.weight_loader(gate.weight, torch.zeros((12, 8)))

        self.assertEqual(
            fam._store.loaded,
            [
                (0, 0, (16, 8), 0),
                (0, 1, (12, 4), 0),
                (0, 2, (8, 16), 0),
                (0, 3, (8, 4), 0),
                (0, 4, (12, 8), 0),
            ],
        )

    def test_on_attn_end_releases_and_wraps_last_model_layer(self):
        # Odd count ending on the final model layer: on_layer_start cannot issue(0)
        # (slot collision), so on_attn_end releases and wraps with issue(0) once.
        fam_odd = self._make_family(
            group_size=4,
            layers=(3, 7, 11),
            release_after_attn=True,
            num_model_layers=12,
        )
        fam_odd._prefetch = MagicMock()
        fam_odd.on_layer_start(11)
        fam_odd._prefetch.wait.assert_called_once_with(2)
        fam_odd._prefetch.issue.assert_not_called()
        fam_odd.on_attn_end(11)
        fam_odd._prefetch.release.assert_called_once_with(2)
        fam_odd._prefetch.issue.assert_called_once_with(0)
        self.assertIsNone(fam_odd._running)

        # Even count ending on the final model layer: on_layer_start already issues(0),
        # so on_attn_end only releases (no duplicate issue(0)).
        fam_even = self._make_family(
            group_size=4,
            layers=(3, 7),
            release_after_attn=True,
            num_model_layers=8,
        )
        fam_even._prefetch = MagicMock()
        fam_even.on_layer_start(7)
        fam_even._prefetch.wait.assert_called_once_with(1)
        fam_even._prefetch.issue.assert_called_once_with(0)
        fam_even.on_attn_end(7)
        fam_even._prefetch.release.assert_called_once_with(1)
        fam_even._prefetch.issue.assert_called_once_with(0)
        self.assertIsNone(fam_even._running)

    def test_kda_dwdp_build_drops_unbound_families(self):
        fake_par = SimpleNamespace(
            tp_group=SimpleNamespace(ranks=[0, 1, 2, 3], rank_in_group=0),
            attn_tp_size=1,
        )
        with (
            patch(
                "sglang.srt.layers.communication.kda_dwdp.manager.get_parallel",
                return_value=fake_par,
            ),
            patch("torch.distributed.new_group", return_value=MagicMock()),
            patch("torch.cuda.current_device", return_value=0),
        ):
            mgr = KdaDwdp(
                group_size=4,
                kda_layers=[0, 1],
                shared_expert_layers=[1],
                mla_layers=[2],
                latent_layers=[1],
                num_model_layers=3,
                dummy_load=True,
            )

        # Pretend only kda & mla were bound; shared & latent stayed unbound.
        mgr.kda._store = MagicMock()
        mgr.mla._store = MagicMock()
        mgr.kda.build = MagicMock()
        mgr.mla.build = MagicMock()
        mgr.build()
        self.assertEqual(mgr._families, [mgr.kda, mgr.mla])
        mgr.kda.build.assert_called_once()
        mgr.mla.build.assert_called_once()


if __name__ == "__main__":
    import unittest

    unittest.main()
