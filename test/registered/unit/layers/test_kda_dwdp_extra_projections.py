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
from sglang.srt.models.kimi_k3 import (
    KimiK3LinearModel,
    KimiK3MLAAttention,
    KimiK3MoE,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _fake_linear(
    cls,
    shape,
    *,
    unquant: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    output_sizes=None,
):
    obj = object.__new__(cls)
    nn.Module.__init__(obj)
    obj.weight = nn.Parameter(torch.empty(shape, dtype=dtype))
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
    def __init__(self, rows: int, cols: int, *, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((rows, cols), dtype=dtype))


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
        self.assertFalse(
            fam.can_bind_proj(
                _fake_linear(ColumnParallelLinear, (16, 8), dtype=torch.float32),
                kind="col",
                dtype=torch.bfloat16,
            )
        )
        self.assertTrue(
            fam.can_bind_proj(
                _fake_linear(
                    MergedColumnParallelLinear, (16, 8), output_sizes=[16, 16]
                ),
                kind="col",
            )
        )
        # Unequal merged blocks are rejected because UnitLayout assumes equal row blocks.
        self.assertFalse(
            fam.can_bind_proj(
                _fake_linear(MergedColumnParallelLinear, (16, 8), output_sizes=[24, 8]),
                kind="col",
            )
        )
        self.assertTrue(
            fam.can_bind_proj(_fake_linear(RowParallelLinear, (8, 16)), kind="row")
        )
        self.assertTrue(
            fam.can_bind_proj(_fake_linear(RowParallelLinear, (6, 16)), kind="row")
        )
        self.assertFalse(
            fam.can_bind_proj(_fake_linear(RowParallelLinear, (6, 10)), kind="row")
        )
        self.assertTrue(
            fam.can_bind_proj(
                _fake_linear(ReplicatedLinear, (16, 8)), kind="replicated"
            )
        )
        self.assertTrue(fam.can_bind_proj(_FakeGate(16, 8), kind="replicated"))
        self.assertFalse(
            fam.can_bind_proj(
                _FakeGate(16, 8, dtype=torch.float32),
                kind="replicated",
                dtype=torch.bfloat16,
            )
        )
        self.assertFalse(fam.can_bind_proj(_FakeGate(10, 8), kind="replicated"))
        self.assertFalse(fam.can_bind_proj(None, kind="col"))
        with self.assertRaises(ValueError):
            fam.can_bind_proj(_FakeGate(16, 8), kind="unknown")

    def test_bind_projs_mixed_merged_and_row_fallback(self):
        fam = self._make_family(group_size=4, layers=(3,))
        merged = _fake_linear(
            MergedColumnParallelLinear, (16, 8), output_sizes=[16, 16]
        )
        q_b_proj = _fake_linear(ColumnParallelLinear, (12, 4))
        o_proj_1d = _fake_linear(RowParallelLinear, (8, 16))
        o_proj_2d = _fake_linear(RowParallelLinear, (6, 16))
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
                col_projs=(merged, q_b_proj),
                row_projs=(o_proj_1d, o_proj_2d),
                replicated_projs=(wq_b, gate),
            )

        self.assertTrue(fam.is_bound)
        layout = fam._store.layouts[0]
        # merged=2 blocks, q_b=1, o_proj_1d (rows=8 % 4 == 0)=1, o_proj_2d (rows=6)=0, wq_b=1, gate=1.
        self.assertEqual([s.row_blocks for s in layout.specs], [2, 1, 1, 0, 1, 1])

        merged.weight.weight_loader(merged.weight, torch.zeros((16, 8)), 0)
        merged.weight.weight_loader(merged.weight, torch.zeros((16, 8)), 1)
        q_b_proj.weight.weight_loader(q_b_proj.weight, torch.zeros((24, 4)))
        o_proj_1d.weight.weight_loader(o_proj_1d.weight, torch.zeros((8, 32)))
        o_proj_2d.weight.weight_loader(o_proj_2d.weight, torch.zeros((6, 32)))
        wq_b.weight.weight_loader(wq_b.weight, torch.zeros((8, 4)))
        gate.weight.weight_loader(gate.weight, torch.zeros((12, 8)))

        self.assertEqual(
            fam._store.loaded,
            [
                (0, 0, (8, 8), 0),
                (0, 0, (8, 8), 8),
                (0, 1, (12, 4), 0),
                (0, 2, (8, 16), 0),
                (0, 3, (6, 16), 0),
                (0, 4, (8, 4), 0),
                (0, 5, (12, 8), 0),
            ],
        )

        # Quantized or unequal merged projections raise ValueError.
        fam_err = self._make_family(group_size=4, layers=(3,))
        with self.assertRaises(ValueError):
            fam_err.bind_projs(
                3,
                owner=owner,
                col_projs=(_fake_linear(ColumnParallelLinear, (16, 8), unquant=False),),
            )
        with self.assertRaises(ValueError):
            fam_err.bind_projs(
                3,
                owner=owner,
                col_projs=(
                    _fake_linear(
                        MergedColumnParallelLinear, (16, 8), output_sizes=[24, 8]
                    ),
                ),
            )

    def test_on_attn_end_releases_only_attention_families(self):
        attn_fam = self._make_family(
            group_size=4,
            layers=(3, 7),
            release_after_attn=True,
        )
        attn_fam._prefetch = MagicMock()
        attn_fam.on_layer_start(7)
        attn_fam._prefetch.wait.assert_called_once_with(1)
        attn_fam._prefetch.issue.assert_called_once_with(0)

        attn_fam.on_attn_end(7)
        attn_fam._prefetch.release.assert_called_once_with(1)
        # No extra issue() on on_attn_end (avoids synchronous stall at wait_issued).
        attn_fam._prefetch.issue.assert_called_once_with(0)
        self.assertIsNone(attn_fam._running)

        moe_fam = self._make_family(
            group_size=4,
            layers=(3, 7),
            release_after_attn=False,
        )
        moe_fam._prefetch = MagicMock()
        moe_fam.on_layer_start(7)
        moe_fam.on_attn_end(7)
        moe_fam._prefetch.release.assert_not_called()
        self.assertEqual(moe_fam._running, 1)

    def test_kda_dwdp_build_drops_unbound_families_and_updates_hooks(self):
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
                shared_expert_layers=[1, 2],
                mla_layers=[2],
                latent_layers=[1, 2],
                dummy_load=True,
            )

        # Pretend only kda was bound; shared, latent, and mla stayed unbound.
        call_order = []
        mgr.kda._store = MagicMock()
        mgr.kda.build = MagicMock(side_effect=lambda: call_order.append("build"))
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "torch.cuda.empty_cache",
                side_effect=lambda: call_order.append("empty_cache"),
            ),
        ):
            mgr.build()
        self.assertEqual(mgr._families, [mgr.kda])
        self.assertEqual(call_order, ["empty_cache", "build"])
        # Layer 2 still needs the post-last-kda wrap hook, whereas a dropped family
        # (e.g. if kda were also unbound) would clear hooks completely.
        self.assertTrue(mgr.needs_layer_hook(0))
        self.assertTrue(mgr.needs_layer_hook(2))

        mgr._families = []
        self.assertFalse(mgr.needs_layer_hook(0))
        self.assertFalse(mgr.needs_layer_hook(2))

    def test_kimi_k3_bind_extra_dwdp_projections_guards(self):
        def _make_moe(*, gate_dtype=torch.bfloat16):
            moe = object.__new__(KimiK3MoE)
            nn.Module.__init__(moe)
            moe.use_latent_moe = True
            moe._latent_dwdp = False
            moe._front_w = None
            moe.routed_expert_down_proj = _fake_linear(ReplicatedLinear, (16, 8))
            moe.routed_expert_up_proj = _fake_linear(ReplicatedLinear, (8, 16))
            moe.gate = _FakeGate(16, 8, dtype=gate_dtype)
            return moe

        def _make_mla(*, wq_b_dtype=torch.bfloat16):
            attn = object.__new__(KimiK3MLAAttention)
            nn.Module.__init__(attn)
            attn.use_output_gate = True
            attn.g_proj = _fake_linear(ColumnParallelLinear, (16, 8))
            attn.q_b_proj = _fake_linear(ColumnParallelLinear, (12, 8))
            attn.o_proj = _fake_linear(RowParallelLinear, (8, 16))
            attn.indexer = SimpleNamespace(
                wq_b=_fake_linear(ReplicatedLinear, (8, 8), dtype=wq_b_dtype)
            )
            return attn

        latent_fam = self._make_family(group_size=4, layers=(1, 2))
        mla_fam = self._make_family(group_size=4, layers=(2,), release_after_attn=True)
        model = object.__new__(KimiK3LinearModel)
        model.start_layer = 0
        model.end_layer = 3
        model.kda_dwdp = SimpleNamespace(latent=latent_fam, mla=mla_fam)
        # Layer 1-2 have float32 router gate (router_fp32=True); layer 2 has float32 wq_b.
        moe1 = _make_moe(gate_dtype=torch.float32)
        moe2 = _make_moe(gate_dtype=torch.float32)
        mla2 = _make_mla(wq_b_dtype=torch.float32)
        model.layers = [
            SimpleNamespace(self_attn=object(), mlp=object()),
            SimpleNamespace(self_attn=object(), mlp=moe1),
            SimpleNamespace(self_attn=mla2, mlp=moe2),
        ]
        config = SimpleNamespace(q_lora_rank=1536)
        fake_par = SimpleNamespace(dcp_enabled=True, dcp_replicate_q_proj=True)

        with (
            patch(
                "sglang.srt.models.kimi_k3.get_parallel",
                return_value=fake_par,
            ),
            patch(
                "sglang.srt.layers.communication.kda_dwdp.manager.ShardStore",
                _FakeStore,
            ),
            patch(
                "sglang.srt.layers.communication.kda_dwdp.manager.get_group_rank_size",
                return_value=(0, 2),
            ),
        ):
            KimiK3LinearModel._bind_extra_dwdp_projections(model, config)

        # Latent bound down+up (2 specs) and skipped float32 gate without crashing.
        self.assertTrue(latent_fam.is_bound)
        self.assertEqual(len(latent_fam._store.layouts[0].specs), 2)
        self.assertEqual(len(latent_fam._store.layouts[1].specs), 2)
        self.assertTrue(moe1._latent_dwdp)
        self.assertTrue(moe2._latent_dwdp)
        # _merge_front_weights must no-op when _latent_dwdp is active.
        moe1._merge_front_weights()
        self.assertIsNone(moe1._front_w)

        # MLA bound g_proj + o_proj (2 specs), skipped q_b_proj (dcp_replicate_q_proj)
        # and skipped float32 indexer.wq_b (dtype mismatch).
        self.assertTrue(mla_fam.is_bound)
        self.assertEqual(len(mla_fam._store.layouts[0].specs), 2)


if __name__ == "__main__":
    import unittest

    unittest.main()
