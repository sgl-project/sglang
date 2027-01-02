"""Host-side decisions of ``SGLANG_MINIMAX_M3_LOW_BATCH_FRONT``: which layers
get a fused attention front, which batches it takes, and that every batch it
declines reaches the stock boundary with nothing launched."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.layer_boundary import Layout
from sglang.srt.layers.layer_boundary.fusions import custom_all_reduce_fusion as custom
from sglang.srt.layers.layer_boundary.fusions.moe_finalize import MoeDeferredFinalize
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import minimax_m3
from sglang.srt.models.minimax_common.nvidia.low_batch_front import layer as front
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HIDDEN, TOP_K = front.HIDDEN, 4


def _rope(dtype=torch.float32):
    return SimpleNamespace(
        is_neox_style=True, rotary_dim=64, cos_sin_cache=torch.zeros(8, 64, dtype=dtype)
    )


def _attn(num_heads=16, **over):
    attrs = dict(
        is_sparse_attention_layer=True,
        _fused_qkv_index=object(),
        _fp8_q_epilogue_ok=True,
        disable_index_value=True,
        head_dim=128,
        idx_head_dim=128,
        num_kv_heads=1,
        num_heads=num_heads,
        num_idx_heads=1,
        rotary_emb=_rope(),
        attn=SimpleNamespace(layer_id=7),
        _mark_sparse_kv_cached_by_fusion=Mock(),
    )
    attrs.update(over)
    return SimpleNamespace(**attrs)


def _layer(layer_id=7, **attn):
    fusion = custom.CustomAllReduceFusion(hidden_size=HIDDEN, defers_finalize=True)
    return SimpleNamespace(
        layer_id=layer_id,
        self_attn=_attn(**attn),
        use_gemma_norm=True,
        attn_boundary=SimpleNamespace(fusions=fusion),
    )


def _moe_layer():
    return SimpleNamespace(
        is_layer_sparse=True, mlp=SimpleNamespace(supports_deferred_finalize=True)
    )


def _handoff(rows=8, **over):
    fields = dict(
        routed_output=torch.zeros(rows * TOP_K, HIDDEN, dtype=torch.bfloat16),
        expert_weights=torch.ones(rows, TOP_K),
        permuted_indices=torch.arange(rows * TOP_K, dtype=torch.int32).view(
            rows, TOP_K
        ),
        gated_shared_output=torch.zeros(rows, HIDDEN, dtype=torch.bfloat16),
        m=rows,
        finish=Mock(),
    )
    fields.update(over)
    return MoeDeferredFinalize(**fields)


def _batch(rows=8, **over):
    fields = dict(
        positions=torch.arange(rows, dtype=torch.int64),
        out_cache_loc=torch.arange(rows, dtype=torch.int64),
        forward_mode=ForwardMode.DECODE,
    )
    fields.update(over)
    return SimpleNamespace(**fields)


class TestLayerSelection(CustomTestCase):
    def test_switch_is_off_by_default(self):
        self.assertFalse(envs.SGLANG_MINIMAX_M3_LOW_BATCH_FRONT.get())
        self.assertFalse(envs.SGLANG_MINIMAX_M3_LOW_BATCH_FRONT_COMPARE.get())
        self.assertFalse(front.enabled())
        with patch.object(front, "_candidates") as candidates:
            front.build_fronts(SimpleNamespace(layers=[]))
        candidates.assert_not_called()
        self.assertIsNone(front._fronts)

    def test_tp4_sparse_layer_after_a_moe_layer_fits(self):
        self.assertIsNone(front._unsupported_reason(_moe_layer(), _layer()))

    def test_other_layers_keep_the_stock_front(self):
        dense_prev = SimpleNamespace(is_layer_sparse=False, mlp=SimpleNamespace())
        no_defer = SimpleNamespace(
            is_layer_sparse=True, mlp=SimpleNamespace(supports_deferred_finalize=False)
        )
        refused = (
            (_moe_layer(), _layer(is_sparse_attention_layer=False)),
            (dense_prev, _layer()),
            (no_defer, _layer()),
            (_moe_layer(), _layer(_fused_qkv_index=None)),
            (_moe_layer(), _layer(_fp8_q_epilogue_ok=False)),
            (_moe_layer(), _layer(disable_index_value=False)),
            (_moe_layer(), _layer(num_kv_heads=4, num_heads=64)),
            (_moe_layer(), _layer(rotary_emb=_rope(torch.bfloat16))),
        )
        for prev, layer in refused:
            self.assertIsInstance(front._unsupported_reason(prev, layer), str)

    def test_layer_without_the_push_plane_fusion_is_refused(self):
        layer = _layer()
        layer.attn_boundary = SimpleNamespace(fusions=None)
        self.assertEqual(
            front._unsupported_reason(_moe_layer(), layer),
            "no push-plane boundary fusion",
        )

    def test_tp8_rank_is_refused_before_any_kernel_is_built(self):
        # 8 query heads: 12 head clusters, fewer than the 16 rows of a bucket.
        reason = front._unsupported_reason(_moe_layer(), _layer(num_heads=8))
        self.assertIn("12 head clusters", reason)

    def test_declined_layers_are_logged_once_per_reason(self):
        layers = [_moe_layer()] + [_layer(i, num_heads=8) for i in range(1, 5)]
        for layer in layers[1:]:
            layer.is_layer_sparse, layer.mlp = True, _moe_layer().mlp
        with self.assertLogs(front.logger, "INFO") as logs:
            self.assertEqual(front._candidates(SimpleNamespace(layers=layers)), [])
        self.assertEqual(len(logs.records), 1)
        self.assertIn("4 sparse layers (first: layer 1)", logs.output[0])


class TestBuild(CustomTestCase):
    def _build(self, layers, build_layer, world=4):
        from sglang.srt import runtime_context
        from sglang.srt.models.minimax_common.nvidia.low_batch_front import (
            _arch,
            _comm,
            _exchange,
        )
        from sglang.srt.models.minimax_common.nvidia.low_batch_front import (
            front as stage,
        )

        group = SimpleNamespace(
            world_size=world, rank_in_group=0, cpu_group=None, device_group=None
        )
        parallel = SimpleNamespace(tp_group=group, tp_size=world, attn_tp_size=world)
        transport = SimpleNamespace(kind="symm_mem")
        with (
            envs.SGLANG_MINIMAX_M3_LOW_BATCH_FRONT.override(True),
            patch.object(runtime_context, "get_parallel", lambda: parallel),
            patch.object(torch.distributed, "all_reduce", lambda *a, **k: None),
            patch.object(_arch, "device_spec"),
            patch.object(stage, "_ext"),
            patch.object(_comm, "make_transport", return_value=transport),
            patch.object(_exchange, "push_workspace"),
            patch.object(front, "_candidates", return_value=layers),
            patch.object(front, "_build_layer", side_effect=build_layer),
            patch.object(front, "_fronts", None),
        ):
            front.build_fronts(SimpleNamespace(layers=layers))
            return front._fronts

    def test_front_is_installed_on_the_layers_that_built(self):
        layers = [_layer(i) for i in (1, 2, 3)]

        def build_layer(layer, transport):
            if layer.layer_id == 2:
                raise ValueError("does not build")
            return f"front of layer {layer.layer_id}"

        with self.assertLogs(front.logger, "INFO") as logs:
            fronts = self._build(layers, build_layer)
        self.assertIn("built for 2 sparse layers", logs.output[-1])
        self.assertEqual(set(fronts.layers), {id(layers[0]), id(layers[2])})
        for layer, installed in zip(layers, (True, False, True)):
            hook = layer.attn_boundary.fusions.attn_front
            self.assertEqual(hook is not None, installed)
        hook = layers[0].attn_boundary.fusions.attn_front
        self.assertIs(hook.func, front.try_run)
        self.assertEqual(hook.args, (layers[0],))

    def test_nothing_is_installed_when_no_layer_builds(self):
        layers = [_layer(1)]

        def build_layer(layer, transport):
            raise ValueError("does not build")

        with self.assertLogs(front.logger, "WARNING"):
            self.assertIsNone(self._build(layers, build_layer))
        self.assertIsNone(layers[0].attn_boundary.fusions.attn_front)

    def test_single_rank_is_refused(self):
        layers = [_layer(1)]
        with self.assertLogs(front.logger, "WARNING"):
            self.assertIsNone(self._build(layers, Mock(), world=1))
        self.assertIsNone(layers[0].attn_boundary.fusions.attn_front)


class _Stage:
    def __init__(self):
        self.calls = []

    def __call__(self, rows, **kwargs):
        self.calls.append((rows, kwargs))


class TestTryRun(CustomTestCase):
    def setUp(self):
        self.layer = _layer()
        self.stages = {8: _Stage(), 16: _Stage()}
        layer_front = front._LayerFront(
            stages=self.stages,
            weights={
                name: name
                for name in (
                    "qkv",
                    "qkv_sf",
                    "input_norm",
                    "q_norm",
                    "k_norm",
                    "iq_norm",
                    "ik_norm",
                )
            },
            q_fp8=torch.zeros(16, 16 * 128, dtype=torch.float8_e4m3fn),
            index_q=torch.zeros(16, 128, dtype=torch.float8_e4m3fn),
        )
        fronts = front.FusedFronts({id(self.layer): layer_front}, transport=None)
        patches = (
            patch.object(front, "_fronts", fronts),
            patch.object(front, "_declined", set()),
            patch.object(front, "_announced", False),
            patch.object(front, "sparse_kv_pool", return_value=object()),
            patch.object(front, "_pool_views", return_value=("kv", "ik")),
        )
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _residual(self, rows=8, dtype=torch.bfloat16):
        return torch.zeros(rows, HIDDEN, dtype=dtype)

    def _launched(self):
        return sum(len(stage.calls) for stage in self.stages.values())

    def test_takes_a_low_batch_decode_step(self):
        with self.assertLogs(front.logger, "INFO") as logs:
            out, residual = front.try_run(
                self.layer, _handoff(), self._residual(), _batch()
            )
            front.try_run(self.layer, _handoff(), self._residual(), _batch())
        announced = [line for line in logs.output if "one launch" in line]
        self.assertEqual(len(announced), 1)
        self.assertTrue(out.is_low_batch_front_output)
        self.assertEqual(tuple(out.shape), (8, 16 * 128))
        self.assertEqual(tuple(out.index_q_fp8.shape), (8, 128))
        self.assertEqual(tuple(residual.shape), (8, HIDDEN))
        rows, kwargs = self.stages[8].calls[0]
        self.assertEqual(rows, 8)
        self.assertEqual(kwargs["kv_cache"], "kv")
        self.assertEqual(kwargs["finalize"].topk, TOP_K)
        self.assertIs(kwargs["cos_sin"], self.layer.self_attn.rotary_emb.cos_sin_cache)
        self.layer.self_attn._mark_sparse_kv_cached_by_fusion.assert_called()

    def test_row_bucket(self):
        front.try_run(self.layer, _handoff(9), self._residual(9), _batch(9))
        self.assertEqual(len(self.stages[16].calls), 1)
        self.assertEqual(len(self.stages[8].calls), 0)

    def test_rope_table_is_read_at_call_time(self):
        # Reserving positions for long sequences after the build reallocates it.
        grown = torch.zeros(16, 64)
        self.layer.self_attn.rotary_emb.cos_sin_cache = grown
        front.try_run(self.layer, _handoff(), self._residual(), _batch())
        self.assertIs(self.stages[8].calls[0][1]["cos_sin"], grown)

    def test_declined_batches_launch_nothing(self):
        other = _layer(8)
        declined = (
            (other, _handoff(), self._residual(), _batch()),
            (self.layer, torch.zeros(8, HIDDEN), self._residual(), _batch()),
            (self.layer, _handoff(17), self._residual(17), _batch(17)),
            (self.layer, _handoff(), self._residual(dtype=torch.float32), _batch()),
            (self.layer, _handoff(), None, _batch()),
            (self.layer, _handoff(), self._residual(), _batch(4)),
            (self.layer, _handoff(), self._residual(), _batch(out_cache_loc=None)),
            (
                self.layer,
                _handoff(),
                self._residual(),
                _batch(positions=torch.arange(8, dtype=torch.int32)),
            ),
            (
                self.layer,
                _handoff(permuted_indices=torch.zeros(8, TOP_K, dtype=torch.int64)),
                self._residual(),
                _batch(),
            ),
            (
                self.layer,
                _handoff(expert_weights=torch.ones(8, 9)),
                self._residual(),
                _batch(),
            ),
        )
        for layer, owed, residual, batch in declined:
            self.assertIsNone(front.try_run(layer, owed, residual, batch))
        self.assertEqual(self._launched(), 0)
        self.layer.self_attn._mark_sparse_kv_cached_by_fusion.assert_not_called()

    def test_declines_without_the_nvfp4_pool_or_its_layout(self):
        with patch.object(front, "sparse_kv_pool", return_value=None):
            self.assertIsNone(
                front.try_run(self.layer, _handoff(), self._residual(), _batch())
            )
        with patch.object(front, "_pool_views", return_value=None):
            self.assertIsNone(
                front.try_run(self.layer, _handoff(), self._residual(), _batch())
            )
        self.assertEqual(self._launched(), 0)

    def test_not_built_declines(self):
        with patch.object(front, "_fronts", None):
            self.assertIsNone(
                front.try_run(self.layer, _handoff(), self._residual(), _batch())
            )


class TestBoundaryHook(CustomTestCase):
    def setUp(self):
        from sglang.srt import batch_invariant_ops
        from sglang.srt.layers.layernorm import GemmaRMSNorm

        group = SimpleNamespace(ranks=[0, 1, 2, 3])
        parallel = SimpleNamespace(tp_size=4, attn_tp_size=4, tp_group=group)
        self.finalize = Mock(return_value=("stock_norm", "stock_residual"))
        patches = (
            patch.object(custom, "get_parallel", lambda: parallel),
            patch.object(
                custom,
                "get_exec",
                lambda: SimpleNamespace(
                    comm=SimpleNamespace(enable_quant_communications=False)
                ),
            ),
            patch.object(
                custom,
                "get_attn_tp_context",
                lambda: SimpleNamespace(input_scattered=False),
            ),
            patch.object(custom, "is_in_breakable_cuda_graph", lambda: False),
            patch.object(
                batch_invariant_ops, "is_batch_invariant_mode_enabled", lambda: False
            ),
            patch.object(custom, "can_fuse_all_reduce", lambda m, h: True),
            patch.object(
                custom.ar_fusion, "moe_finalize_all_reduce_residual_norm", self.finalize
            ),
        )
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        rows = Layout(frozenset())
        self.plan = SimpleNamespace(
            norm=GemmaRMSNorm(8, eps=1e-6).to(dtype=torch.bfloat16),
            terminal=False,
            incoming_residual_rows=rows,
            fused_input_rows=lambda batch: rows,
        )
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            can_run_tbo=False,
            input_ids=torch.zeros(2),
        )
        self.owed = MoeDeferredFinalize(
            routed_output=torch.ones(4, 8, dtype=torch.bfloat16),
            expert_weights=torch.ones(2, 2),
            permuted_indices=torch.arange(4, dtype=torch.int32).view(2, 2),
            gated_shared_output=torch.ones(2, 8, dtype=torch.bfloat16),
            m=2,
            finish=Mock(),
        )
        self.residual = torch.zeros(2, 8, dtype=torch.bfloat16)

    def _first_taken(self, fusion, post=None, owed=None):
        for fused in fusion.attn_input_fusions(self.plan):
            result = fused(owed or self.owed, self.residual, self.batch, post)
            if result is not None:
                return result
        return None

    def _fusion(self, attn_front=None):
        fusion = custom.CustomAllReduceFusion(hidden_size=8, defers_finalize=True)
        fusion.attn_front = attn_front
        return fusion

    def test_no_front_installed_runs_the_stock_finalize(self):
        fusion = self._fusion()
        self.assertIsNone(fusion.attn_front)
        self.assertEqual(self._first_taken(fusion), ("stock_norm", "stock_residual"))
        self.finalize.assert_called_once()

    def test_front_is_tried_first(self):
        attn_front = Mock(return_value=("front_input", "front_residual"))
        fusion = self._fusion(attn_front)
        self.assertEqual(self._first_taken(fusion), ("front_input", "front_residual"))
        attn_front.assert_called_once_with(self.owed, self.residual, self.batch)
        self.finalize.assert_not_called()

    def test_declined_batch_reaches_the_stock_finalize(self):
        attn_front = Mock(return_value=None)
        fusion = self._fusion(attn_front)
        self.assertEqual(self._first_taken(fusion), ("stock_norm", "stock_residual"))
        attn_front.assert_called_once()
        self.finalize.assert_called_once()

    def test_front_is_not_offered_other_batches(self):
        attn_front = Mock(return_value=("front_input", "front_residual"))
        fusion = self._fusion(attn_front)
        # A residual addition the kernel does not add.
        self._first_taken(fusion, post=torch.zeros(2, 8, dtype=torch.bfloat16))
        # Prefill.
        self.batch.forward_mode = ForwardMode.EXTEND
        self.assertIsNone(self._first_taken(fusion))
        attn_front.assert_not_called()


class TestAttentionHooks(CustomTestCase):
    def test_front_output_skips_the_projection_and_norms(self):
        out = front.FrontOutput(
            torch.zeros(3, 16 * 128, dtype=torch.float8_e4m3fn),
            torch.zeros(3, 128, dtype=torch.float8_e4m3fn),
        )
        attn = SimpleNamespace(head_dim=128)
        batch = object()
        _, forward_batch, inner = minimax_m3.MiniMaxM3Attention.forward_prepare(
            attn, None, out, batch
        )
        self.assertIs(forward_batch, batch)
        q, k, v, idx_q, idx_k, idx_v, last = inner
        self.assertIs(q, out.q_fp8)
        self.assertIs(idx_q, out.index_q_fp8)
        self.assertIsNone(idx_v)
        self.assertIs(last, batch)
        for placeholder in (k, v, idx_k):
            self.assertEqual(tuple(placeholder.shape), (3, 128))

    def test_backend_store_is_skipped_for_layers_stored_by_the_front(self):
        # The front hands placeholders for K, V and index-K: the attention
        # backend must not store them over the kernel's cache writes.
        seen = {}

        def attn(q, k, v, forward_batch, **kwargs):
            seen.update(kwargs)
            return None, torch.zeros(2, 4)

        layer = SimpleNamespace(
            is_sparse_attention_layer=True,
            num_heads=2,
            num_kv_heads=1,
            num_idx_heads=1,
            head_dim=2,
            idx_head_dim=2,
            disable_index_value=True,
            attn=attn,
            o_proj=lambda x: (x, None),
        )
        attn.layer_id = 3
        rows = torch.zeros(2, 4), torch.zeros(2, 2), torch.zeros(2, 2)
        idx = torch.zeros(2, 2), torch.zeros(2, 2)
        forward_core = minimax_m3.MiniMaxM3Attention.forward_core
        with patch.object(minimax_m3, "_is_cuda", True):
            for precached, skipped in ((None, False), ({1}, False), ({3}, True)):
                seen.clear()
                batch = SimpleNamespace(minimax_m3_precached_sparse_layers=precached)
                forward_core(layer, (None, batch, (*rows, *idx, None, batch)))
                self.assertEqual(seen.get("save_kv_cache") is False, skipped)


if __name__ == "__main__":
    unittest.main()
