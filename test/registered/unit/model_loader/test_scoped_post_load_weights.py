"""Unit tests for session-deferred scoped post_load_weights and IPC post-hook ordering."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.model_loader.loader import (
    DefaultModelLoader,
    flush_deferred_post_load,
    post_load_weights,
)
from sglang.srt.model_loader.post_load import begin_deferred_post_load
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
    _refresh_indexer_x_projections,
)
from sglang.test.test_utils import CustomTestCase


class _RecordingDeepseekModel(DeepseekV2WeightLoaderMixin, nn.Module):
    """Minimal DeepSeek-style model with two MLA layers and derived w_kc/w_vc."""

    def __init__(self, num_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(
            n_routed_experts=0,
            q_lora_rank=16,
            num_hidden_layers=num_layers,
            num_nextn_predict_layers=0,
        )
        self.quant_config = None
        self.num_fused_shared_experts = 0
        self.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        self.post_load_calls: list[object] = []
        self.rebuilt_layers: list[int] = []

        layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.Module()
            self_attn = nn.Module()
            kv_b_proj = nn.Module()
            kv_b_proj.weight = nn.Parameter(
                torch.zeros((4, 4), dtype=torch.float32), requires_grad=False
            )
            kv_b_proj.weight_scale_inv = nn.Parameter(
                torch.ones((1, 1), dtype=torch.float32), requires_grad=False
            )
            self_attn.kv_b_proj = kv_b_proj
            self_attn.derived_product = torch.zeros((4, 4), dtype=torch.float32)

            indexer = nn.Module()
            indexer.fuse_calls = 0

            def _make_fuse(idx_mod):
                def _fuse():
                    idx_mod.fuse_calls += 1

                return _fuse

            indexer.fuse_x_projections = _make_fuse(indexer)
            self_attn.indexer = indexer

            layer.self_attn = self_attn
            layers.append(layer)

        inner = nn.Module()
        inner.layers = layers
        inner.start_layer = 0
        inner.end_layer = num_layers
        self.model = inner

    def _maybe_quant_weights_to_fp8_ue8m0(
        self, weights, attn_quant_modules, nextn_conf
    ):
        return weights

    def load_weights(self, weights, is_nextn: bool = False):
        self.do_load_weights(weights, is_nextn=is_nextn)

    def post_load_weights(self, is_nextn: bool = False, weight_names=None):
        self.post_load_calls.append(
            None if weight_names is None else frozenset(weight_names)
        )
        _refresh_indexer_x_projections(self.model, is_nextn, weight_names=weight_names)
        if weight_names is None:
            layer_ids = range(self.model.start_layer, self.model.end_layer)
        else:
            layer_ids = sorted(
                {
                    int(name.split(".")[2])
                    for name in weight_names
                    if "kv_b_proj" in name
                }
            )
        for layer_id in layer_ids:
            self.rebuilt_layers.append(layer_id)
            kv = self.model.layers[layer_id].self_attn.kv_b_proj
            self.model.layers[layer_id].self_attn.derived_product = (
                kv.weight.data * kv.weight_scale_inv.data
            )


def _make_updater(model: nn.Module) -> WeightUpdater:
    return WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=SimpleNamespace(dtype=torch.float32, model_path="dummy"),
        custom_weight_loaders={},
        get_model=lambda: model,
        update_model_fields=MagicMock(),
        recapture_cuda_graph=None,
        get_model_runner=lambda: SimpleNamespace(load_config=LoadConfig(), model=model),
    )


class TestScopedPostLoadWeights(CustomTestCase):
    def test_multi_bucket_session_defers_and_scopes_post_load_once_before_repack(self):
        """Split weight + scale buckets derive once at end_weight_update, before repack."""
        model = _RecordingDeepseekModel(num_layers=2)
        updater = _make_updater(model)
        events: list[str] = []

        orig_post_load = model.post_load_weights

        def tracked_post_load(is_nextn=False, weight_names=None):
            events.append("post_load")
            return orig_post_load(is_nextn=is_nextn, weight_names=weight_names)

        model.post_load_weights = tracked_post_load

        def tracked_postprocess(m, dev):
            events.append("postprocess")

        w0 = torch.full((4, 4), 3.0)
        s0 = torch.full((1, 1), 2.5)
        b1 = [("model.layers.0.self_attn.kv_b_proj.weight", w0)]
        b2 = [("model.layers.0.self_attn.kv_b_proj.weight_scale_inv", s0)]

        with (
            patch(
                "sglang.srt.weight_cache.utils.get_model",
                return_value=SimpleNamespace(weight_cache_mode="off"),
            ),
            patch.object(DefaultModelLoader, "restore_weights_before_loading"),
            patch.object(
                DefaultModelLoader,
                "postprocess_weights",
                side_effect=tracked_postprocess,
            ),
        ):
            updater.begin_weight_update()
            ok1, msg1 = updater.load_weights_from_distributed(b1)
            self.assertTrue(ok1, msg1)
            # Not run yet: scale has not arrived!
            self.assertEqual(model.post_load_calls, [])

            ok2, msg2 = updater.load_weights_from_distributed(b2)
            self.assertTrue(ok2, msg2)
            self.assertEqual(model.post_load_calls, [])

            err = updater.end_weight_update(run_post_load=False)
            self.assertIsNone(err)

        self.assertEqual(events, ["post_load", "postprocess"])
        self.assertEqual(len(model.post_load_calls), 1)
        self.assertEqual(
            model.post_load_calls[0],
            frozenset(
                {
                    "model.layers.0.self_attn.kv_b_proj.weight",
                    "model.layers.0.self_attn.kv_b_proj.weight_scale_inv",
                }
            ),
        )
        # Only layer 0 rebuilt; layer 1 and both indexers untouched.
        self.assertEqual(model.rebuilt_layers, [0])
        self.assertEqual(model.model.layers[0].self_attn.indexer.fuse_calls, 0)
        self.assertEqual(model.model.layers[1].self_attn.indexer.fuse_calls, 0)
        torch.testing.assert_close(
            model.model.layers[0].self_attn.derived_product,
            torch.full((4, 4), 7.5),
        )
        torch.testing.assert_close(
            model.model.layers[1].self_attn.derived_product,
            torch.zeros((4, 4)),
        )

        # Outside the session, standalone load_weights runs post_load immediately.
        model.load_weights([("model.layers.1.self_attn.kv_b_proj.weight", w0)])
        self.assertEqual(len(model.post_load_calls), 2)
        self.assertEqual(model.rebuilt_layers, [0, 1])

    def test_p2p_session_without_load_runs_full_scope_post_load_before_repack(self):
        model = _RecordingDeepseekModel(num_layers=2)
        updater = _make_updater(model)
        events: list[str] = []

        orig_post_load = model.post_load_weights

        def tracked_post_load(is_nextn=False, weight_names=None):
            events.append("post_load")
            return orig_post_load(is_nextn=is_nextn, weight_names=weight_names)

        model.post_load_weights = tracked_post_load

        with (
            patch.object(DefaultModelLoader, "restore_weights_before_loading"),
            patch.object(
                DefaultModelLoader,
                "postprocess_weights",
                side_effect=lambda m, dev: events.append("postprocess"),
            ),
        ):
            updater.begin_weight_update()
            err = updater.end_weight_update(run_post_load=True)

        self.assertIsNone(err)
        self.assertEqual(events, ["post_load", "postprocess"])
        self.assertEqual(model.post_load_calls, [None])
        self.assertEqual(model.rebuilt_layers, [0, 1])
        self.assertEqual(model.model.layers[0].self_attn.indexer.fuse_calls, 1)
        self.assertEqual(model.model.layers[1].self_attn.indexer.fuse_calls, 1)

    def test_wrapped_vlm_defers_and_flushes_on_language_model_submodule(self):
        wrapper = nn.Module()
        lm = _RecordingDeepseekModel(num_layers=2)
        wrapper.language_model = lm
        updater = _make_updater(wrapper)

        with (
            patch.object(DefaultModelLoader, "restore_weights_before_loading"),
            patch.object(DefaultModelLoader, "postprocess_weights"),
        ):
            updater.begin_weight_update()
            lm.load_weights(
                [("model.layers.1.self_attn.kv_b_proj.weight", torch.ones((4, 4)))]
            )
            self.assertEqual(lm.post_load_calls, [])
            err = updater.end_weight_update(run_post_load=False)

        self.assertIsNone(err)
        self.assertEqual(len(lm.post_load_calls), 1)
        self.assertEqual(lm.rebuilt_layers, [1])

    def test_refresh_indexer_x_projections_scopes_to_touched_layers(self):
        model = _RecordingDeepseekModel(num_layers=3)

        _refresh_indexer_x_projections(
            model.model,
            is_nextn=False,
            weight_names=["model.layers.1.self_attn.kv_b_proj.weight"],
        )
        self.assertEqual(
            [layer.self_attn.indexer.fuse_calls for layer in model.model.layers],
            [0, 0, 0],
        )

        _refresh_indexer_x_projections(
            model.model,
            is_nextn=False,
            weight_names=["model.layers.2.self_attn.indexer.wk.weight"],
        )
        self.assertEqual(
            [layer.self_attn.indexer.fuse_calls for layer in model.model.layers],
            [0, 0, 1],
        )

        # Unparseable indexer name falls back conservatively to all layers.
        _refresh_indexer_x_projections(
            model.model,
            is_nextn=False,
            weight_names=["indexer.wk.weight"],
        )
        self.assertEqual(
            [layer.self_attn.indexer.fuse_calls for layer in model.model.layers],
            [1, 1, 2],
        )

    def test_post_load_weights_helper_handles_zero_arg_models(self):
        class _ZeroArgModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def post_load_weights(self) -> None:
                self.calls += 1

        model = _ZeroArgModel()
        post_load_weights(model, weight_names=["a.weight"])
        self.assertEqual(model.calls, 1)

    def test_ipc_staged_scales_runs_scoped_post_load_before_postprocess(self):
        """IPC with staged scales must run post_load_weights before postprocess_weights."""
        model = _RecordingDeepseekModel(num_layers=2)
        events: list[str] = []

        orig_post_load = model.post_load_weights

        def tracked_post_load(is_nextn=False, weight_names=None):
            events.append("post_load")
            return orig_post_load(is_nextn=is_nextn, weight_names=weight_names)

        model.post_load_weights = tracked_post_load

        # Attach a stageable quant_method to trigger _update_ipc_with_staged_scales.
        stageable_qm = SimpleNamespace(
            _stages_deepgemm_scales=lambda: True,
            restore_weights_before_loading=MagicMock(),
            process_weights_after_loading=lambda m: events.append("postprocess_qm"),
        )
        model.model.layers[0].self_attn.kv_b_proj.quant_method = stageable_qm

        class _Worker:
            def __init__(self, model_runner):
                self._model = model_runner.model

            def get_model_loader(self):
                return self._model.load_weights

            def get_post_hook(self):
                return lambda: None

            def update_weights_from_ipc(self, zmq_handles):
                loader = self.get_model_loader()
                loader(
                    [
                        (
                            "model.layers.0.self_attn.kv_b_proj.weight",
                            torch.full((4, 4), 2.0),
                        )
                    ]
                )
                loader(
                    [
                        (
                            "model.layers.0.self_attn.kv_b_proj.weight_scale_inv",
                            torch.full((1, 1), 4.0),
                        )
                    ]
                )
                self.get_post_hook()()

        updater = _make_updater(model)
        worker_mod = SimpleNamespace(SGLangCheckpointEngineWorkerExtensionImpl=_Worker)

        with (
            patch.dict(
                sys.modules,
                {"sglang.srt.checkpoint_engine.checkpoint_engine_worker": worker_mod},
            ),
            patch(
                "sglang.srt.weight_cache.utils.get_model",
                return_value=SimpleNamespace(weight_cache_mode="off"),
            ),
        ):
            ok, msg = updater.update_weights_from_ipc(SimpleNamespace(zmq_handles={}))

        self.assertTrue(ok, msg)
        self.assertEqual(events, ["post_load", "postprocess_qm"])
        self.assertEqual(len(model.post_load_calls), 1)
        self.assertEqual(model.rebuilt_layers, [0])
        torch.testing.assert_close(
            model.model.layers[0].self_attn.derived_product,
            torch.full((4, 4), 8.0),
        )
        # Deferral state cleaned up after IPC completes.
        self.assertNotIn("_deferred_post_load_weight_names", model.__dict__)

    def test_checkpoint_engine_post_hook_orders_post_load_before_postprocess_and_skips_lora(
        self,
    ):
        """checkpoint_engine_worker.get_post_hook uses canonical order and skips BaseLayerWithLoRA."""
        from sglang.srt.lora.layers import BaseLayerWithLoRA

        model = _RecordingDeepseekModel(num_layers=2)
        events: list[str] = []

        orig_post_load = model.post_load_weights

        def tracked_post_load(is_nextn=False, weight_names=None):
            events.append("post_load")
            return orig_post_load(is_nextn=is_nextn, weight_names=weight_names)

        model.post_load_weights = tracked_post_load

        real_qm = SimpleNamespace(
            process_weights_after_loading=lambda m: events.append("postprocess_real")
        )
        model.model.layers[0].self_attn.kv_b_proj.quant_method = real_qm

        class _FakeLoRAWrapper(BaseLayerWithLoRA):
            def __init__(self):
                nn.Module.__init__(self)
                self.quant_method = SimpleNamespace(
                    process_weights_after_loading=lambda m: events.append(
                        "postprocess_lora_SHOULD_NOT_RUN"
                    )
                )

        model.lora_wrapper = _FakeLoRAWrapper()

        # Import checkpoint_engine_worker even if optional checkpoint_engine pkg is absent.
        fake_ce_worker = SimpleNamespace(update_weights_from_ipc=MagicMock())
        with patch.dict(
            sys.modules,
            {
                "checkpoint_engine": SimpleNamespace(worker=fake_ce_worker),
                "checkpoint_engine.worker": fake_ce_worker,
            },
        ):
            sys.modules.pop(
                "sglang.srt.checkpoint_engine.checkpoint_engine_worker", None
            )
            from sglang.srt.checkpoint_engine.checkpoint_engine_worker import (
                SGLangCheckpointEngineWorkerExtensionImpl,
            )

            ext = SGLangCheckpointEngineWorkerExtensionImpl(
                SimpleNamespace(model=model)
            )
            begin_deferred_post_load(model)
            model.load_weights(
                [("model.layers.0.self_attn.kv_b_proj.weight", torch.ones((4, 4)))]
            )
            self.assertEqual(events, [])

            with (
                patch(
                    "sglang.srt.checkpoint_engine.checkpoint_engine_worker.get_device",
                    return_value="cpu",
                ),
                patch(
                    "sglang.srt.checkpoint_engine.checkpoint_engine_worker.get_device_module",
                    return_value=SimpleNamespace(current_device=lambda: 0),
                ),
            ):
                ext.get_post_hook()()

        self.assertEqual(events, ["post_load", "postprocess_real"])
        self.assertEqual(model.rebuilt_layers, [0])

    def test_failed_post_load_still_clears_deferral_state(self):
        model = _RecordingDeepseekModel(num_layers=1)
        begin_deferred_post_load(model)
        model.load_weights(
            [("model.layers.0.self_attn.kv_b_proj.weight", torch.ones((4, 4)))]
        )

        orig = model.post_load_weights

        def boom(**kwargs):
            raise RuntimeError("boom")

        model.post_load_weights = boom
        with self.assertRaisesRegex(RuntimeError, "boom"):
            flush_deferred_post_load(model, force_root=False)

        self.assertNotIn("_deferred_post_load_weight_names", model.__dict__)
        model.post_load_weights = orig
        model.load_weights(
            [("model.layers.0.self_attn.kv_b_proj.weight", torch.ones((4, 4)))]
        )
        self.assertEqual(len(model.post_load_calls), 1)


if __name__ == "__main__":
    unittest.main()
