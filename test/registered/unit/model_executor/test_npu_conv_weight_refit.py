"""Regression for refreshing the view and captured convolution buffer on refit."""

import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch
from torch import nn

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_executor.model_runner_components import weight_updater
from sglang.srt.platforms.npu import NPUSRTPlatform
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class TestNpuConvWeightRefit(CustomTestCase):
    def setUp(self):
        # CPU tensors model the NPU storage/aliasing behavior without CANN.
        self.platform = NPUSRTPlatform()
        self.enterContext(
            patch.object(weight_updater, "current_platform", self.platform)
        )
        self.model = nn.Module()
        self.model.conv1d = nn.Conv1d(1, 4, 3, bias=False)
        weight = self.model.conv1d.weight
        self.model.attn = RadixLinearAttention(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=1,
            head_q_dim=1,
            head_k_dim=1,
            head_v_dim=1,
            conv_weights=weight.view(4, 3),
        )
        self.old_view = self.model.attn.conv_weights
        # Simulate graph capture holding another reference to the kernel buffer.
        with torch.inference_mode():
            self.captured = self.old_view.T.contiguous()
        self.model.attn._conv_weights_t = self.captured
        self.replacement = torch.arange(12, dtype=weight.dtype).reshape(4, 1, 3)
        self.updater = weight_updater.WeightUpdater(
            tp_rank=0,
            device="npu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: self.model,
            update_model_fields=Mock(),
            recapture_cuda_graph=Mock(),
            get_model_runner=Mock(),
        )

    def _replace_storage(self, *args):
        self.model.conv1d.weight.data = self.replacement

    def _check_new_weights(self):
        self.assertIs(self.model.attn._conv_weights_t, self.captured)
        torch.testing.assert_close(self.captured, self.replacement[:, 0, :].T)
        self.assertNotEqual(
            self.old_view.data_ptr(), self.model.attn.conv_weights.data_ptr()
        )
        self.assertEqual(
            self.model.attn.conv_weights.data_ptr(), self.replacement.data_ptr()
        )

    def test_session_refreshes_after_postprocessing(self):
        with (
            patch.object(
                weight_updater,
                "torch",
                SimpleNamespace(device=lambda _: torch.device("cpu")),
            ),
            patch.object(
                weight_updater.DefaultModelLoader,
                "postprocess_weights",
                side_effect=self._replace_storage,
            ),
        ):
            self.updater.end_weight_update(run_post_load=False)
        self._check_new_weights()

    def test_session_refreshes_when_a_fused_pair_is_incomplete(self):
        self.model.discard_pending_weight_halves = Mock(
            return_value=["example.fused_weight"]
        )
        self.model._weights_invalid_error = "previous update failed"
        with (
            patch.object(
                weight_updater,
                "torch",
                SimpleNamespace(device=lambda _: torch.device("cpu")),
            ),
            patch.object(
                weight_updater.DefaultModelLoader,
                "postprocess_weights",
                side_effect=self._replace_storage,
            ),
        ):
            err = self.updater.end_weight_update(run_post_load=False)
        self.assertIn("example.fused_weight", err)
        self.assertEqual(self.model._weights_invalid_error, "previous update failed")
        self._check_new_weights()

    def test_session_marks_invalid_when_refresh_fails(self):
        with (
            patch.object(
                weight_updater,
                "torch",
                SimpleNamespace(device=lambda _: torch.device("cpu")),
            ),
            patch.object(
                weight_updater.DefaultModelLoader,
                "postprocess_weights",
                side_effect=self._replace_storage,
            ),
            patch.object(
                self.platform,
                "on_weights_updated",
                side_effect=RuntimeError("simulated refresh failure"),
            ),
        ):
            err = self.updater.end_weight_update(run_post_load=False)

        self.assertIn("simulated refresh failure", err)
        self.assertIn(
            "Reload weights before serving", self.model._weights_invalid_error
        )

    def test_kda_refreshes_qkv_conv_with_bf16_cache(self):
        self.model.qkv_conv1d = self.model.conv1d
        del self.model.conv1d
        # Ascend KDA casts the FP32 convolution weights to the kernel input dtype.
        with torch.inference_mode():
            captured = self.captured.to(torch.bfloat16)
        self.model.attn._conv_weights_t = captured
        self.model.qkv_conv1d.weight.data = self.replacement

        self.platform.on_weights_updated(self.model)

        self.assertIs(self.model.attn._conv_weights_t, captured)
        torch.testing.assert_close(captured, self.replacement[:, 0, :].T.bfloat16())
        self.assertEqual(
            self.model.attn.conv_weights.data_ptr(), self.replacement.data_ptr()
        )

    def test_repeated_refresh_uses_current_parameter_without_another_scan(self):
        with patch.object(self.model, "modules", wraps=self.model.modules) as modules:
            self.platform.on_weights_updated(self.model)
            self.model.conv1d.weight = nn.Parameter(self.replacement)
            self.platform.on_weights_updated(self.model)

        modules.assert_called_once_with()
        self.assertIs(self.model.attn._conv_weights_t, self.captured)
        torch.testing.assert_close(self.captured, self.replacement[:, 0, :].T)
        self.assertNotEqual(
            self.old_view.data_ptr(), self.model.attn.conv_weights.data_ptr()
        )
        self.assertEqual(
            self.model.attn.conv_weights.data_ptr(), self.replacement.data_ptr()
        )

    def test_model_without_conv_layers_is_only_scanned_once(self):
        model = nn.Sequential(nn.Linear(4, 4))
        inputs = torch.arange(1.0, 5.0).reshape(1, 4)
        with torch.inference_mode():
            expected = model(inputs)
            with patch.object(model, "modules", wraps=model.modules) as modules:
                for _ in range(2):
                    self.platform.on_weights_updated(model)
                    torch.testing.assert_close(model(inputs), expected, rtol=0, atol=0)

        modules.assert_called_once_with()

    def test_disk_rollback_refreshes_sharded_conv_cache(self):
        # The server started from sharded checkpoint A, then hot-refitted to B.
        original = self.model.conv1d.weight.data.clone()
        updater = replace(
            self.updater,
            model_config=SimpleNamespace(model_path="ckpt-a", dtype=torch.float32),
            get_model_runner=lambda: SimpleNamespace(
                load_config=LoadConfig(load_format="sharded_state"),
            ),
        )
        self._replace_storage()
        with (
            patch.object(
                weight_updater,
                "torch",
                SimpleNamespace(device=lambda _: torch.device("cpu")),
            ),
            patch.object(weight_updater.DefaultModelLoader, "postprocess_weights"),
        ):
            self.assertIsNone(updater.end_weight_update(run_post_load=False))
        self._check_new_weights()

        failed_attempt = MagicMock(spec=weight_updater.DefaultModelLoader)
        failed_attempt._get_weights_iterator.return_value = iter(())
        failed_attempt.load_weights_and_postprocess.side_effect = RuntimeError(
            "simulated disk failure"
        )
        rollback = MagicMock(spec=weight_updater.ShardedStateLoader)

        def reload_weights(model, model_config):
            self.assertEqual(model_config.model_path, "ckpt-a")
            model.conv1d.weight.data = original.clone()

        rollback.reload_weights.side_effect = reload_weights

        with (
            patch.object(
                weight_updater,
                "torch",
                SimpleNamespace(device=lambda _: torch.device("cpu")),
            ),
            patch.object(weight_updater, "assert_weight_cache_inactive"),
            patch.object(
                weight_updater,
                "_unsupported_derived_weight_cache_error",
                return_value=None,
            ),
            patch.object(weight_updater, "get_available_gpu_memory", return_value=0.0),
            patch.object(weight_updater, "get_pp_stage_load_group", return_value=None),
            patch.object(
                weight_updater,
                "get_model_loader",
                side_effect=[failed_attempt, rollback],
            ),
            patch.object(weight_updater.DefaultModelLoader.Source, "init_new"),
            patch.object(
                weight_updater.DefaultModelLoader, "restore_weights_before_loading"
            ),
        ):
            success, message = updater.update_weights_from_disk("ckpt-c", "auto")

        self.assertFalse(success)
        self.assertIn("Rolled back", message)
        self.assertIs(self.model.attn._conv_weights_t, self.captured)
        torch.testing.assert_close(self.captured, original[:, 0, :].T)
        self.assertEqual(
            self.model.attn.conv_weights.data_ptr(), self.model.conv1d.weight.data_ptr()
        )
        self.assertIsNone(self.model._weights_invalid_error)

    def _update_from_ipc(self):
        module = "sglang.srt.checkpoint_engine.checkpoint_engine_worker"
        worker = Mock()
        worker.update_weights_from_ipc.side_effect = self._replace_storage
        # Replace only the optional worker module; retain other lazy imports.
        if module in sys.modules:
            self.addCleanup(sys.modules.__setitem__, module, sys.modules[module])
        else:
            self.addCleanup(sys.modules.pop, module, None)
        sys.modules[module] = SimpleNamespace(
            SGLangCheckpointEngineWorkerExtensionImpl=Mock(return_value=worker)
        )
        with (
            patch.object(weight_updater, "assert_weight_cache_inactive"),
            patch.object(
                weight_updater,
                "_unsupported_derived_weight_cache_error",
                return_value=None,
            ),
        ):
            return self.updater.update_weights_from_ipc(SimpleNamespace(zmq_handles={}))

    def test_ipc_refreshes_before_reporting_success(self):
        self.model._weights_invalid_error = "previous update failed"
        success, message = self._update_from_ipc()
        self.assertTrue(success, message)
        self.assertIsNone(self.model._weights_invalid_error)
        self._check_new_weights()

    def test_ipc_marks_invalid_when_refresh_fails(self):
        self.model._weights_invalid_error = "previous update failed"
        with patch.object(
            self.platform,
            "on_weights_updated",
            side_effect=RuntimeError("simulated refresh failure"),
        ):
            success, message = self._update_from_ipc()

        self.assertFalse(success)
        self.assertIn("simulated refresh failure", message)
        self.assertIn(
            "Reload weights before serving", self.model._weights_invalid_error
        )

    def test_ipc_refreshes_when_a_fused_pair_is_incomplete(self):
        self.model.discard_pending_weight_halves = Mock(
            side_effect=[[], ["example.fused_weight"]]
        )
        self.model._weights_invalid_error = "previous update failed"
        with self.assertLogs(weight_updater.logger, level="ERROR") as logs:
            success, message = self._update_from_ipc()
            self.assertTrue(success, message)

        self.assertIn("example.fused_weight", logs.output[0])
        self.assertEqual(self.model._weights_invalid_error, "previous update failed")
        self._check_new_weights()


if __name__ == "__main__":
    unittest.main()
