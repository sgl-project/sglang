"""Regression for refreshing the view and captured convolution buffer on refit."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch
from torch import nn

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_executor.model_runner_components import weight_updater
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestNpuConvWeightRefit(unittest.TestCase):
    def setUp(self):
        # CPU tensors model the NPU storage/aliasing behavior without CANN.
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

    def test_disk_rollback_refreshes_sharded_conv_cache(self):
        """A failed disk load rolled back to the original shards must not leave stale conv weights."""
        original = self.model.conv1d.weight.data.clone()
        failed_state = self.replacement.clone()
        self.model.conv1d.weight.data = failed_state
        self.model.attn.conv_weights = self.model.conv1d.weight.view(4, 3)
        self.captured.copy_(failed_state[:, 0, :].T)

        updater = weight_updater.WeightUpdater(
            tp_rank=0,
            device="npu",
            gpu_id=0,
            model_config=SimpleNamespace(model_path="ckpt-a", dtype=torch.float32),
            custom_weight_loaders={},
            get_model=lambda: self.model,
            update_model_fields=Mock(),
            recapture_cuda_graph=Mock(),
            get_model_runner=lambda: SimpleNamespace(load_config=LoadConfig()),
        )
        failed_attempt = MagicMock(spec=weight_updater.DefaultModelLoader)
        failed_attempt._get_weights_iterator.return_value = iter(())
        failed_attempt.load_weights_and_postprocess.side_effect = RuntimeError(
            "simulated disk failure"
        )
        rollback = MagicMock(spec=weight_updater.ShardedStateLoader)

        def reload_weights(model, model_config):
            model.conv1d.weight.data = original.clone()

        rollback.reload_weights.side_effect = reload_weights

        with (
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
            success, message = updater.update_weights_from_disk("ckpt-b", "auto")

        self.assertFalse(success)
        self.assertIn("Rolled back", message)
        self.assertIs(self.model.attn._conv_weights_t, self.captured)
        torch.testing.assert_close(self.captured, original[:, 0, :].T)
        torch.testing.assert_close(self.model.attn.conv_weights, original[:, 0, :])
        self.assertIsNone(self.model._weights_invalid_error)

    def test_ipc_refreshes_before_reporting_success(self):
        module = "sglang.srt.checkpoint_engine.checkpoint_engine_worker"
        worker = Mock()
        worker.update_weights_from_ipc.side_effect = self._replace_storage
        with (
            patch.dict(
                sys.modules,
                {
                    module: SimpleNamespace(
                        SGLangCheckpointEngineWorkerExtensionImpl=Mock(
                            return_value=worker
                        )
                    )
                },
            ),
            patch.object(weight_updater, "assert_weight_cache_inactive"),
            patch.object(
                weight_updater,
                "_unsupported_derived_weight_cache_error",
                return_value=None,
            ),
        ):
            success, message = self.updater.update_weights_from_ipc(
                SimpleNamespace(zmq_handles={})
            )
        self.assertTrue(success, message)
        self._check_new_weights()


if __name__ == "__main__":
    unittest.main()
