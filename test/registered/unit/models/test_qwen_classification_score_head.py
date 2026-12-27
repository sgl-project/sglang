"""Qwen2/Qwen3 sequence-classification score head: a checkpoint without
score.bias scores like HF (no bias), and one that ships score.bias is scored
with it."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file
from transformers import Qwen2Config

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.model_loader.loader import (
    DefaultModelLoader,
    RemoteInstanceModelLoader,
    ShardedStateLoader,
)
from sglang.srt.models import qwen2_classification, qwen3_classification
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_HIDDEN, _LABELS = 8, 3
_CASES = (
    (qwen2_classification, "Qwen2ForSequenceClassification", "Qwen2Model"),
    (qwen3_classification, "Qwen3ForSequenceClassification", "Qwen3Model"),
)


def _build(module, cls_name, backbone_name):
    config = Qwen2Config(hidden_size=_HIDDEN, num_labels=_LABELS)
    # The backbone is irrelevant here and needs distributed state to build.
    with patch.object(module, backbone_name):
        return getattr(module, cls_name)(config)


class TestQwenClassificationScoreHead(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.weight = torch.randn(_LABELS, _HIDDEN)
        self.bias = torch.tensor([10.0, -5.0, 3.0])
        self.hidden = torch.randn(4, _HIDDEN)

    def test_checkpoint_without_bias_scores_without_bias(self):
        """A bias-free checkpoint must not pick up a randomly initialized bias."""
        for case in _CASES:
            with self.subTest(cls=case[1]):
                model = _build(*case)
                model.load_weights([("score.weight", self.weight)])
                torch.testing.assert_close(
                    model.score(self.hidden), self.hidden @ self.weight.T
                )

    def test_checkpoint_bias_is_loaded_and_applied(self):
        """A checkpoint's trained score.bias must be applied, not rejected."""
        for case in _CASES:
            with self.subTest(cls=case[1]):
                model = _build(*case)
                model.load_weights(
                    [("score.weight", self.weight), ("score.bias", self.bias)]
                )
                torch.testing.assert_close(
                    model.score(self.hidden),
                    self.hidden @ self.weight.T + self.bias,
                )

    def test_bias_free_disk_reload_matches_fresh_load(self):
        def checkpoint_weights(source):
            if source.model_or_path == "broken":
                return iter(
                    [
                        ("score.bias", -self.bias),
                        ("score.weight", self.weight[:, :1]),
                    ]
                )
            return iter([("score.weight", self.weight)])

        for case in _CASES:
            with self.subTest(cls=case[1]):
                model = _build(*case)
                fresh = _build(*case)
                model.load_weights(
                    [("score.weight", self.weight), ("score.bias", self.bias)]
                )
                fresh.load_weights([("score.weight", self.weight)])
                bias_param = model.score.bias
                updater = WeightUpdater(
                    tp_rank=0,
                    device="cpu",
                    gpu_id=0,
                    model_config=SimpleNamespace(
                        dtype=torch.float32,
                        model_path="original",
                        revision=None,
                        quantization=None,
                        hf_config=model.config,
                    ),
                    custom_weight_loaders={},
                    get_model=lambda: model,
                    update_model_fields=lambda *args, **kwargs: None,
                    recapture_cuda_graph=lambda: None,
                    get_model_runner=lambda: SimpleNamespace(
                        load_config=LoadConfig(load_format="auto")
                    ),
                )
                with (
                    get_context().override_server_args(),
                    patch(
                        "sglang.srt.model_executor.model_runner_components.weight_updater.get_available_gpu_memory",
                        return_value=0,
                    ),
                    patch.object(
                        DefaultModelLoader,
                        "_get_weights_iterator",
                        side_effect=checkpoint_weights,
                    ),
                ):
                    success, message = updater.update_weights_from_disk(
                        "checkpoint", "auto", weight_name_filter=lambda _: True
                    )
                    self.assertTrue(success, message)
                    torch.testing.assert_close(model.score.bias, self.bias)

                    success, message = updater.update_weights_from_disk(
                        "broken", "auto", weight_name_filter=lambda _: True
                    )
                    self.assertFalse(success)
                    self.assertIn("Rolled back to original weights", message)
                    torch.testing.assert_close(model.score.bias, self.bias)

                    success, message = updater.update_weights_from_disk(
                        "checkpoint", "auto"
                    )
                    self.assertTrue(success, message)
                    with (
                        get_parallel().override(pp_rank=0, tp_rank=0),
                        patch(
                            "sglang.srt.model_executor.model_runner_components.weight_updater.monkey_patch_torch_reductions"
                        ),
                    ):
                        success, message = updater.update_weights_from_tensor(
                            [("score.bias", self.bias)], load_format="direct"
                        )
                    self.assertTrue(success, message)
                    torch.testing.assert_close(model.score.bias, self.bias)

                    # A failed full reload restores the original bias-free disk
                    # checkpoint, not the live online tensor update.
                    success, message = updater.update_weights_from_disk(
                        "broken", "auto"
                    )
                    self.assertFalse(success)
                    self.assertIn("Rolled back to original weights", message)
                self.assertIs(model.score.bias, bias_param)
                torch.testing.assert_close(
                    model.score(self.hidden), fresh.score(self.hidden)
                )

    def test_transfer_engine_accepts_only_an_absent_optional_bias(self):
        model = _build(*_CASES[0])
        loader = RemoteInstanceModelLoader(
            LoadConfig(
                load_format="remote_instance",
                remote_instance_weight_loader_backend="transfer_engine",
            )
        )
        weight_info = (1024, self.weight.numel(), self.weight.element_size())
        for metadata, expected in (
            ({"score.weight": weight_info}, True),
            ({}, False),
            ({"score.weight": weight_info, "score.bias": None}, False),
        ):
            with self.subTest(metadata=metadata):
                model.load_weights([("score.bias", self.bias)])
                transfer_engine = Mock()
                transfer_engine.batch_transfer_sync_read.return_value = 0
                with patch(
                    "sglang.srt.model_loader.loader.get_remote_instance_transfer_engine_info_per_rank",
                    return_value=("seed:1234", metadata),
                ):
                    self.assertEqual(
                        loader.load_model_from_remote_instance_by_transfer_engine(
                            model, transfer_engine, "http://seed:30000", 0
                        ),
                        expected,
                    )
                if expected:
                    transfer_engine.batch_transfer_sync_read.assert_called_once_with(
                        "seed:1234",
                        [model.score.weight.data_ptr()],
                        [1024],
                        [self.weight.numel() * self.weight.element_size()],
                    )
                    torch.testing.assert_close(
                        model.score.bias, torch.zeros_like(self.bias)
                    )
                else:
                    transfer_engine.batch_transfer_sync_read.assert_not_called()
                    torch.testing.assert_close(model.score.bias, self.bias)

    def test_legacy_nccl_seed_is_rejected_before_group_build(self):
        model = _build(*_CASES[0])
        loader = RemoteInstanceModelLoader(
            LoadConfig(
                load_format="remote_instance",
                remote_instance_weight_loader_backend="nccl",
                remote_instance_weight_loader_seed_instance_ip="127.0.0.1",
                remote_instance_weight_loader_seed_instance_service_port=30000,
                remote_instance_weight_loader_send_weights_group_ports=[30001],
                tp_rank=0,
            )
        )
        client = Mock()
        group = SimpleNamespace(
            is_first_rank=True,
            all_gather_object=lambda value: [value],
            broadcast_object=lambda value: value,
        )
        with (
            get_context().override_server_args(),
            get_parallel().override(tp_group=group),
            patch(
                "sglang.srt.model_loader.loader.NetworkAddress.resolve_host",
                return_value="127.0.0.1",
            ),
            patch(
                "sglang.srt.model_loader.remote_instance_weight_loader_utils.requests.post",
                return_value=SimpleNamespace(status_code=404),
            ),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "cannot verify its weight layout"
            ):
                loader.load_model_from_remote_instance_by_nccl(
                    model,
                    client,
                    SimpleNamespace(dtype=torch.float32),
                    SimpleNamespace(gpu_id=0),
                )
        client.build_group.assert_not_called()

    def test_snapshot_without_bias_still_loads(self):
        loader = ShardedStateLoader(LoadConfig(load_format="sharded_state"))
        with (
            TemporaryDirectory() as directory,
            patch(
                "sglang.srt.model_loader.loader._checkpoint_shard_rank", return_value=0
            ),
        ):
            shard = Path(directory) / "model-rank-0-part-0.safetensors"
            save_file({"score.weight": self.weight}, shard)
            for case in _CASES:
                model = _build(*case)
                model.load_weights([("score.bias", self.bias)])
                config = SimpleNamespace(is_lm_only=False)
                loader._load_sharded_state_files(model, config, directory, {})
                torch.testing.assert_close(
                    model.score(self.hidden), self.hidden @ self.weight.T
                )

            save_file({"score.bias": self.bias}, shard)
            with self.assertRaisesRegex(ValueError, "score.weight"):
                loader._load_sharded_state_files(model, config, directory, {})

    def test_sharded_rollback_preserves_live_bias_on_failed_filtered_reload(self):
        with (
            TemporaryDirectory() as directory,
            patch(
                "sglang.srt.model_loader.loader._checkpoint_shard_rank", return_value=0
            ),
        ):
            shard = Path(directory) / "model-rank-0-part-0.safetensors"
            save_file({"score.weight": self.weight}, shard)
            model = _build(*_CASES[0])
            model._sharded_padded_weights = {}
            model.load_weights(
                [("score.weight", self.weight), ("score.bias", self.bias)]
            )
            updater = WeightUpdater(
                tp_rank=0,
                device="cpu",
                gpu_id=0,
                model_config=SimpleNamespace(
                    dtype=torch.float32,
                    model_path=directory,
                    revision=None,
                    quantization=None,
                    hf_config=model.config,
                    is_lm_only=False,
                ),
                custom_weight_loaders={},
                get_model=lambda: model,
                update_model_fields=lambda *args, **kwargs: None,
                recapture_cuda_graph=lambda: None,
                get_model_runner=lambda: SimpleNamespace(
                    load_config=LoadConfig(load_format="sharded_state")
                ),
            )
            with (
                get_context().override_server_args(),
                patch(
                    "sglang.srt.model_executor.model_runner_components.weight_updater.get_available_gpu_memory",
                    return_value=0,
                ),
                patch.object(
                    DefaultModelLoader,
                    "_get_weights_iterator",
                    return_value=iter(
                        [
                            ("score.bias", -self.bias),
                            ("score.weight", self.weight[:, :1]),
                        ]
                    ),
                ),
            ):
                success, message = updater.update_weights_from_disk(
                    "broken", "auto", weight_name_filter=lambda _: True
                )
            self.assertFalse(success)
            self.assertIn("Rolled back to original weights", message)
            torch.testing.assert_close(model.score.bias, self.bias)
            torch.testing.assert_close(model.score.weight, self.weight)


if __name__ == "__main__":
    unittest.main()
