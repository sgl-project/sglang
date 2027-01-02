import json
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.model_override_base import MODEL_OVERRIDES
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.platform_hook import handle_cpu_backends
from sglang.srt.arg_groups.validation_hook import validate_ib_devices
from sglang.srt.configs.model_config import _get_and_verify_dtype
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="extra-test-cpu-intel")
register_cpu_ci(est_time=10, suite="extra-test-cpu-arm64")


class TestServerArgsCPUBackend(CustomTestCase):
    def _make_server_args(self, attention_backend=None):
        server_args = ServerArgs(model_path="dummy")
        server_args.device = "cpu"
        server_args.attention_backend = attention_backend
        server_args.sampling_backend = None
        return server_args

    @patch("sglang.srt.arg_groups.platform_hook.is_host_cpu_arm64", return_value=True)
    def test_arm_cpu_defaults_to_torch_native(self, _mock_is_arm64):
        server_args = self._make_server_args()

        handle_cpu_backends(server_args)

        self.assertEqual(
            resolution_result(server_args, "attention_backend"), "torch_native"
        )
        self.assertEqual(resolution_result(server_args, "sampling_backend"), "pytorch")

    @patch("sglang.srt.arg_groups.platform_hook.is_host_cpu_arm64", return_value=False)
    def test_x86_cpu_defaults_to_intel_amx(self, _mock_is_arm64):
        server_args = self._make_server_args()

        handle_cpu_backends(server_args)

        self.assertEqual(
            resolution_result(server_args, "attention_backend"), "intel_amx"
        )
        self.assertEqual(resolution_result(server_args, "sampling_backend"), "pytorch")


class TestCPUFloat16(CustomTestCase):
    """The AMX kernels need AMX-FP16 for float16."""

    def _patch_cpu(self, has_amx_fp16):
        for module in (
            "sglang.srt.arg_groups.platform_hook",
            "sglang.srt.configs.model_config",
        ):
            for name, value in (
                ("cpu_has_amx_support", True),
                ("cpu_has_amx_fp16_support", has_amx_fp16),
            ):
                self.enterContext(patch(f"{module}.{name}", return_value=value))

    def _resolve(self, dtype):
        config = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "vocab_size": 128,
            "dtype": "bfloat16",
        }
        with tempfile.TemporaryDirectory() as model_path:
            with open(os.path.join(model_path, "config.json"), "w") as f:
                json.dump(config, f)
            ServerArgs(model_path=model_path, device="cpu", dtype=dtype).resolve_once()

    def test_auto_dtype(self):
        module = "sglang.srt.configs.model_config"
        for has_amx_fp16, expected in ((False, torch.bfloat16), (True, torch.float16)):
            self._patch_cpu(has_amx_fp16)
            with patch(f"{module}.is_cpu", return_value=True):
                for checkpoint_dtype in ("float16", "float32"):
                    config = {"dtype": checkpoint_dtype, "model_type": "llama"}
                    self.assertEqual(_get_and_verify_dtype(config, "auto"), expected)

    def test_explicit_float16(self):
        self._patch_cpu(has_amx_fp16=False)
        for dtype in ("float16", "half", "FLOAT16", torch.float16):
            with self.subTest(dtype=dtype):
                with self.assertRaisesRegex(ValueError, "AMX-FP16"):
                    self._resolve(dtype)
        self._resolve("bfloat16")
        with patch.dict(MODEL_OVERRIDES, {"LlamaForCausalLM": {"dtype": "bfloat16"}}):
            self._resolve("float16")
        self._patch_cpu(has_amx_fp16=True)
        self._resolve("float16")


class TestServerArgsIBDeviceValidation(CustomTestCase):
    def _validate_ib_devices(self, device_str, available_devices=None):
        available_devices = available_devices or [
            "mlx5_0",
            "mlx5_1",
            "mlx5_2",
            "mlx5_3",
        ]
        real_isdir = os.path.isdir
        real_listdir = os.listdir

        with (
            patch(
                "sglang.srt.arg_groups.validation_hook.os.path.isdir",
                side_effect=lambda path: (
                    True if path == "/sys/class/infiniband" else real_isdir(path)
                ),
            ),
            patch(
                "sglang.srt.arg_groups.validation_hook.os.listdir",
                side_effect=lambda path: (
                    available_devices
                    if path == "/sys/class/infiniband"
                    else real_listdir(path)
                ),
            ),
        ):
            return validate_ib_devices(device_str)

    def test_validate_ib_devices_accepts_comma_separated(self):
        self.assertEqual(
            self._validate_ib_devices("mlx5_0, mlx5_1"),
            "mlx5_0,mlx5_1",
        )

    def test_validate_ib_devices_accepts_json_object(self):
        result = self._validate_ib_devices(
            '{"0": "mlx5_0, mlx5_1", "1": "mlx5_2, mlx5_3"}'
        )
        self.assertEqual(
            json.loads(result),
            {"0": "mlx5_0,mlx5_1", "1": "mlx5_2,mlx5_3"},
        )

    def test_validate_ib_devices_accepts_json_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as file:
            json.dump({"0": "mlx5_0, mlx5_1", "1": "mlx5_2"}, file)
            json_file = file.name

        try:
            result = self._validate_ib_devices(json_file)
        finally:
            os.unlink(json_file)

        self.assertEqual(
            json.loads(result),
            {"0": "mlx5_0,mlx5_1", "1": "mlx5_2"},
        )


if __name__ == "__main__":
    unittest.main()
