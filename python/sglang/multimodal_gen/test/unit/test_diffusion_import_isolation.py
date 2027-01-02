"""Import smoke tests for the diffusion Torch path."""

import os
import subprocess
import sys
import unittest

from sglang.test.test_utils import CustomTestCase


class TestDiffusionImportIsolation(CustomTestCase):
    def test_linear_and_model_loader_import_independently(self):
        script = """
import importlib
import sys
importlib.import_module(sys.argv[1])
from sglang.multimodal_gen.runtime.layers.quantization import get_quantization_config
from sglang.multimodal_gen.runtime.layers.quantization.auto_round import AutoRoundConfig
assert get_quantization_config("auto-round") is AutoRoundConfig
"""
        for module in (
            "sglang.multimodal_gen.runtime.layers.linear",
            "sglang.multimodal_gen.runtime.loader.weights.hub",
        ):
            with self.subTest(module=module):
                completed = subprocess.run(
                    [sys.executable, "-c", script, module],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(
                    completed.returncode,
                    0,
                    msg=f"stdout={completed.stdout}\nstderr={completed.stderr}",
                )

    def test_disabled_backend_does_not_import_mlx(self):
        """Diffusion modules must remain usable without the optional MLX path."""
        script = """
import sys
from sglang.kernels.ops.diffusion import norm_infer
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
assert norm_infer is not None and RMSNorm is not None
assert not any(name == "mlx" or name.startswith("mlx.") for name in sys.modules)
"""
        env = os.environ.copy()
        env.pop("SGLANG_USE_MLX", None)
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env=env,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"stdout={completed.stdout}\nstderr={completed.stderr}",
        )

    def test_worker_imports_leave_out_what_only_some_models_use(self):
        """Each of these would cost every start the time of its import."""
        script = """
import sys
from types import SimpleNamespace
import sglang.multimodal_gen.runtime.managers.gpu_worker
import sglang.multimodal_gen.runtime.managers.scheduler
import sglang.multimodal_gen.runtime.models.encoders.qwen3
from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
    local_types_for_server,
)
# Every scheduler makes this call at its start.
local_types_for_server(SimpleNamespace())
loaded = {
    "cache_dit",
    "diffusers.models.modeling_utils",
    "fastapi",
    "peft",
    "scipy.stats",
    "sglang.srt.hf_transformers.common",
    "sglang.srt.layers.layer_boundary",
    "sglang.srt.layers.quantization.auto_round",
    "torch._inductor.compile_fx",
    "torchvision",
    "transformers.modeling_utils",
} & sys.modules.keys()
assert not loaded, sorted(loaded)
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"stdout={completed.stdout}\nstderr={completed.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
