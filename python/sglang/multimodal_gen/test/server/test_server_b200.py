"""
Config-driven diffusion performance test with pytest parametrization.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sglang.multimodal_gen.test.server.common.case_fixtures import (
    diffusion_case_fixture,
)
from sglang.multimodal_gen.test.server.gpu_cases import (
    FOUR_GPU_B200_CASES,
    ONE_GPU_B200_CASES,
)
from sglang.multimodal_gen.test.server.test_server_common import (  # noqa: F401
    DiffusionServerBase,
    diffusion_server,
)


class TestDiffusionServerOneGpuB200(DiffusionServerBase):
    """B200-targeted CI tests for 1-GPU Blackwell-only diffusion cases."""

    case = diffusion_case_fixture(ONE_GPU_B200_CASES)


class TestDiffusionServerFourGpuB200(DiffusionServerBase):
    case = diffusion_case_fixture(FOUR_GPU_B200_CASES)

    @pytest.fixture(autouse=True)
    def require_checkpoint(self, case):
        root = Path(case.server_args.model_path)
        if not root.exists():
            pytest.skip(f"Checkpoint not mounted: {root}")
        index = json.loads((root / "base/model.safetensors.index.json").read_text())
        packed = any(name.endswith(".comfy_quant") for name in index["weight_map"])
        assert packed == ("nvfp4" in case.id), f"Wrong checkpoint format in {root}"
