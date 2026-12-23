# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest

from sglang.srt.arg_groups import speculative_hook
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.interface import PlatformEnum, SRTPlatform
from sglang.srt.platforms.npu import NPUSRTPlatform
from sglang.srt.platforms.rocm import RocmSRTPlatform
from sglang.srt.platforms.sail import SailSRTPlatform
from sglang.srt.platforms.xpu import XpuSRTPlatform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dspark_components import dspark_config
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class ExternalPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT

    def __init__(self, served_algorithm: str):
        self.served_algorithm = served_algorithm

    def supports_speculative_algorithm(self, algorithm: str) -> bool:
        return algorithm == self.served_algorithm


@pytest.mark.parametrize(
    ("platform", "device"),
    [
        (ExternalPlatform("DSPARK"), "cpu"),
        (CudaSRTPlatform(), "cuda"),
        (RocmSRTPlatform(), "cuda"),
        (SailSRTPlatform(), "cuda"),
        (NPUSRTPlatform(), "npu"),
        (XpuSRTPlatform(), "xpu"),
    ],
)
def test_dspark_resolves_on_supported_platform(monkeypatch, platform, device):
    monkeypatch.setattr(speculative_hook, "current_platform", platform)
    monkeypatch.setattr(dspark_config, "read_draft_checkpoint_config", lambda **_: None)
    args = ServerArgs(
        model_path="dummy",
        device=device,
        speculative_algorithm="DSPARK",
        speculative_draft_model_path="unused-draft",
        speculative_dspark_block_size=3,
    )
    args._model_config = SimpleNamespace(hf_config=SimpleNamespace(architectures=[]))
    speculative_hook._handle_dspark(args)
    assert resolution_result(args, "speculative_num_draft_tokens") == 4


@pytest.mark.parametrize(
    ("platform", "device"),
    [
        (ExternalPlatform("EAGLE"), "cpu"),
        (CpuSRTPlatform(), "cpu"),
        (SRTPlatform(), "cuda"),
    ],
)
def test_dspark_requires_platform_support(monkeypatch, platform, device):
    monkeypatch.setattr(speculative_hook, "current_platform", platform)
    args = ServerArgs(model_path="dummy", device=device, speculative_algorithm="DSPARK")
    with pytest.raises(
        ValueError, match="DSpark speculative decoding is not supported"
    ):
        speculative_hook._handle_dspark(args)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
