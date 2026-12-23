# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest

from sglang.srt.arg_groups import speculative_hook
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.interface import PlatformEnum, SRTPlatform
from sglang.srt.platforms.mlu import MluSRTPlatform
from sglang.srt.platforms.mps import MpsSRTPlatform
from sglang.srt.platforms.musa import MusaSRTPlatform
from sglang.srt.platforms.npu import NPUSRTPlatform
from sglang.srt.platforms.rocm import RocmSRTPlatform
from sglang.srt.platforms.sail import SailSRTPlatform
from sglang.srt.platforms.xpu import XpuSRTPlatform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dspark_components import dspark_config
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


# Group by the workers available on each platform. Aliases are resolved
# before the platform is queried, and custom algorithms own their validation.
_EAGLE = {"EAGLE", "EAGLE3", "STANDALONE"}
_WITH_FROZEN_KV = _EAGLE | {"FROZEN_KV_MTP"}
_WITH_NGRAM = _WITH_FROZEN_KV | {"NGRAM"}
_WITH_BLOCK_DRAFT = _WITH_NGRAM | {"DFLASH", "DSPARK"}


@pytest.mark.parametrize(
    ("platform_cls", "expected"),
    [
        (CudaSRTPlatform, _WITH_BLOCK_DRAFT | {"DFLY", "UNO"}),
        (RocmSRTPlatform, _WITH_BLOCK_DRAFT),
        (SailSRTPlatform, _WITH_BLOCK_DRAFT),
        (NPUSRTPlatform, _WITH_BLOCK_DRAFT),
        (XpuSRTPlatform, _WITH_BLOCK_DRAFT),
        (CpuSRTPlatform, _WITH_NGRAM),
        (MusaSRTPlatform, _WITH_FROZEN_KV),
        (MluSRTPlatform, _EAGLE),
        (MpsSRTPlatform, set()),
        (SRTPlatform, set()),
    ],
)
def test_platform_speculative_algorithms(platform_cls, expected):
    platform = platform_cls()
    assert {
        algo.name
        for algo in SpeculativeAlgorithm
        if platform.supports_speculative_algorithm(algo.name)
    } == expected
    assert not platform.supports_speculative_algorithm("UNKNOWN")
    for name in expected:
        assert platform.supports_speculative_algorithm(name.lower())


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
