# SPDX-License-Identifier: Apache-2.0
import sys

import pytest

from sglang.srt.arg_groups import speculative_hook
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.interface import (
    PlatformCapabilities,
    PlatformEnum,
    SRTPlatform,
)
from sglang.srt.platforms.npu import NPUSRTPlatform
from sglang.srt.platforms.rocm import RocmSRTPlatform
from sglang.srt.platforms.sail import SailSRTPlatform
from sglang.srt.platforms.xpu import XpuSRTPlatform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class ExternalPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT

    capabilities = PlatformCapabilities(supports_dspark=True)


@pytest.mark.parametrize(
    ("platform", "device", "message"),
    [
        (ExternalPlatform(), "cpu", "requires PD prefill"),
        (CudaSRTPlatform(), "cuda", "requires PD prefill"),
        (RocmSRTPlatform(), "cuda", "requires PD prefill"),
        (SailSRTPlatform(), "cuda", "requires PD prefill"),
        (NPUSRTPlatform(), "npu", "requires PD prefill"),
        (XpuSRTPlatform(), "xpu", "requires PD prefill"),
        (SRTPlatform(), "cuda", "is not supported"),
    ],
)
def test_dspark_admission_reads_platform_capability(
    monkeypatch, platform, device, message
):
    monkeypatch.setattr(speculative_hook, "current_platform", platform)
    monkeypatch.setattr(
        speculative_hook, "_resolve_dspark_lm_head_dtype", lambda _: None
    )
    args = ServerArgs(model_path="dummy", device=device, pp_size=2, attn_dp_size=1)
    with pytest.raises(ValueError, match=message):
        speculative_hook._handle_dspark(args)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
