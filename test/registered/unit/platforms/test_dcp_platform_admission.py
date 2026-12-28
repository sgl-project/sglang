# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest

from sglang.srt import platforms
from sglang.srt.distributed import parallel_state
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.interface import (
    PlatformCapabilities,
    PlatformEnum,
    SRTPlatform,
)
from sglang.srt.platforms.npu import NPUSRTPlatform
from sglang.srt.platforms.rocm import RocmSRTPlatform
from sglang.srt.platforms.xpu import XpuSRTPlatform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class ExternalPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT

    capabilities = PlatformCapabilities(supports_decode_context_parallel=True)


@pytest.mark.parametrize(
    ("platform_cls", "supports_dcp"),
    [
        (ExternalPlatform, True),
        (CudaSRTPlatform, True),
        (RocmSRTPlatform, True),
        (NPUSRTPlatform, True),
        (XpuSRTPlatform, True),
        (SRTPlatform, False),
    ],
)
def test_dcp_platform_capability_keeps_group_size_validation(
    monkeypatch, platform_cls, supports_dcp
):
    monkeypatch.setattr(platforms, "_current_platform", platform_cls())
    monkeypatch.setattr(
        parallel_state.torch.distributed, "is_initialized", lambda: True
    )
    monkeypatch.setattr(parallel_state.torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        parallel_state,
        "get_parallel",
        lambda: SimpleNamespace(
            tp_size=2,
            moe_ep_size=1,
            pp_size=1,
            attn_dp_size=1,
            attn_cp_size=1,
            moe_dp_size=1,
            attn_dcp_size=3,
            shared_experts_tp_size=None,
        ),
    )
    message = "divisible" if supports_dcp else "unsupported platform"
    with pytest.raises(RuntimeError, match=message):
        parallel_state.initialize_model_parallel(backend="gloo")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
