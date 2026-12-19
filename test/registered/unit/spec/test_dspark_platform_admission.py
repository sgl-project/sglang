# SPDX-License-Identifier: Apache-2.0
import sys

import pytest

from sglang.srt.arg_groups import speculative_hook
from sglang.srt.platforms.interface import PlatformEnum, SRTPlatform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class ExternalPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT

    def __init__(self, supported):
        self.supported = supported

    def supports_speculative_algorithm(self, algorithm):
        assert algorithm == "DSPARK"
        return self.supported


@pytest.mark.parametrize("supported", [True, False])
def test_dspark_uses_the_external_platform_capability(monkeypatch, supported):
    monkeypatch.setattr(
        speculative_hook, "current_platform", ExternalPlatform(supported)
    )
    monkeypatch.setattr(
        speculative_hook, "_resolve_dspark_lm_head_dtype", lambda _: None
    )
    args = ServerArgs(model_path="dummy", device="cpu", pp_size=2, attn_dp_size=1)
    message = "requires PD prefill" if supported else "is not supported"
    with pytest.raises(ValueError, match=message):
        speculative_hook._handle_dspark(args)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
