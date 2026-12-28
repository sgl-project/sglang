import sys
from unittest.mock import patch

import pytest

from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class CustomPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT
    device_name = "custom"


class DFlashPlatform(CustomPlatform):
    def supports_dflash(self):
        return True


@pytest.mark.parametrize(
    ("platform", "expected_error"),
    [
        (CustomPlatform(), "DFLASH speculative decoding is not supported"),
        (DFlashPlatform(), "DFLASH speculative decoding requires setting"),
    ],
)
def test_dflash_platform_validation(platform, expected_error):
    # Only an opted-in platform should reach draft-model validation.
    args = ServerArgs(
        model_path="dummy",
        device=platform.device_name,
        speculative_algorithm="DFLASH",
        attn_dp_size=1,
    )
    with (
        patch("sglang.srt.arg_groups.speculative_hook.current_platform", platform),
        pytest.raises(ValueError, match=expected_error),
    ):
        handle_speculative_decoding(args)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
