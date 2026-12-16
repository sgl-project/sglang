import pytest
from sglang.srt.fault_tolerance.utils import is_fault_tolerance_enabled
from sglang.srt.runtime_context import get_context


@pytest.mark.parametrize("enabled", [False, True])
def test_ft_flag_follows_runtime_config(enabled):
    with get_context().override_server_args(enable_fault_tolerance=enabled):
        assert is_fault_tolerance_enabled() is enabled
