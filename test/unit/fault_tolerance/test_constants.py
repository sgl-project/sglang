from sglang.srt.fault_tolerance import constants as ft


def test_ft_command_names_match_wire_protocol():
    for op in ("pause", "retry_prepare", "retry", "scale_down_prepare", "scale_down"):
        assert getattr(ft, f"FT_OPERATION_{op.upper()}") == op
