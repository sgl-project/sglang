from sglang.srt.fault_tolerance import constants


def test_ft_command_names_match_wire_protocol():
    assert constants.FT_OPERATION_RETRY == "retry"
    assert constants.FT_OPERATION_SCALE_DOWN == "scale_down"
    assert constants.FT_OPERATION_SCALE_DOWN_PREPARE == "scale_down_prepare"
