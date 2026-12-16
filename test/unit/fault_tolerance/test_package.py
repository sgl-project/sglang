from sglang.srt import fault_tolerance


def test_fault_tolerance_is_an_installed_package():
    assert fault_tolerance.__file__ is not None
