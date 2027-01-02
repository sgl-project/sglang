"""Regression tests: config fields override a registered accelerator profile."""

from dataclasses import asdict
from unittest.mock import patch

import pytest
from sglang_simulator.simulation.manager.config import ConfigManager
from sglang_simulator.spec import AcceleratorInfo

H20 = "NVIDIA H20"


def _resolve(accelerator: dict) -> AcceleratorInfo:
    config = {"platform": {"accelerator": accelerator}}
    with patch.object(ConfigManager, "_raw_config", config):
        return ConfigManager.get_accelerator_info()


def _h20_fields(**changes) -> dict:
    # Compare fields, since AcceleratorInfo.__eq__ compares only names.
    fields = asdict(AcceleratorInfo.list_all_hws()[H20.upper()])
    # An alias keeps its name: the AISimulate predictor looks it up.
    return {**fields, "name": "h20_sxm", **changes}


def test_name_only_keeps_the_registered_profile():
    hw = _resolve({"name": "h20_sxm"})

    assert asdict(hw) == _h20_fields()


def test_name_and_one_field_overrides_that_field():
    hw = _resolve({"name": "h20_sxm", "hbm_capacity_gb": 141})

    assert hw.hbm_capacity_gb == 141


def test_fields_not_overridden_keep_the_profile_values():
    hw = _resolve(
        {"name": "h20_sxm", "hbm_capacity_gb": 141, "tflops": {"FP8_TENSOR": 300}}
    )

    tflops = {**_h20_fields()["tflops"], "FP8_TENSOR": 300}
    assert asdict(hw) == _h20_fields(hbm_capacity_gb=141, tflops=tflops)
    # A null field or tflops entry is unset, not an override.
    unset = _resolve(
        {"name": "h20_sxm", "hbm_capacity_gb": None, "tflops": {"FP32": None}}
    )
    assert asdict(unset) == _h20_fields()


def test_a_misspelled_field_is_rejected():
    with pytest.raises(ValueError, match=r"\['hbm_capacity'\]"):
        _resolve({"name": "h20_sxm", "hbm_capacity": 141})


def test_tflops_that_is_not_a_mapping_is_rejected():
    with pytest.raises(ValueError, match="tflops must map data types"):
        _resolve({"name": "h20_sxm", "tflops": 5})


@pytest.mark.parametrize("name", [H20, "h20_sxm"])
def test_the_result_never_aliases_the_registered_profile(name):
    before = _h20_fields()
    hw = _resolve({"name": name, "hbm_capacity_gb": 141})
    hw.tflops["BF16_TENSOR"] = 1
    hw.device_alias.append("changed")

    assert _h20_fields() == before


def test_an_unregistered_name_takes_only_its_config_fields():
    hw = _resolve({"name": "custom_npu", "hbm_capacity_gb": 64})

    assert hw.name == "custom_npu"
    assert hw.hbm_capacity_gb == 64
    # No made-up default: KV transfer then requires an explicit bandwidth.
    assert hw.inter_node_bandwidth_gb is None
    assert hw.hbm_bandwidth_gb is None
