"""Hybrid classification caches also support lightweight model-config views."""

import sys
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest

from sglang.srt.configs.bailing_hybrid import BailingHybridConfig, BailingMoeV3VLConfig
from sglang.srt.configs.hybrid_arch import hybrid_kda_config, hybrid_lightning_config
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize("schedule", [4, 1, [1, 0, 1, 0], [0, 0, 0, 0]])
@pytest.mark.parametrize("use_kda", [False, True])
def test_namespace_classification_is_cached(schedule, use_kda):
    text = BailingHybridConfig(
        num_hidden_layers=4,
        layer_group_size=schedule,
        short_conv_kernel_size=4 if use_kda else None,
    )
    config = SimpleNamespace(hf_config=text)
    classify = hybrid_kda_config if use_kda else hybrid_lightning_config
    expected = text if text.linear_layer_ids else None
    assert classify(config) is expected
    with patch.object(
        BailingHybridConfig,
        "linear_layer_ids",
        new_callable=PropertyMock,
        side_effect=AssertionError("classification rebuilt"),
    ):
        assert classify(config) is expected
        assert classify(config) is expected


def test_namespace_vl_target_and_nextn_have_independent_caches():
    wrapper = BailingMoeV3VLConfig(
        text_config=dict(
            num_hidden_layers=4, layer_group_size=4, short_conv_kernel_size=4
        )
    )
    target = SimpleNamespace(hf_config=wrapper)
    assert hybrid_kda_config(target) is wrapper.text_config
    draft = SimpleNamespace(hf_config=wrapper.get_nextn_config())
    assert hybrid_kda_config(draft) is None
    assert hybrid_kda_config(target) is wrapper.text_config


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
