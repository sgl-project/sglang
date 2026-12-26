"""DFlash draft layer causality: is_causal, then dflash_config.causal, then the layer default."""

import sys
from unittest.mock import patch

import pytest
from transformers import PretrainedConfig

from sglang.srt.layers.attention import triton_draft_hip
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.models.dflash import _get_dflash_layer_attention_params
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CAUSAL = AttentionType.DECODER
BIDIRECTIONAL = AttentionType.ENCODER_ONLY
_UNSET = object()


def _draft_config(
    *,
    is_causal=_UNSET,
    dflash_causal=_UNSET,
    layer_types=("full_attention", "sliding_attention"),
    attention_mode="gqa",
) -> PretrainedConfig:
    dflash_config = {
        "mask_token_id": 0,
        "target_layer_ids": [1],
        "attention_mode": attention_mode,
    }
    if dflash_causal is not _UNSET:
        dflash_config["causal"] = dflash_causal
    fields = dict(num_hidden_layers=2, sliding_window=8, dflash_config=dflash_config)
    if layer_types is not None:
        fields["layer_types"] = list(layer_types)
    if is_causal is not _UNSET:
        fields["is_causal"] = is_causal
    return PretrainedConfig(**fields)


def _attention_types(config) -> list:
    return [_get_dflash_layer_attention_params(config, i)[1] for i in range(2)]


@pytest.mark.parametrize(
    "is_causal, dflash_causal, expected",
    [
        # Neither declared: full layers bidirectional, sliding layers causal.
        (_UNSET, _UNSET, [BIDIRECTIONAL, CAUSAL]),
        # dflash_config.causal alone applies to every layer.
        (_UNSET, False, [BIDIRECTIONAL, BIDIRECTIONAL]),
        (_UNSET, True, [CAUSAL, CAUSAL]),
        # is_causal wins over dflash_config.causal.
        (True, False, [CAUSAL, CAUSAL]),
        (False, True, [BIDIRECTIONAL, BIDIRECTIONAL]),
        (False, _UNSET, [BIDIRECTIONAL, BIDIRECTIONAL]),
    ],
    ids=[
        "layer-defaults",
        "dflash-noncausal",
        "dflash-causal",
        "is_causal-over-dflash-noncausal",
        "is_noncausal-over-dflash-causal",
        "is_noncausal-only",
    ],
)
def test_layer_causality_precedence(is_causal, dflash_causal, expected):
    config = _draft_config(is_causal=is_causal, dflash_causal=dflash_causal)
    assert _attention_types(config) == expected


def test_sliding_window_is_kept_when_dflash_config_makes_layer_bidirectional():
    config = _draft_config(dflash_causal=False)
    assert _get_dflash_layer_attention_params(config, 1) == (7, BIDIRECTIONAL)


@pytest.mark.parametrize(
    "is_causal, dflash_causal, expected",
    [
        (_UNSET, _UNSET, BIDIRECTIONAL),
        (_UNSET, True, CAUSAL),
        (True, False, CAUSAL),
        (False, True, BIDIRECTIONAL),
    ],
    ids=[
        "default",
        "dflash-causal",
        "is_causal-over-dflash-noncausal",
        "is_noncausal-over-dflash-causal",
    ],
)
def test_draft_without_layer_types_honors_declared_causality(
    is_causal, dflash_causal, expected
):
    config = _draft_config(
        is_causal=is_causal, dflash_causal=dflash_causal, layer_types=None
    )
    assert _get_dflash_layer_attention_params(config, 0) == (-1, expected)


def _check_dcp_mla_draft(*, is_causal=_UNSET, dflash_causal=_UNSET):
    config = _draft_config(
        is_causal=is_causal,
        dflash_causal=dflash_causal,
        layer_types=("sliding_attention", "sliding_attention"),
        attention_mode="mla",
    )
    with patch.object(triton_draft_hip, "use_aiter", return_value=True):
        triton_draft_hip.check_dcp_mla_draft(config)


@pytest.mark.parametrize(
    "is_causal, dflash_causal",
    [(False, _UNSET), (_UNSET, False), (False, True)],
    ids=["is_noncausal", "dflash-noncausal", "is_noncausal-over-dflash-causal"],
)
def test_dcp_mla_draft_check_rejects_a_noncausal_draft(is_causal, dflash_causal):
    with pytest.raises(ValueError, match="non-causal"):
        _check_dcp_mla_draft(is_causal=is_causal, dflash_causal=dflash_causal)


@pytest.mark.parametrize(
    "is_causal, dflash_causal",
    [(_UNSET, _UNSET), (_UNSET, True), (True, False)],
    ids=["layer-defaults", "dflash-causal", "is_causal-over-dflash-noncausal"],
)
def test_dcp_mla_draft_check_accepts_a_causal_draft(is_causal, dflash_causal):
    _check_dcp_mla_draft(is_causal=is_causal, dflash_causal=dflash_causal)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
