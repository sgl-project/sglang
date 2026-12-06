"""Regression tests for sglang#54851.

`--attention-backend flashmla` on a non-MLA model (e.g. Qwen2.5) used to
crash at startup with an opaque `AttributeError: 'ModelConfig' object has
no attribute 'kv_lora_rank'`, because `create_flashmla_backend` had no
`use_mla_backend` guard while its sibling MLA backends (`trtllm_mla`,
`cutedsl_mla`) do. The factory must now reject non-MLA models with a
clear ValueError before any backend construction starts.

These tests are CPU-only: the guard raises before the backend classes are
constructed, so no flashinfer/CUDA is needed. The MLA paths are covered by
patching the backend classes and asserting the factory still dispatches
to them.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sglang.srt.layers.attention import attention_registry
from sglang.srt.layers.attention.attention_registry import create_flashmla_backend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _non_mla_runner():
    # A non-MLA model config has no kv_lora_rank / qk_nope_head_dim fields.
    return SimpleNamespace(
        use_mla_backend=False,
        model_config=SimpleNamespace(num_attention_heads=14),
    )


def _mla_runner():
    return SimpleNamespace(
        use_mla_backend=True,
        model_config=SimpleNamespace(num_attention_heads=14),
    )


def test_non_mla_model_rejected_with_clear_error():
    with pytest.raises(
        ValueError, match="flashmla backend can only be used with MLA models."
    ):
        create_flashmla_backend(_non_mla_runner())


def test_non_mla_model_rejected_on_sail_too(monkeypatch):
    # The guard must run before the Sail branch, so the Sail backend is
    # rejected for non-MLA models as well.
    monkeypatch.setattr(attention_registry, "_is_sail", True)
    with pytest.raises(
        ValueError, match="flashmla backend can only be used with MLA models."
    ):
        create_flashmla_backend(_non_mla_runner())


def test_mla_model_still_dispatched_to_flashmla_backend(monkeypatch):
    sentinel = Mock()
    monkeypatch.setattr(
        "sglang.srt.layers.attention.flashmla_backend.FlashMLABackend",
        Mock(return_value=sentinel),
    )
    assert create_flashmla_backend(_mla_runner()) is sentinel


def test_mla_model_on_sail_still_dispatched_to_sail_backend(monkeypatch):
    monkeypatch.setattr(attention_registry, "_is_sail", True)
    sentinel = Mock()
    monkeypatch.setattr(
        "sglang.srt.hardware_backend.sail.attention.flashmla_backend.SailFlashMLABackend",
        Mock(return_value=sentinel),
    )
    assert create_flashmla_backend(_mla_runner()) is sentinel
