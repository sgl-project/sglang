# SPDX-License-Identifier: Apache-2.0
"""Exercise the real MAGI-2 Cache-DiT adapter with small CPU blocks."""

import pytest
import torch

from sglang.multimodal_gen.runtime.cache.magi2_cache import release_cache_step_buffers
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_denoising import (
    Magi2BaseDenoisingStage,
)

_HIDDEN = 16
_NUM_BLOCKS = 6
_S5_CALLS = [16, 16, 11, 11, 16, 16]


class _Block(torch.nn.Module):
    def __init__(self, layer_idx):
        super().__init__()
        self.lin = torch.nn.Linear(_HIDDEN, _HIDDEN, bias=False)
        self.layer_idx = layer_idx
        self.attention = torch.nn.Identity()

    def forward(self, hidden_states):
        return self.lin(hidden_states)


class Magi2BaseDiT(torch.nn.Module):
    """Class name routes to the real MAGI-2 cache-dit adapter."""

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(_Block(i) for i in range(_NUM_BLOCKS))
        self.group = None
        self.size = 1

    def forward(self, hidden_states):
        for block in self.blocks:
            hidden_states = hidden_states + block(hidden_states)
        return hidden_states


def _batch(*, enable_cache_dit, cache_dit_params=None):
    from types import SimpleNamespace

    sampling_params = SimpleNamespace(
        enable_cache_dit=enable_cache_dit,
        cache_dit_params=cache_dit_params,
        quality="high",
    )
    return SimpleNamespace(sampling_params=sampling_params, is_warmup=False)


def _request(stage, *, steps=16, cache_dit_params=None, enable_cache_dit=True):
    """Count block calls across the request. Cache hits skip the middle blocks."""
    model = stage.transformer
    computed = []
    handles = [
        block.register_forward_hook(
            lambda mod, args, out: computed.append(mod.layer_idx)
        )
        for block in model.blocks
    ]
    hidden = torch.randn(8, _HIDDEN)
    try:
        stage._maybe_enable_cache_dit(
            steps,
            _batch(
                enable_cache_dit=enable_cache_dit, cache_dit_params=cache_dit_params
            ),
        )
        for _ in range(steps):
            model(hidden)
    finally:
        for handle in handles:
            handle.remove()
        release_cache_step_buffers(model)
    return [computed.count(i) for i in range(_NUM_BLOCKS)]


def _fresh_stage():
    return Magi2BaseDenoisingStage(Magi2BaseDiT())


def test_magi2_preset_at_other_step_counts_is_rejected(srt_runtime):
    stage = _fresh_stage()
    for preset in ("magi2_s5", "magi2_s4", "magi2_s7", "fast", "balanced"):
        with pytest.raises(ValueError, match="applies to a 16-step request"):
            stage._maybe_enable_cache_dit(
                100,
                _batch(enable_cache_dit=True, cache_dit_params={"scm_preset": preset}),
            )
    assert not stage._cache_dit_enabled


def test_magi2_preset_rejected_on_refresh_keeps_server_healthy(srt_runtime):
    stage = _fresh_stage()
    preset = {"scm_preset": "magi2_s5"}
    assert _request(stage, cache_dit_params=preset) == _S5_CALLS
    with pytest.raises(ValueError, match="'magi2_s5' applies to a 16-step request"):
        stage._maybe_enable_cache_dit(
            100, _batch(enable_cache_dit=True, cache_dit_params=preset)
        )
    assert _request(stage, cache_dit_params=preset) == _S5_CALLS


@pytest.mark.parametrize(
    "preset,expected_middle",
    [
        ({"scm_preset": "magi2_s5"}, 11),
        # The default equals W8-S5 when no threshold or schedule is overridden.
        ({}, 11),
        ({"scm_preset": "magi2_s4"}, 12),
        ({"scm_preset": "fast"}, 10),
        ({"scm_preset": "magi2_s7_ultra"}, 9),
    ],
)
def test_magi2_preset_schedule_matches_request(srt_runtime, preset, expected_middle):
    """Each preset skips exactly its own steps on a fresh mount."""
    stage = _fresh_stage()
    calls = _request(stage, cache_dit_params=preset or None)
    assert calls == [16, 16, expected_middle, expected_middle, 16, 16]


def test_magi2_consecutive_requests_follow_their_own_schedule(srt_runtime):
    stage = _fresh_stage()
    for preset, middle in [
        ("magi2_s5", 11),
        (None, 11),
        ("magi2_s4", 12),
        ("fast", 10),
        ("magi2_s5", 11),
    ]:
        params = {"scm_preset": preset} if preset else None
        calls = _request(stage, cache_dit_params=params)
        assert calls == [16, 16, middle, middle, 16, 16]


def test_magi2_threshold_only_request_does_not_inherit_a_schedule(srt_runtime):
    stage = _fresh_stage()
    assert _request(stage, cache_dit_params={"scm_preset": "magi2_s5"}) == _S5_CALLS
    threshold_only = {"residual_diff_threshold": 0.4}
    after_preset = _request(stage, cache_dit_params=threshold_only)
    assert after_preset == _request(_fresh_stage(), cache_dit_params=threshold_only)
    assert after_preset[2] != 11


def test_magi2_cache_toggle_off_and_on_restores_the_schedule(srt_runtime):
    stage = _fresh_stage()
    preset = {"scm_preset": "magi2_s5"}
    assert _request(stage, cache_dit_params=preset) == _S5_CALLS
    assert stage._cache_dit_enabled
    assert _request(stage, enable_cache_dit=False) == [16] * _NUM_BLOCKS
    assert not stage._cache_dit_enabled
    assert _request(stage, cache_dit_params=preset) == _S5_CALLS
    assert stage._cache_dit_enabled


def test_magi2_default_mask_expires_when_step_count_changes(srt_runtime):
    stage = _fresh_stage()
    assert _request(stage) == _S5_CALLS
    _request(stage, steps=24)
    contexts = stage.transformer._context_manager._cached_context_manager
    assert contexts
    for context in contexts.values():
        assert context.cache_config.steps_computation_mask is None
    assert _request(stage) == _S5_CALLS


def test_magi2_request_disables_server_adaptive_rdt(srt_runtime, monkeypatch):
    monkeypatch.setenv("SGLANG_CACHE_DIT_ADAPTIVE_RDT", "1")
    stage = _fresh_stage()
    _request(
        stage,
        cache_dit_params={"enable_adaptive_rdt": False, "residual_diff_threshold": 0.4},
    )
    assert not hasattr(stage.transformer, "_adaptive_rdt")


def test_custom_bins_override_server_preset(srt_runtime, monkeypatch):
    monkeypatch.setenv("SGLANG_CACHE_DIT_SCM_PRESET", "magi2_s5")
    bins = {"scm_compute_bins": [12, 8], "scm_cache_bins": [4], "scm_policy": "static"}
    calls = _request(_fresh_stage(), steps=24, cache_dit_params=bins)
    assert calls == [24, 24, 20, 20, 24, 24]
