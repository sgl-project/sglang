"""Mamba state slots must be priced at the simulated attention-TP width."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SGLANG_ROOT = Path(__file__).parents[3]
if str(SGLANG_ROOT) not in sys.path:
    sys.path.insert(0, str(SGLANG_ROOT))

pytest.importorskip("torch")

from sglang.srt.configs import mamba_utils  # noqa: E402
from sglang.srt.runtime_context import get_parallel  # noqa: E402

from sglang_simulator.simulation.manager import ConfigManager  # noqa: E402
from sglang_simulator.simulation.sglang import utils as sim_utils  # noqa: E402


class _FakeMamba2Config:
    """Mirrors the model-side ``mamba2_cache_params`` properties (Mamba2/SSM)."""

    @property
    def mamba2_cache_params(self):
        shape = mamba_utils.Mamba2StateShape.create(
            tp_world_size=get_parallel().attn_tp_size,
            intermediate_size=256,
            n_groups=8,
            num_heads=16,
            head_dim=8,
            state_size=8,
            conv_kernel=4,
        )
        return mamba_utils.Mamba2CacheParams(shape=shape, layers=[0, 1])


class _FakeKimiLinearConfig:
    """Mirrors the model-side ``mamba2_cache_params`` properties (KDA)."""

    @property
    def mamba2_cache_params(self):
        shape = mamba_utils.KimiLinearStateShape.create(
            tp_world_size=get_parallel().attn_tp_size,
            num_heads=16,
            head_dim=8,
            conv_kernel_size=4,
        )
        return mamba_utils.KimiLinearCacheParams(shape=shape, layers=[0])


@pytest.fixture(autouse=True)
def _restore_shape_factories():
    originals = {}
    for cls_name in ("Mamba2StateShape", "KimiLinearStateShape"):
        cls = getattr(mamba_utils, cls_name)
        originals[cls] = {
            name: getattr(cls, name)
            for name in ("create", "create_full_rank")
            if hasattr(cls, name)
        }
    with get_parallel().override(attn_tp_size=1):
        yield
    for cls, factories in originals.items():
        for name, factory in factories.items():
            setattr(cls, name, staticmethod(factory))


@pytest.mark.parametrize("config_cls", [_FakeMamba2Config, _FakeKimiLinearConfig])
def test_prices_state_at_simulated_attn_tp(config_cls):
    config = config_cls()
    tp1_bytes = config.mamba2_cache_params.mamba_cache_per_req

    sim_utils.price_mamba_state_at_attn_tp(8)
    # Repeated calls keep the first width and do not nest wrappers.
    sim_utils.price_mamba_state_at_attn_tp(16)

    assert config.mamba2_cache_params.mamba_cache_per_req == pytest.approx(
        tp1_bytes / 8
    )


def test_noop_at_or_below_tp1():
    config = _FakeMamba2Config()
    tp1_bytes = config.mamba2_cache_params.mamba_cache_per_req

    sim_utils.price_mamba_state_at_attn_tp(1)

    assert getattr(
        mamba_utils.Mamba2StateShape.create, "_sim_attn_tp_size", None
    ) is None
    assert config.mamba2_cache_params.mamba_cache_per_req == tp1_bytes


def test_resolve_scheduler_config_applies_external_overrides(
    tmp_path, monkeypatch
):
    sim_config = {
        "scheduler": {
            "tp_size": 8,
            "ep_size": 8,
            "data_type": "FP8",
            "kv_cache_data_type": "FP8",
            "page_size": 1,
        }
    }
    config_path = tmp_path / "sim_config.json"
    config_path.write_text(json.dumps(sim_config), encoding="utf-8")
    monkeypatch.setenv("SGLANG_SIMULATOR_CONFIG_PATH", str(config_path))

    saved = ConfigManager._scheduler_config
    ConfigManager._scheduler_config = None
    try:
        resolved = sim_utils.resolve_scheduler_config(
            SimpleNamespace(
                tp_size=1,
                ep_size=1,
                dp_size=1,
                pp_size=1,
                page_size=1,
                dtype="bfloat16",
                kv_cache_dtype="bfloat16",
                mem_fraction_static=0.9,
                max_total_tokens=None,
                swa_full_tokens_ratio=None,
                kv_bytes_per_token_per_gpu=None,
                hicache_ratio=None,
                enable_hierarchical_cache=False,
                cp_style="none",
            )
        )
    finally:
        ConfigManager._scheduler_config = saved

    assert resolved.tp_size == 8
    assert resolved.ep_size == 8
    assert resolved.attn_tp_size == 8
