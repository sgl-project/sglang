"""Per-call host work of the FA4 forward: the compile-key config is cached
(upstream FA 9e034d47), and a compiled kernel already in memory is served by
the persistent JIT cache without touching storage."""

from dataclasses import fields, replace

import pytest

from sglang.kernels.jit import cute_aot_cache
from sglang.kernels.ops.attention.flash_attn.cute import interface
from sglang.kernels.ops.attention.flash_attn.cute.config import FwdConfig, MlaFwdConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _fwd_config(**changes):
    values = {f.name: False if "bool" in str(f.type) else 0 for f in fields(FwdConfig)}
    values.update(device_capacity=100, tile_m=128, tile_n=128, q_stage=2)
    values.update(changes)
    return FwdConfig(**values)


@pytest.mark.parametrize(
    "config, changes",
    [
        (_fwd_config(num_splits=1), {}),
        (_fwd_config(num_splits=4), {"num_splits": 2}),
        (
            _fwd_config(num_splits=1, use_dynamic_varlen=True),
            {"use_dynamic_varlen": False},
        ),
        (
            MlaFwdConfig(
                kernel="2cta",
                tile_m=128,
                tile_n=128,
                q_stage=1,
                num_splits=4,
                pack_gqa=False,
                use_clc_scheduler=False,
                s_ahead=False,
            ),
            {"tile_m": 0, "q_stage": 0, "num_splits": 2},
        ),
    ],
    ids=["base", "split", "dynamic_varlen", "mla"],
)
def test_fwd_codegen_config_is_cached(config, changes):
    key_config = interface.fwd_codegen_config(config)
    assert key_config == replace(config, **changes)
    assert interface.fwd_codegen_config(config) is key_config


def test_persistent_cache_memory_hit_skips_storage(tmp_path, monkeypatch):
    cache = cute_aot_cache.JITPersistentCache(tmp_path)
    fn = object()
    cache.cache[("key",)] = fn

    def no_storage(key):
        raise AssertionError("an in-memory hit must not read storage")

    monkeypatch.setattr(cache, "_try_load_from_storage", no_storage)
    assert cache[("key",)] is fn
    assert ("key",) in cache
