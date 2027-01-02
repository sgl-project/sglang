"""Per-call host work of the FA4 forward: the compile-key config is cached
(upstream FA 9e034d47), and a compiled kernel already in memory is served by
the persistent JIT cache without touching storage."""

import sys
from dataclasses import fields, replace

import pytest

from sglang.kernels.jit import cute_aot_cache
from sglang.kernels.ops.attention.flash_attn.cute import interface
from sglang.kernels.ops.attention.flash_attn.cute.config import FwdConfig, MlaFwdConfig
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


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


@pytest.mark.parametrize(
    "total_mblocks, num_sms, num_n_blocks, max_splits, expected",
    [
        # Very short KV spans (<= 4 tiles) or empty batch never split.
        (0, 78, 64, 128, 1),
        (32, 78, 4, 128, 1),
        # Single-wave fill when total_mblocks * 2 <= num_sms (even at <= 32 KV tiles).
        (32, 78, 32, 128, 2),
        (16, 78, 64, 128, 4),
        # Partial-wave occupancy on H20 (78 SMs) and H100 (132 SMs): split to fill waves.
        (48, 78, 64, 128, 3),
        (96, 78, 64, 128, 3),
        (80, 132, 64, 128, 3),
        # Near-full wave stays unsplit (avoids combine overhead).
        (64, 78, 64, 128, 1),
        (128, 132, 64, 128, 1),
    ],
)
def test_num_splits_heuristic_sm90_decode(
    total_mblocks, num_sms, num_n_blocks, max_splits, expected
):
    from sglang.kernels.ops.attention.flash_attn.cute.config import (
        num_splits_heuristic_sm90_decode,
    )

    assert (
        num_splits_heuristic_sm90_decode(
            total_mblocks, num_sms, num_n_blocks, max_splits
        )
        == expected
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
