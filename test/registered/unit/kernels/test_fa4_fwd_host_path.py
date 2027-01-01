"""Per-call host work of the FA4 forward: the compile-key config is cached
(upstream FA 9e034d47), and a compiled kernel already in memory is served by
the persistent JIT cache without touching storage."""

import sys
from dataclasses import fields, replace

import pytest

from sglang.kernels.jit import cute_aot_cache
from sglang.kernels.ops.attention.flash_attn.cute import interface
from sglang.kernels.ops.attention.flash_attn.cute.config import (
    FwdConfig,
    FwdHeuristicInputs,
    MlaFwdConfig,
    Sm90Registers,
    select_fwd_config,
    validate_fwd_config,
)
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


def _sm90_fwd_inputs(**changes) -> FwdHeuristicInputs:
    defaults = dict(
        device_arch=90,
        num_sms=78,
        dtype="torch.bfloat16",
        head_dim=128,
        head_dim_v=128,
        num_heads=32,
        num_heads_kv=32,
        batch_size=32,
        total_q=32,
        total_k=32 * 1024,
        max_seqlen_q=1,
        max_seqlen_k=1024,
        causal=True,
    )
    defaults.update(changes)
    return FwdHeuristicInputs(**defaults)


@pytest.mark.parametrize(
    ("changes", "expected_tile", "expected_rs"),
    [
        # Small packed_max_seqlen_q <= 64 routes to 1 MMA WG (tile_m=64) for head_dim <= 128.
        ({"max_seqlen_q": 1, "head_dim": 64, "head_dim_v": 64}, (64, 128), True),
        ({"max_seqlen_q": 64, "head_dim": 64, "head_dim_v": 64}, (64, 128), True),
        ({"max_seqlen_q": 65, "head_dim": 64, "head_dim_v": 64}, (192, 128), True),
        (
            {"max_seqlen_q": 8, "head_dim": 96, "head_dim_v": 96, "causal": True},
            (64, 128),
            True,
        ),
        (
            {"max_seqlen_q": 8, "head_dim": 96, "head_dim_v": 96, "causal": False},
            (64, 144),
            True,
        ),
        (
            {"max_seqlen_q": 65, "head_dim": 96, "head_dim_v": 96, "causal": False},
            (192, 144),
            False,
        ),
        ({"max_seqlen_q": 1}, (64, 128), True),
        ({"max_seqlen_q": 64}, (64, 128), True),
        ({"max_seqlen_q": 65}, (128, 128), True),
        # Head dims above 128 stay on their existing tile selection.
        ({"max_seqlen_q": 8, "head_dim": 192, "head_dim_v": 128}, (128, 128), True),
        ({"max_seqlen_q": 8, "head_dim": 256, "head_dim_v": 256}, (128, 80), True),
        ({"max_seqlen_q": 8, "head_dim": 512, "head_dim_v": 512}, (64, 64), False),
        # PackGQA multiplies max_seqlen_q by qhead_per_kvhead: boundary is at 64 packed rows.
        ({"num_heads": 32, "num_heads_kv": 8, "max_seqlen_q": 16}, (64, 128), True),
        ({"num_heads": 32, "num_heads_kv": 8, "max_seqlen_q": 17}, (128, 128), True),
        ({"num_heads": 32, "num_heads_kv": 4, "max_seqlen_q": 8}, (64, 128), True),
        ({"num_heads": 32, "num_heads_kv": 4, "max_seqlen_q": 9}, (128, 128), True),
        # Unpacked GQA checks unpacked max_seqlen_q.
        (
            {"num_heads": 32, "num_heads_kv": 4, "pack_gqa": False, "max_seqlen_q": 16},
            (64, 128),
            True,
        ),
        # Varlen + paged KV (non-TMA page_size=1/64 and TMA page_size=128) route cleanly.
        (
            {
                "num_heads": 32,
                "num_heads_kv": 4,
                "batch_size": 128,
                "total_q": 1024,
                "max_seqlen_q": 8,
                "has_cu_seqlens_q": True,
                "has_seqused_k": True,
                "page_size": 1,
            },
            (64, 128),
            True,
        ),
        (
            {
                "num_heads": 32,
                "num_heads_kv": 4,
                "batch_size": 128,
                "total_q": 1024,
                "max_seqlen_q": 8,
                "has_cu_seqlens_q": True,
                "has_seqused_k": True,
                "page_size": 128,
            },
            (64, 128),
            True,
        ),
        # Block sparsity keeps its standard tile_m so implicit mask block shapes stay intact.
        ({"max_seqlen_q": 8, "use_block_sparsity": True}, (128, 128), True),
        # Explicit tile_m request still overrides the small-q heuristic.
        ({"max_seqlen_q": 8, "requested_tile_m": 128}, (128, 128), True),
    ],
)
def test_sm90_small_packed_q_selects_tile_m_64(changes, expected_tile, expected_rs):
    inputs = _sm90_fwd_inputs(**changes)
    config = select_fwd_config(inputs)

    assert (config.tile_m, config.tile_n) == expected_tile
    assert config.mma_pv_is_rs is expected_rs
    assert config.intra_wg_overlap is True
    if config.tile_m == 64 and inputs.head_dim <= 128:
        assert config.registers == Sm90Registers(mma=256, producer=56)
    validate_fwd_config(config, inputs)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
