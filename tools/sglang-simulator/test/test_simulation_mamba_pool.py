import os

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# Class hooks bind when the class is built, so install them before SGLang's
# memory pool modules are imported in this process.
from sglang_simulator.simulation.sglang.hook_bootstrap import install_simulator_hooks

install_simulator_hooks()

from sglang.srt.configs.mamba_utils import (  # noqa: E402
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.mem_cache.memory_pool import MambaPool  # noqa: E402
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost  # noqa: E402

NUM_SLOTS = 8


def qwen35_35b_a3b_cache_params() -> Mamba2CacheParams:
    # Gated DeltaNet geometry of Qwen3.5-35B-A3B at TP=1: 30 linear-attention layers.
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=32 * 128,
        n_groups=16,
        num_heads=32,
        head_dim=128,
        state_size=128,
        conv_kernel=4,
    )
    return Mamba2CacheParams(
        shape=shape,
        layers=list(range(30)),
        dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32),
    )


@pytest.fixture(scope="module")
def mamba_pool():
    params = qwen35_35b_a3b_cache_params()
    pool = MambaPool(
        size=NUM_SLOTS,
        spec_state_size=0,
        cache_params=params,
        mamba_layer_ids=params.layers,
        device="cpu",
    )
    return params, pool


def test_mamba_pool_payload_is_compacted(mamba_pool):
    """Hybrid GDN state must not be allocated at full size; it OOMed small hosts."""
    params, pool = mamba_pool
    state = pool.mamba_cache
    physical_bytes = sum(
        t.numel() * t.element_size() for t in [*state.conv, state.temporal]
    )
    # A real run would hold ~0.5 GB here; the simulator must not allocate it.
    assert physical_bytes < 1 << 20
    assert state.temporal.shape[:2] == (len(params.layers), NUM_SLOTS + 1)


def test_mamba_pool_reports_logical_size(mamba_pool):
    """Compaction must not shrink the device bytes HiCache splits its host budget by."""
    params, pool = mamba_pool
    assert pool.get_kv_size_bytes() == params.mamba_cache_per_req * (NUM_SLOTS + 1)


def test_mamba_host_pool_sizes_from_logical_state(mamba_pool):
    """Host slot count and transfer bytes must use real per-slot state sizes."""
    params, pool = mamba_pool
    (info,) = pool.get_device_pool_infos()
    host_pool = MambaPoolHost(
        info.buffer_info,
        host_to_device_ratio=2.0,
        host_size=0,
        device_capacity=NUM_SLOTS,
        device="cpu",
        pin_memory=False,
        layout="page_first",
    )
    assert host_pool.get_size_per_token() == params.mamba_cache_per_req
    assert host_pool.size >= 2 * NUM_SLOTS
