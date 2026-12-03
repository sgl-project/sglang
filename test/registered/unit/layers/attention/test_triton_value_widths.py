import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.entrypoints.engine import Engine
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.mem_cache.kv.layout.mla import MLAView
from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MHATokenToKVPool,
    MiniMaxSparseKVPool,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_triton_backend(
    *,
    window_sub_pools=(),
    use_mla=False,
    sliding_window_size=None,
):
    backend = TritonAttnBackend.__new__(TritonAttnBackend)
    backend.runner_ids = SimpleNamespace(window_sub_pools=window_sub_pools)
    backend.use_mla = use_mla
    backend.sliding_window_size = sliding_window_size
    backend.window_lengths = {}
    return backend


def _make_model_runner(pool, *, v_head_dim=128, swa_v_head_dim=None):
    model_config = SimpleNamespace(
        v_head_dim=v_head_dim,
        swa_v_head_dim=v_head_dim if swa_v_head_dim is None else swa_v_head_dim,
    )
    return SimpleNamespace(model_config=model_config, token_to_kv_pool=pool)


def test_engine_rejects_encoder_only_before_launching_subprocesses():
    with (
        patch("sglang.srt.entrypoints.engine.load_plugins"),
        patch("sglang.srt.entrypoints.engine.atexit.register") as mock_atexit,
        patch.object(Engine, "_launch_subprocesses") as mock_launch,
    ):
        with pytest.raises(ValueError, match="encoder_only=True"):
            Engine(model_path="dummy/model", encoder_only=True)
        mock_atexit.assert_not_called()
        mock_launch.assert_not_called()

        server_args = ServerArgs(model_path="dummy/model", encoder_only=True)
        with pytest.raises(ValueError, match="launch_server --encoder-only"):
            Engine(server_args=server_args)
        mock_atexit.assert_not_called()
        mock_launch.assert_not_called()


def test_hybrid_linear_kv_pool_zero_full_layers_get_v_head_dim():
    mha_pool = HybridLinearKVPool(
        size=16,
        dtype=torch.bfloat16,
        page_size=1,
        head_num=2,
        head_dim=256,
        full_attention_layer_ids=[],
        device="cpu",
        mamba_pool=None,
        enable_memory_saver=False,
    )
    assert mha_pool.full_kv_pool.v_buffer == []
    assert mha_pool.get_v_head_dim() == 256

    mla_pool = HybridLinearKVPool(
        size=16,
        dtype=torch.bfloat16,
        page_size=1,
        head_num=1,
        head_dim=576,
        full_attention_layer_ids=[],
        device="cpu",
        mamba_pool=None,
        enable_memory_saver=False,
        use_mla=True,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    assert mla_pool.full_kv_pool.kv_buffer == []
    assert mla_pool.get_v_head_dim() == 512

    nonempty_pool = HybridLinearKVPool(
        size=16,
        dtype=torch.bfloat16,
        page_size=1,
        head_num=2,
        head_dim=256,
        full_attention_layer_ids=[3, 7],
        device="cpu",
        mamba_pool=None,
        enable_memory_saver=False,
    )
    assert nonempty_pool.get_v_head_dim() == 256


def test_triton_value_widths_encoder_only_hybrid_linear_pool():
    pool = HybridLinearKVPool(
        size=16,
        dtype=torch.bfloat16,
        page_size=1,
        head_num=2,
        head_dim=256,
        full_attention_layer_ids=[],
        device="cpu",
        mamba_pool=None,
        enable_memory_saver=False,
    )
    backend = _make_triton_backend()
    runner = _make_model_runner(pool, v_head_dim=256)

    with patch(
        "sglang.srt.layers.attention.triton_backend.mambaish_config",
        return_value=SimpleNamespace(full_attention_layer_ids=[3, 7]),
    ):
        assert backend._value_widths(runner) == (256, ())


def test_triton_value_widths_encoder_only_mha_and_mla_pools():
    mha_pool = MHATokenToKVPool(
        size=16,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=128,
        v_head_dim=192,
        layer_num=0,
        device="cpu",
        enable_memory_saver=False,
    )
    assert mha_pool.v_buffer == []
    backend = _make_triton_backend()
    runner = _make_model_runner(mha_pool, v_head_dim=192)
    with patch(
        "sglang.srt.layers.attention.triton_backend.mambaish_config",
        return_value=None,
    ):
        assert backend._value_widths(runner) == (192, ())

    mla_pool = MLATokenToKVPool(
        size=16,
        page_size=1,
        dtype=torch.bfloat16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        layer_num=0,
        device="cpu",
        enable_memory_saver=False,
    )
    assert mla_pool.kv_buffer == []
    mla_backend = _make_triton_backend(use_mla=True)
    mla_runner = _make_model_runner(mla_pool, v_head_dim=128)
    with patch(
        "sglang.srt.layers.attention.triton_backend.mambaish_config",
        return_value=None,
    ):
        assert mla_backend._value_widths(mla_runner) == (512, ())


def test_triton_value_widths_preserves_populated_swa_first_mla_pool():
    swa_mla_pool = SWAKVPool(
        size=16,
        size_swa=16,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=576,
        swa_attention_layer_ids=[0],
        full_attention_layer_ids=[1],
        device="cpu",
        full_kv_pool_class=MLATokenToKVPool,
        swa_kv_pool_class=MLATokenToKVPool,
        full_kv_pool_kwargs={
            "page_size": 1,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "device": "cpu",
            "enable_memory_saver": False,
        },
        swa_kv_pool_kwargs={
            "page_size": 1,
            "kv_lora_rank": 256,
            "qk_rope_head_dim": 64,
            "device": "cpu",
            "enable_memory_saver": False,
        },
        enable_memory_saver=False,
    )
    assert swa_mla_pool.start_layer == 0
    assert swa_mla_pool.get_v_head_dim() == 512

    backend = _make_triton_backend(use_mla=True, sliding_window_size=128)
    runner = _make_model_runner(swa_mla_pool, v_head_dim=128, swa_v_head_dim=128)
    with patch(
        "sglang.srt.layers.attention.triton_backend.mambaish_config",
        return_value=None,
    ):
        assert backend._value_widths(runner) == (256, ())


def test_zero_layer_swa_and_minimax_pools_get_v_head_dim():
    swa_pool = SWAKVPool(
        size=16,
        size_swa=16,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=128,
        swa_attention_layer_ids=[],
        full_attention_layer_ids=[],
        device="cpu",
        enable_memory_saver=False,
    )
    assert swa_pool.full_kv_pool.v_buffer == []
    assert swa_pool.swa_kv_pool.v_buffer == []
    assert swa_pool.get_v_head_dim() == 128

    minimax_pool = MiniMaxSparseKVPool(
        size=16,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=128,
        idx_head_dim=64,
        dense_layer_ids=[],
        sparse_layer_ids=[],
        device="cpu",
        enable_memory_saver=False,
        start_layer=0,
        end_layer=0,
    )
    assert minimax_pool.main_pool.v_buffer == []
    assert minimax_pool.get_v_head_dim() == 128


def test_routed_kv_cache_and_mla_view_zero_layer_get_v_head_dim():
    mla_view = MLAView.__new__(MLAView)
    mla_view.kv_lora_rank = 512
    mla_view.kv_buffer = []
    mla_view.layer_num = 0
    mla_view.start_layer = 0

    routed = RoutedKVCache.__new__(RoutedKVCache)
    routed._owner_view = mla_view

    assert mla_view.get_v_head_dim() == 512
    assert routed.get_v_head_dim() == 512


def test_triton_value_widths_empty_window_sub_pools_falls_back_to_model_config():
    sub_pool = SimpleNamespace(name="window_0", layer_ids=())
    router = SimpleNamespace(sub_pools=lambda: (sub_pool,))
    pool = SimpleNamespace(layer_router=router)
    backend = _make_triton_backend(window_sub_pools=("window_0",))
    runner = _make_model_runner(pool, v_head_dim=128)

    assert backend._value_widths(runner) == (128, ())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
