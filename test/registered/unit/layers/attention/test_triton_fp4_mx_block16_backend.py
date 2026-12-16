from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import sglang.srt.layers.attention.triton_backend as triton_backend_mod
from sglang.srt.layers.attention.triton_backend import (
    ForwardMetadata,
    TritonAttnBackend,
)
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4MXBlock16KVCacheMethod,
)
from sglang.srt.layers.quantization.kvfp4_tensor import FP4MXBlock16KVQuantizeUtil
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MHATokenToKVPool,
    MiniMaxSparseKVPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _forbid_full_pool_dequant(*_args, **_kwargs):
    raise AssertionError(
        "Full-pool _get_key_buffer/_get_value_buffer must not be called for fp4_mx_block16"
    )


def _make_fp4_pool(size=32, head_num=2, head_dim=64, layer_num=2):
    quant_method = FP4MXBlock16KVCacheMethod()
    return MHATokenToKVPool(
        size=size,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=head_num,
        head_dim=head_dim,
        layer_num=layer_num,
        device="cpu",
        enable_memory_saver=False,
        quant_method=quant_method,
    )


def _make_layer(
    *,
    layer_id=0,
    tp_q_head_num=4,
    tp_k_head_num=2,
    qk_head_dim=64,
    v_head_dim=64,
):
    return SimpleNamespace(
        layer_id=layer_id,
        tp_q_head_num=tp_q_head_num,
        tp_k_head_num=tp_k_head_num,
        qk_head_dim=qk_head_dim,
        v_head_dim=v_head_dim,
        scaling=qk_head_dim**-0.5,
        logit_cap=0.0,
        logit_capping_method="tanh",
        sliding_window_size=-1,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
        k_scale=None,
        v_scale=None,
        k_scale_float=1.0,
        v_scale_float=1.0,
        xai_temperature_len=-1,
        window_anchor_at_start=False,
        out_dtype=None,
    )


class _TritonBackendHarness(TritonAttnBackend):
    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class _HybridPoolHarness(HybridLinearKVPool):
    def __init__(self, full_kv_pool):
        self.full_kv_pool = full_kv_pool


class _RoutedCacheHarness(RoutedKVCache):
    def __init__(self, owner_view):
        self._owner_view = owner_view


class _SWAKVPoolHarness(SWAKVPool):
    def __init__(self, *, full_layer_nums, full_kv_pool, swa_kv_pool):
        self.full_layer_nums = full_layer_nums
        self.full_kv_pool = full_kv_pool
        self.swa_kv_pool = swa_kv_pool


class _MiniMaxSparsePoolHarness(MiniMaxSparseKVPool):
    def __init__(self, main_pool):
        self.main_pool = main_pool


def _make_backend(
    pool,
    *,
    batch_size=2,
    tp_q_head_num=4,
    v_head_dim=64,
    max_kv_splits=4,
    dcp_size=1,
    enable_deterministic=False,
    use_verify_splitkv=False,
    use_verify_gfx115=False,
    enable_lean_attention=False,
):
    backend = _TritonBackendHarness()
    backend.device = torch.device("cpu")
    backend.token_to_kv_pool = pool
    backend.page_size = 1
    backend.use_mla = False
    backend.use_pdl = False
    backend.dcp_size = dcp_size
    backend.enable_deterministic = enable_deterministic
    backend.allow_bidirectional_attention_in_extend = False
    backend.enable_lean_attention = enable_lean_attention
    backend.decode_split_min_tokens = 0
    backend.max_kv_splits = max_kv_splits
    backend.dllm_attention = None
    backend.use_dense_fp8_chunked_prefill = False
    backend.use_verify_gfx115 = use_verify_gfx115
    backend.use_verify_shared_kv = False
    backend.use_verify_splitkv = use_verify_splitkv
    backend.verify_mla_draft_fwd = None
    backend.verify_shared_kv_fwd = None
    backend.verify_splitkv_fwd = None
    backend.use_sliding_window_kv_pool = False
    backend.window_write_sub_pools = ()
    backend.window_lengths = {}
    backend.is_draft_runner = False
    backend.is_gfx950_m31_draft = False
    backend._use_dflash_draft_verify = False
    backend.draft_bf16_dot = False
    backend.req_to_token_pool = SimpleNamespace(size=16)

    q_heads_buf = tp_q_head_num * dcp_size
    backend.forward_metadata = ForwardMetadata(
        attn_logits=torch.zeros(
            (batch_size, q_heads_buf, max_kv_splits, v_head_dim), dtype=torch.float32
        ),
        attn_lse=torch.zeros(
            (batch_size, q_heads_buf, max_kv_splits), dtype=torch.float32
        ),
        max_extend_len=3,
        num_kv_splits=torch.full((batch_size,), max_kv_splits, dtype=torch.int32),
        kv_indptr=torch.tensor([0, 2, 5], dtype=torch.int32),
        kv_indices=torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32),
        qo_indptr=torch.tensor([0, 2, 3], dtype=torch.int32),
        custom_mask=None,
        mask_indptr=None,
    )
    return backend


def _make_extend_batch(
    *,
    batch_size=2,
    forward_mode=ForwardMode.EXTEND,
    out_cache_loc=None,
):
    if out_cache_loc is None:
        out_cache_loc = torch.tensor([6, 7, 8], dtype=torch.int64)
    return SimpleNamespace(
        batch_size=batch_size,
        forward_mode=forward_mode,
        mha_one_shot=False,
        attn_attend_prefix_cache=False,
        out_cache_loc=out_cache_loc,
        extend_seq_lens=torch.tensor([2, 1], dtype=torch.int32),
        extend_seq_lens_cpu=[2, 1],
        extend_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        extend_prefix_lens=torch.tensor([2, 3], dtype=torch.int32),
        seq_lens=torch.tensor([4, 4], dtype=torch.int64),
        seq_lens_sum=8,
        spec_info=None,
    )


def _make_decode_batch(*, batch_size=2):
    return SimpleNamespace(
        batch_size=batch_size,
        forward_mode=ForwardMode.DECODE,
        out_cache_loc=torch.tensor([6, 7], dtype=torch.int64),
        seq_lens=torch.tensor([4, 5], dtype=torch.int64),
        seq_lens_sum=9,
        spec_info=None,
    )


def test_get_v_head_dim_skips_full_pool_dequant_across_pool_wrappers():
    pool = _make_fp4_pool(size=32, head_num=2, head_dim=64, layer_num=2)

    hybrid = _HybridPoolHarness(full_kv_pool=pool)
    routed = _RoutedCacheHarness(owner_view=pool)
    swa_full = _SWAKVPoolHarness(full_layer_nums=1, full_kv_pool=pool, swa_kv_pool=pool)
    swa_only = _SWAKVPoolHarness(full_layer_nums=0, full_kv_pool=None, swa_kv_pool=pool)
    sparse = _MiniMaxSparsePoolHarness(main_pool=pool)

    with (
        patch.object(pool, "_get_value_buffer", side_effect=_forbid_full_pool_dequant),
        patch.object(pool, "get_value_buffer", side_effect=_forbid_full_pool_dequant),
    ):
        assert pool.get_v_head_dim() == 64
        assert hybrid.get_v_head_dim() == 64
        assert routed.get_v_head_dim() == 64
        assert swa_full.get_v_head_dim() == 64
        assert swa_only.get_v_head_dim() == 64
        assert sparse.get_v_head_dim() == 64

        # Also exercise TritonAttnBackend._value_widths() on both plain and mambaish paths.
        backend = _TritonBackendHarness(
            runner_ids=SimpleNamespace(window_sub_pools=()),
            use_mla=False,
            sliding_window_size=None,
        )
        model_config = SimpleNamespace(v_head_dim=64, swa_v_head_dim=64)

        with patch.object(triton_backend_mod, "mambaish_config", return_value=None):
            assert backend._value_widths(
                SimpleNamespace(model_config=model_config, token_to_kv_pool=pool)
            ) == (64, ())
            assert backend._value_widths(
                SimpleNamespace(model_config=model_config, token_to_kv_pool=routed)
            ) == (64, ())

        with patch.object(triton_backend_mod, "mambaish_config", return_value=object()):
            assert backend._value_widths(
                SimpleNamespace(model_config=model_config, token_to_kv_pool=hybrid)
            ) == (64, ())

    # Pools without get_v_head_dim (e.g. MLA pools) still fall back to get_value_buffer.
    mla_like = SimpleNamespace(
        start_layer=2,
        get_value_buffer=lambda layer_id: (
            torch.empty((4, 1, 512)) if layer_id == 2 else None
        ),
    )
    hybrid.full_kv_pool = mla_like
    routed._owner_view = mla_like
    swa_full.full_kv_pool = mla_like
    sparse.main_pool = mla_like
    assert hybrid.get_v_head_dim() == 512
    assert routed.get_v_head_dim() == 512
    assert swa_full.get_v_head_dim() == 512
    assert sparse.get_v_head_dim() == 512


def test_forward_decode_regular_forwards_fp4_scales():
    pool = _make_fp4_pool(size=32, head_num=2, head_dim=64, layer_num=2)
    k_raw, v_raw, k_sf, v_sf = pool.get_raw_kv_buffer(0)
    backend = _make_backend(pool)
    layer = _make_layer()
    forward_batch = _make_decode_batch()

    calls = []
    backend.decode_attention_fwd = lambda *args, **kwargs: calls.append((args, kwargs))

    q = torch.randn((2, 4 * 64), dtype=torch.bfloat16)
    k = torch.randn((2, 2, 64), dtype=torch.bfloat16)
    v = torch.randn((2, 2, 64), dtype=torch.bfloat16)

    with (
        patch.object(triton_backend_mod, "_is_hip", False),
        patch.object(pool, "_get_key_buffer", side_effect=_forbid_full_pool_dequant),
        patch.object(pool, "_get_value_buffer", side_effect=_forbid_full_pool_dequant),
    ):
        out = backend.forward_decode(q, k, v, layer, forward_batch, save_kv_cache=False)

    assert out.shape == (2, 4 * 64)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[1] is k_raw
    assert args[2] is v_raw
    assert kwargs["k_scale_buffer"] is k_sf
    assert kwargs["v_scale_buffer"] is v_sf


def test_forward_decode_cuda_graph_capture_forwards_fp4_scales():
    pool = _make_fp4_pool(size=32, head_num=2, head_dim=64, layer_num=2)
    k_raw, v_raw, k_sf, v_sf = pool.get_raw_kv_buffer(0)
    backend = _make_backend(pool, enable_lean_attention=None)
    layer = _make_layer()
    forward_batch = _make_decode_batch()

    capture_policy_calls = []
    backend._lean_capture_policy = lambda *args: (
        capture_policy_calls.append(args) or True
    )
    decode_calls = []
    backend.decode_attention_fwd = lambda *args, **kwargs: decode_calls.append(
        (args, kwargs)
    )

    q = torch.randn((2, 4 * 64), dtype=torch.bfloat16)
    k = torch.randn((2, 2, 64), dtype=torch.bfloat16)
    v = torch.randn((2, 2, 64), dtype=torch.bfloat16)

    with (
        patch.object(triton_backend_mod, "_is_hip", False),
        patch(
            "sglang.srt.model_executor.runner_utils.capture_mode.get_is_capture_mode",
            return_value=True,
        ),
        patch.object(pool, "_get_key_buffer", side_effect=_forbid_full_pool_dequant),
        patch.object(pool, "_get_value_buffer", side_effect=_forbid_full_pool_dequant),
    ):
        backend.forward_decode(q, k, v, layer, forward_batch, save_kv_cache=False)

    assert len(capture_policy_calls) == 1
    assert len(decode_calls) == 1
    args, kwargs = decode_calls[0]
    assert args[1] is k_raw
    assert args[2] is v_raw
    assert kwargs["k_scale_buffer"] is k_sf
    assert kwargs["v_scale_buffer"] is v_sf


def test_forward_decode_dcp_forwards_fp4_scales():
    pool = _make_fp4_pool(size=32, head_num=2, head_dim=64, layer_num=2)
    k_raw, v_raw, k_sf, v_sf = pool.get_raw_kv_buffer(0)
    backend = _make_backend(pool, dcp_size=2)
    layer = _make_layer(tp_q_head_num=4, tp_k_head_num=2)
    forward_batch = _make_decode_batch()

    fake_group = SimpleNamespace(
        rank_in_group=0,
        world_size=2,
        all_gather=lambda tensor, dim=1: torch.cat([tensor, tensor], dim=dim),
    )
    decode_calls = []
    backend.decode_attention_fwd = lambda *args, **kwargs: decode_calls.append(
        (args, kwargs)
    )

    q = torch.randn((2, 4 * 64), dtype=torch.bfloat16)
    k = torch.randn((2, 2, 64), dtype=torch.bfloat16)
    v = torch.randn((2, 2, 64), dtype=torch.bfloat16)

    with (
        patch.object(triton_backend_mod, "_is_hip", False),
        patch.object(
            triton_backend_mod,
            "get_parallel",
            return_value=SimpleNamespace(dcp_group=fake_group),
        ),
        patch.object(
            triton_backend_mod, "use_symmetric_memory", return_value=nullcontext()
        ),
        patch.object(
            triton_backend_mod,
            "cp_lse_ag_out_rs_mha",
            side_effect=lambda o_in, _lse, _grp: o_in[:, : layer.tp_q_head_num, :],
        ),
        patch.object(pool, "_get_key_buffer", side_effect=_forbid_full_pool_dequant),
        patch.object(pool, "_get_value_buffer", side_effect=_forbid_full_pool_dequant),
    ):
        out = backend.forward_decode(q, k, v, layer, forward_batch, save_kv_cache=False)

    assert out.shape == (2, 4 * 64)
    assert len(decode_calls) == 1
    args, kwargs = decode_calls[0]
    assert args[1] is k_raw
    assert args[2] is v_raw
    assert kwargs["k_scale_buffer"] is k_sf
    assert kwargs["v_scale_buffer"] is v_sf


def test_forward_extend_regular_forwards_fp4_scales():
    pool = _make_fp4_pool(size=32, head_num=2, head_dim=64, layer_num=2)
    k_raw, v_raw, k_sf, v_sf = pool.get_raw_kv_buffer(0)
    backend = _make_backend(pool)
    layer = _make_layer()
    forward_batch = _make_extend_batch()

    calls = []
    backend.extend_attention_fwd = lambda *args, **kwargs: calls.append((args, kwargs))

    q = torch.randn((3, 4 * 64), dtype=torch.bfloat16)
    k = torch.randn((3, 2, 64), dtype=torch.bfloat16)
    v = torch.randn((3, 2, 64), dtype=torch.bfloat16)

    with (
        patch.object(triton_backend_mod, "_is_hip", False),
        patch.object(pool, "_get_key_buffer", side_effect=_forbid_full_pool_dequant),
        patch.object(pool, "_get_value_buffer", side_effect=_forbid_full_pool_dequant),
    ):
        out = backend.forward_extend(q, k, v, layer, forward_batch, save_kv_cache=False)

    assert out.shape == (3, 4 * 64)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[4] is k_raw
    assert args[5] is v_raw
    assert kwargs["k_scale_buffer"] is k_sf
    assert kwargs["v_scale_buffer"] is v_sf


def test_forward_extend_prestored_kv_dequantizes_active_rows_only_without_dtype_override():
    pool = _make_fp4_pool(size=32, head_num=2, head_dim=64, layer_num=2)
    k_raw, v_raw, k_sf, v_sf = pool.get_raw_kv_buffer(0)
    k_raw.copy_(torch.randint(0, 256, k_raw.shape, dtype=torch.uint8))
    v_raw.copy_(torch.randint(0, 256, v_raw.shape, dtype=torch.uint8))
    k_sf.fill_(127)
    v_sf.fill_(128)

    backend = _make_backend(pool)
    layer = _make_layer()
    cache_loc = torch.tensor([3, 7, 11], dtype=torch.int64)
    forward_batch = _make_extend_batch(out_cache_loc=cache_loc)

    dequant_calls = []

    def _spy_dequant(fp4_tensor, scales, layer_id, *extra_args, **extra_kwargs):
        dequant_calls.append(
            (fp4_tensor, scales, layer_id, extra_args, dict(extra_kwargs))
        )
        return torch.zeros(
            (fp4_tensor.shape[0], fp4_tensor.shape[1], fp4_tensor.shape[2] * 2),
            dtype=torch.bfloat16,
        )

    extend_calls = []
    backend.extend_attention_fwd = lambda *args, **kwargs: extend_calls.append(
        (args, kwargs)
    )

    # Use FP16 Q to ensure the k is None path does NOT pass dtype=q.dtype.
    q = torch.randn((3, 4 * 64), dtype=torch.float16)

    with (
        patch.object(triton_backend_mod, "_is_hip", False),
        patch.object(pool, "_get_key_buffer", side_effect=_forbid_full_pool_dequant),
        patch.object(pool, "_get_value_buffer", side_effect=_forbid_full_pool_dequant),
        patch.object(
            pool.quant_method, "dequantize_kv_tensor", side_effect=_spy_dequant
        ),
    ):
        backend.forward_extend(q, None, None, layer, forward_batch, save_kv_cache=False)

    assert len(dequant_calls) == 2
    for idx, (expected_fp4, expected_sf) in enumerate(
        ((k_raw[cache_loc], k_sf[cache_loc]), (v_raw[cache_loc], v_sf[cache_loc]))
    ):
        got_fp4, got_sf, got_layer_id, extra_args, extra_kwargs = dequant_calls[idx]
        assert got_fp4.shape == (3, 2, 32)
        assert got_sf.shape == (3, 8)
        assert torch.equal(got_fp4, expected_fp4)
        assert torch.equal(got_sf, expected_sf)
        assert got_layer_id == 0
        assert extra_args == ()
        assert "dtype" not in extra_kwargs

    assert len(extend_calls) == 1
    args, kwargs = extend_calls[0]
    assert args[1].dtype == torch.bfloat16
    assert args[2].dtype == torch.bfloat16
    assert args[4] is k_raw
    assert args[5] is v_raw
    assert kwargs["k_scale_buffer"] is k_sf
    assert kwargs["v_scale_buffer"] is v_sf


def test_forward_extend_cp_dcp_forwards_fp4_scales():
    pool = _make_fp4_pool(size=32, head_num=2, head_dim=64, layer_num=2)
    k_raw, v_raw, k_sf, v_sf = pool.get_raw_kv_buffer(0)
    backend = _make_backend(pool, dcp_size=2)
    layer = _make_layer(tp_q_head_num=4, tp_k_head_num=2)
    forward_batch = _make_extend_batch()

    fake_group = SimpleNamespace(
        rank_in_group=0,
        world_size=2,
        all_gather=lambda tensor, dim=1: torch.cat([tensor, tensor], dim=dim),
    )
    extend_calls = []
    backend.extend_attention_fwd = lambda *args, **kwargs: extend_calls.append(
        (args, kwargs)
    )

    q = torch.randn((3, 4 * 64), dtype=torch.bfloat16)
    k = torch.randn((3, 2, 64), dtype=torch.bfloat16)
    v = torch.randn((3, 2, 64), dtype=torch.bfloat16)

    with (
        patch.object(triton_backend_mod, "_is_hip", False),
        patch.object(
            triton_backend_mod,
            "get_parallel",
            return_value=SimpleNamespace(dcp_group=fake_group),
        ),
        patch.object(
            triton_backend_mod,
            "cp_lse_ag_out_rs_mha",
            side_effect=lambda o_in, lse_in, _grp, return_lse=False: (
                o_in[:, : layer.tp_q_head_num, :],
                lse_in[:, : layer.tp_q_head_num],
            ),
        ),
        patch.object(pool, "_get_key_buffer", side_effect=_forbid_full_pool_dequant),
        patch.object(pool, "_get_value_buffer", side_effect=_forbid_full_pool_dequant),
    ):
        out = backend.forward_extend(q, k, v, layer, forward_batch, save_kv_cache=False)

    assert out.shape == (3, 4 * 64)
    assert len(extend_calls) == 2
    assert extend_calls[0][1]["skip_prefix"] is True
    assert extend_calls[1][1]["skip_extend"] is True
    for args, kwargs in extend_calls:
        assert args[4] is k_raw
        assert args[5] is v_raw
        assert kwargs["k_scale_buffer"] is k_sf
        assert kwargs["v_scale_buffer"] is v_sf


def test_forward_extend_unified_deterministic_forwards_fp4_scales():
    pool = _make_fp4_pool(size=32, head_num=2, head_dim=64, layer_num=2)
    k_raw, v_raw, k_sf, v_sf = pool.get_raw_kv_buffer(0)
    backend = _make_backend(pool, enable_deterministic=True)
    layer = _make_layer()
    forward_batch = _make_extend_batch()

    backend.build_unified_kv_indices = lambda *_args, **_kwargs: (
        torch.tensor([0, 4, 8], dtype=torch.int32),
        torch.arange(8, dtype=torch.int32),
        torch.tensor([2, 3], dtype=torch.int32),
    )
    unified_calls = []
    backend.extend_attention_fwd_unified = lambda *args, **kwargs: unified_calls.append(
        (args, kwargs)
    )

    q = torch.randn((3, 4 * 64), dtype=torch.bfloat16)
    k = torch.randn((3, 2, 64), dtype=torch.bfloat16)
    v = torch.randn((3, 2, 64), dtype=torch.bfloat16)

    with (
        patch.object(triton_backend_mod, "_is_hip", False),
        patch.object(pool, "_get_key_buffer", side_effect=_forbid_full_pool_dequant),
        patch.object(pool, "_get_value_buffer", side_effect=_forbid_full_pool_dequant),
    ):
        out = backend.forward_extend(q, k, v, layer, forward_batch, save_kv_cache=False)

    assert out.shape == (3, 4 * 64)
    assert len(unified_calls) == 1
    args, kwargs = unified_calls[0]
    assert args[2] is k_raw
    assert args[3] is v_raw
    assert kwargs["k_scale_buffer"] is k_sf
    assert kwargs["v_scale_buffer"] is v_sf


def test_forward_extend_target_verify_fallback_forwards_fp4_scales():
    pool = _make_fp4_pool(size=32, head_num=2, head_dim=64, layer_num=2)
    k_raw, v_raw, k_sf, v_sf = pool.get_raw_kv_buffer(0)
    backend = _make_backend(
        pool,
        use_verify_splitkv=True,
        use_verify_gfx115=True,
    )
    layer = _make_layer()
    forward_batch = _make_extend_batch(forward_mode=ForwardMode.TARGET_VERIFY)

    def _forbid_verify(*_args, **_kwargs):
        raise AssertionError(
            "verify_splitkv_fwd must be skipped for fp4_mx_block16 layers"
        )

    backend.verify_splitkv_fwd = _forbid_verify
    extend_calls = []
    backend.extend_attention_fwd = lambda *args, **kwargs: extend_calls.append(
        (args, kwargs)
    )

    q = torch.randn((3, 4 * 64), dtype=torch.bfloat16)
    k = torch.randn((3, 2, 64), dtype=torch.bfloat16)
    v = torch.randn((3, 2, 64), dtype=torch.bfloat16)

    with (
        patch.object(triton_backend_mod, "_is_hip", False),
        patch.object(pool, "_get_key_buffer", side_effect=_forbid_full_pool_dequant),
        patch.object(pool, "_get_value_buffer", side_effect=_forbid_full_pool_dequant),
    ):
        out = backend.forward_extend(q, k, v, layer, forward_batch, save_kv_cache=False)

    assert out.shape == (3, 4 * 64)
    assert len(extend_calls) == 1
    args, kwargs = extend_calls[0]
    assert args[4] is k_raw
    assert args[5] is v_raw
    assert kwargs["k_scale_buffer"] is k_sf
    assert kwargs["v_scale_buffer"] is v_sf


def test_read_kv_buffers_hip_and_head_dim_fallbacks_and_stub_kv_layer():
    pool = _make_fp4_pool(size=32, head_num=2, head_dim=64, layer_num=2)
    backend = _make_backend(pool)
    layer = _make_layer(qk_head_dim=64, v_head_dim=64)

    k_plain = torch.zeros((33, 2, 64), dtype=torch.bfloat16)
    v_plain = torch.ones((33, 2, 64), dtype=torch.bfloat16)

    # 1) HIP falls back to plain dequantized KV buffers until validated on AMD.
    with (
        patch.object(triton_backend_mod, "_is_hip", True),
        patch.object(pool, "_get_key_buffer", return_value=k_plain),
        patch.object(pool, "_get_value_buffer", return_value=v_plain),
    ):
        assert not backend._is_fp4_mx_block16_layer(backend.kv_layers.read(0))
        k_buf, v_buf, k_sf, v_sf = backend._read_kv_buffers(layer)
        assert k_buf is k_plain
        assert v_buf is v_plain
        assert k_sf is None
        assert v_sf is None

    # 2) Non-multiple-of-16 head dim falls back to plain buffers even on CUDA.
    odd_layer = _make_layer(qk_head_dim=40, v_head_dim=64)
    with (
        patch.object(triton_backend_mod, "_is_hip", False),
        patch.object(pool, "_get_key_buffer", return_value=k_plain),
        patch.object(pool, "_get_value_buffer", return_value=v_plain),
    ):
        k_buf, v_buf, k_sf, v_sf = backend._read_kv_buffers(odd_layer)
        assert k_buf is k_plain
        assert v_buf is v_plain
        assert k_sf is None
        assert v_sf is None

    # 3) Minimal test stub kv_layer without .view must return False cleanly.
    with patch.object(triton_backend_mod, "_is_hip", False):
        assert not TritonAttnBackend._is_fp4_mx_block16_layer(
            SimpleNamespace(key=lambda: k_plain, value=lambda: v_plain)
        )


def test_fp4_mx_block16_bf16_dequant_bit_exact_all_codes():
    """Verify the BF16 bit-level dequant math matches FP4MXBlock16KVQuantizeUtil
    bit-for-bit across all 16 E2M1 codes x all 256 E8M0 scale codes."""
    # Pack all 16 nibbles (0..15) as 8 bytes per row, repeated for all 256 scales.
    nibbles = torch.arange(16, dtype=torch.uint8)
    packed_row = (nibbles[1::2] << 4) | nibbles[0::2]  # [8]
    packed_u8 = packed_row.view(1, 1, 8).expand(256, 1, 8).contiguous()
    scale_u8 = torch.arange(256, dtype=torch.uint8).view(256, 1)

    # Reference path (unwrapped to avoid Inductor compilation on CPU).
    ref_fn = getattr(
        FP4MXBlock16KVQuantizeUtil.batched_dequantize,
        "__wrapped__",
        FP4MXBlock16KVQuantizeUtil.batched_dequantize,
    )
    ref = ref_fn(packed_u8, scale_u8, dtype=torch.bfloat16)

    # Exact BF16 bit-construction formula from _dequant_fp4_mx_block16.
    lo = packed_u8 & 0x0F
    hi = packed_u8 >> 4
    n = torch.stack((lo, hi), dim=-1).reshape(256, 1, 16).to(torch.int32)
    mag = n & 0x07
    scale_i32 = scale_u8.to(torch.int32)
    sign = (n & 0x08) << 12
    val_bits = (torch.where(mag >= 2, 0x3F00 + (mag << 6), mag * 0x3F00) | sign).to(
        torch.uint16
    )
    val = val_bits.view(torch.bfloat16)
    scale_bits = torch.where(scale_i32 == 0, 0x0040, scale_i32 << 7).to(torch.uint16)
    scale = scale_bits.view(torch.bfloat16).unsqueeze(-1)
    got = val * scale

    # At scale_u8 == 255 (+inf) and mag == 0 (+/-0.0), both paths produce NaN,
    # whose quiet-NaN bit payload differs between ARM64 (0x7FC0) and x86_64
    # FP32->BF16 cast (0xFFFF).
    expected_nan = (scale_i32 == 255).unsqueeze(-1) & (mag == 0)
    assert torch.equal(torch.isnan(got), expected_nan)
    assert torch.equal(torch.isnan(ref), expected_nan)
    assert torch.equal(
        got.view(torch.uint16)[~expected_nan],
        ref.view(torch.uint16)[~expected_nan],
    )


if __name__ == "__main__":
    pytest.main([__file__])
