"""CPU dispatch/scale tests for the opt-in static FP8 prefill option."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import sglang.srt.layers.attention.aiter_backend as aiter_backend
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture
def case(monkeypatch):
    pool = SimpleNamespace(
        get_v_head_dim=lambda: 64,
        requires_physical_write_loc=False,
        layer_router=SimpleNamespace(sub_pool=lambda _: None),
    )
    runner = SimpleNamespace(
        device="cpu",
        is_draft_worker=False,
        runner_ids=None,
        kv_cache_dtype=aiter_backend.fp8_dtype,
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            is_multimodal=False,
            num_attention_heads=4,
            head_dim=64,
            get_num_kv_heads=lambda _: 2,
            attention_arch=AttentionArch.MHA,
            hf_config=SimpleNamespace(model_type="gpt_oss"),
        ),
        req_to_token_pool=SimpleNamespace(
            size=2,
            row_width=4096,
            req_to_token=torch.zeros(2, 4096, dtype=torch.int32, device="cpu"),
        ),
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: pool),
    )
    with (
        published_topology(page_size=64),
        envs.SGLANG_USE_AITER_UNIFIED_ATTN.override(True),
    ):
        backend = aiter_backend.AiterAttnBackend(runner, skip_prefill=True)
    backend.use_mla = False
    backend.kv_cache_is_vectorized_5d = False
    backend.use_triton_unified_attention = True
    backend.page_size = 64
    backend.kv_cache_dtype = aiter_backend.fp8_dtype
    backend.input_dtype = torch.bfloat16
    backend.q_scale = torch.ones(1)
    backend.k_scale = torch.tensor([0.2])
    backend.v_scale = torch.tensor([0.3])
    backend.muse_reuse_extend_metadata = True
    backend.use_muse_attention_paths = False
    backend.muse_extend_fp8_q = False
    backend.muse_extend_swa_gluon = False
    backend.muse_extend_gfx1250 = False
    backend.muse_extend_gluon = False
    backend.muse_extend_fly = False
    backend._muse_extend_fp8_logged = True
    backend.forward_metadata = SimpleNamespace(
        kv_indices=torch.tensor([[0], [1]], dtype=torch.int32),
        swa_page_table=torch.tensor([[1], [0]], dtype=torch.int32),
        qo_indptr=torch.tensor([0, 2, 5], dtype=torch.int32),
        max_q_len=3,
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=4,
        tp_k_head_num=2,
        tp_v_head_num=2,
        qk_head_dim=64,
        v_head_dim=64,
        is_cross_attention=False,
        sliding_window_size=-1,
        scaling=0.125,
        logit_cap=0.0,
        k_scale=None,
        v_scale=None,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        spec_info=None,
        batch_size=2,
        seq_lens=torch.tensor([5, 6], dtype=torch.int32),
        _attn_output=torch.empty(5, 256, dtype=torch.bfloat16),
    )
    qkv = torch.randn(5, 512, dtype=torch.bfloat16)
    q = qkv[:, :256]  # real strided QKV projection input
    caches = [torch.zeros(128, 2, 64, dtype=backend.kv_cache_dtype) for _ in range(2)]
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda _: SimpleNamespace(kv=lambda: tuple(caches))
        )
    )
    quant = Mock(side_effect=lambda q, scale: (q.to(aiter_backend.fp8_dtype), scale))
    attention = Mock()
    monkeypatch.setattr(aiter_backend, "scaled_fp8_quant", quant)
    monkeypatch.setattr(aiter_backend, "unified_attention", attention, raising=False)
    return backend, layer, batch, q, caches, quant, attention


def configure(backend, *, enabled, model_type="gpt_oss", is_draft_worker=False):
    with envs.SGLANG_ENABLE_AITER_FP8_PREFILL_Q.override(enabled):
        backend._configure_fp8_prefill_q(
            model_type=model_type, is_draft_worker=is_draft_worker
        )


def run(case, sinks=None):
    backend, layer, batch, q, _, _, _ = case
    return backend._forward_extend_unified(
        q,
        layer,
        batch,
        batch.batch_size,
        (-1, -1),
        sinks,
        backend.k_scale,
        backend.v_scale,
    )


@pytest.mark.parametrize(
    "enabled,fp8_kv,window,layout",
    [
        (False, True, -1, "flat"),
        (True, False, -1, "flat"),
        (True, True, -1, "flat"),
        (True, True, 2047, "flat"),
        (True, True, -1, "heads"),
        (False, True, 2047, "heads"),
    ],
)
def test_prefill_opt_in_keeps_scales_and_output_buffer(
    case, enabled, fp8_kv, window, layout
):
    backend, layer, batch, q, caches, quant, attention = case
    layer.sliding_window_size = window
    if not fp8_kv:
        backend.kv_cache_dtype = torch.bfloat16
        caches[:] = [cache.bfloat16() for cache in caches]
    if layout == "heads":
        q = q.view(5, 4, 64)
        case = (*case[:3], q, *case[4:])
    configure(backend, enabled=enabled)
    before = q.clone()
    sinks = torch.zeros(4)
    output = run(case, sinks=sinks)
    torch.testing.assert_close(q, before)
    assert output.data_ptr() == batch._attn_output.data_ptr()
    assert output.dtype == backend.input_dtype
    observed = attention.call_args.kwargs
    assert observed["sinks"] is sinks
    assert observed["k_descale"] is backend.k_scale
    assert observed["v_descale"] is backend.v_scale
    assert observed["cu_seqlens_q"] is backend.forward_metadata.qo_indptr
    assert observed["window_size"] == ((2046, 0) if window > 0 else (-1, -1))
    assert observed["block_table"] is (
        backend.forward_metadata.swa_page_table
        if window > 0
        else backend.forward_metadata.kv_indices
    )
    if enabled and fp8_kv:
        quant.assert_called_once()
        assert quant.call_args.args[0].is_contiguous()
        assert quant.call_args.args[1] is backend.q_scale
        assert observed["q"].dtype == aiter_backend.fp8_dtype
        assert observed["q_descale"] is backend.q_scale
    else:
        quant.assert_not_called()
        assert observed["q"].dtype == torch.bfloat16
        assert observed["q"].data_ptr() == q.data_ptr()
        assert observed["q_descale"] is None


@pytest.mark.parametrize("enabled", [False, True])
def test_existing_muse_dynamic_scale_is_preserved(case, monkeypatch, enabled):
    backend, _, _, q, _, quant, attention = case
    configure(backend, enabled=enabled, model_type="muse_spark")
    backend.use_muse_attention_paths = True
    backend.muse_extend_fp8_q = True
    monkeypatch.setattr(aiter_backend, "_MUSE_EXTEND_FP8_MIN_Q", 1)
    monkeypatch.setattr(aiter_backend, "quantize_q_fp8", None)
    run(case)
    observed = attention.call_args.kwargs
    assert observed["q"].dtype == aiter_backend.fp8_dtype
    quant.assert_not_called()
    expected = (q.abs().amax().float() / 448.0).clamp_min(1e-12).view(1)
    torch.testing.assert_close(observed["q_descale"], expected)
    assert observed["q_descale"] is not backend.q_scale


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("route", ["gfx1250", "gluon"])
@pytest.mark.parametrize("window", [-1, 2047])
def test_muse_specialized_consumers_keep_dynamic_q_descale(
    case, monkeypatch, enabled, route, window
):
    backend, layer, batch, q, _, quant, attention = case
    configure(backend, enabled=enabled, model_type="muse_spark")
    backend.use_muse_attention_paths = True
    backend.muse_extend_fp8_q = True
    backend.muse_extend_swa_gluon = True
    layer.sliding_window_size = window
    monkeypatch.setattr(aiter_backend, "_MUSE_EXTEND_FP8_MIN_Q", 1)
    monkeypatch.setattr(aiter_backend, "quantize_q_fp8", None)
    specialized = Mock()
    if route == "gfx1250":
        backend.muse_extend_gfx1250 = True
        monkeypatch.setattr(
            aiter_backend, "muse_extend_gfx1250_applies", lambda *_: True
        )
        monkeypatch.setattr(aiter_backend, "muse_extend_attention_gfx1250", specialized)
    else:
        backend.muse_extend_gluon = True
        monkeypatch.setattr(aiter_backend, "muse_extend_applies", lambda *_: True)
        monkeypatch.setattr(aiter_backend, "muse_extend_attention", specialized)
    output = run(case)
    quant.assert_not_called()
    attention.assert_not_called()
    specialized.assert_called_once()
    assert specialized.call_args.args[0].dtype == aiter_backend.fp8_dtype
    expected = (q.abs().amax().float() / 448.0).clamp_min(1e-12).view(1)
    torch.testing.assert_close(specialized.call_args.args[7], expected)
    assert specialized.call_args.args[7] is not backend.q_scale
    assert specialized.call_args.args[8] is backend.k_scale
    assert specialized.call_args.args[9] is backend.v_scale
    assert specialized.call_args.kwargs["window"] == (2047 if window > 0 else 0)
    assert output.data_ptr() == batch._attn_output.data_ptr()


@pytest.mark.parametrize(
    "enabled,route,unsupported",
    [
        (True, "gfx1250", "sinks"),
        (False, "gluon", "sinks"),
        (True, "gluon", "softcap"),
        (False, "gfx1250", "cross"),
        (True, "gfx1250", "mixed"),
        (False, "gluon", "verify"),
        (True, "gluon", "window"),
        (False, "gfx1250", "short_q"),
        (True, "gfx1250", "dynamic_disabled"),
        (False, "gluon", "dynamic_disabled"),
    ],
)
def test_muse_fallback_q_is_unchanged(case, monkeypatch, enabled, route, unsupported):
    backend, layer, batch, q, _, quant, attention = case
    configure(backend, enabled=enabled, model_type="muse_spark")
    backend.use_muse_attention_paths = True
    backend.muse_extend_fp8_q = True
    monkeypatch.setattr(aiter_backend, "_MUSE_EXTEND_FP8_MIN_Q", 1)
    specialized = Mock()
    if route == "gfx1250":
        backend.muse_extend_gfx1250 = True
        monkeypatch.setattr(
            aiter_backend, "muse_extend_gfx1250_applies", lambda *_: True
        )
        monkeypatch.setattr(aiter_backend, "muse_extend_attention_gfx1250", specialized)
    else:
        backend.muse_extend_gluon = True
        monkeypatch.setattr(aiter_backend, "muse_extend_applies", lambda *_: True)
        monkeypatch.setattr(aiter_backend, "muse_extend_attention", specialized)
    sinks = None
    if unsupported == "sinks":
        sinks = torch.zeros(4)
    elif unsupported == "softcap":
        layer.logit_cap = 1.0
    elif unsupported == "cross":
        layer.is_cross_attention = True
    elif unsupported == "mixed":
        batch.forward_mode = ForwardMode.MIXED
    elif unsupported == "verify":
        batch.forward_mode = ForwardMode.TARGET_VERIFY
    elif unsupported == "window":
        layer.sliding_window_size = 128
    elif unsupported == "short_q":
        monkeypatch.setattr(aiter_backend, "_MUSE_EXTEND_FP8_MIN_Q", q.shape[0] + 1)
    else:
        backend.muse_extend_fp8_q = False
    run(case, sinks=sinks)
    quant.assert_not_called()
    specialized.assert_not_called()
    attention.assert_called_once()
    observed = attention.call_args.kwargs
    assert observed["sinks"] is sinks
    assert observed["softcap"] == layer.logit_cap
    assert observed["q_descale"] is None
    assert observed["q"].dtype == torch.bfloat16
    assert observed["q"].data_ptr() == q.data_ptr()


def test_startup_option_default_enable_and_rollback(case):
    backend, _, _, _, _, quant, attention = case
    with envs.SGLANG_ENABLE_AITER_FP8_PREFILL_Q.override(False):
        envs.SGLANG_ENABLE_AITER_FP8_PREFILL_Q.clear()
        backend._configure_fp8_prefill_q(model_type="gpt_oss", is_draft_worker=False)
        run(case)
        quant.assert_not_called()
        assert attention.call_args.kwargs["q_descale"] is None
        configure(backend, enabled=True)
        # A later environment change does not change this backend's decision.
        run(case)
        quant.assert_called_once()
        assert attention.call_args.kwargs["q_descale"] is backend.q_scale
        quant.reset_mock()
        configure(backend, enabled=False)
        run(case)
        quant.assert_not_called()
        assert attention.call_args.kwargs["q_descale"] is None


@pytest.mark.parametrize("model_type", ["muse_spark", "muse_spark_text"])
def test_muse_generic_fallback_retains_original_q_policy(case, monkeypatch, model_type):
    backend, _, _, q, _, quant, attention = case
    # Specialized dispatch is unavailable; startup exclusion must still apply.
    assert not backend.use_muse_attention_paths
    configure(backend, enabled=True, model_type=model_type)
    run(case)
    quant.assert_not_called()
    assert attention.call_args.kwargs["q"].data_ptr() == q.data_ptr()
    assert attention.call_args.kwargs["q_descale"] is None


@pytest.mark.parametrize("unavailable", ["mla", "vectorized", "ck", "bf16_kv"])
def test_unavailable_configuration_logs_once_and_keeps_q(
    case, monkeypatch, caplog, unavailable
):
    backend, _, _, q, caches, quant, attention = case
    if unavailable == "mla":
        backend.use_mla = True
    elif unavailable == "vectorized":
        backend.kv_cache_is_vectorized_5d = True
    elif unavailable == "ck":
        backend.use_triton_unified_attention = False
    else:
        backend.kv_cache_dtype = torch.bfloat16
        caches[:] = [cache.bfloat16() for cache in caches]
    aiter_backend._log_inactive_fp8_prefill_q_once.cache_clear()
    try:
        with caplog.at_level("INFO", logger=aiter_backend.__name__):
            configure(backend, enabled=True)
            configure(backend, enabled=True)
            run(case)
        messages = [
            r
            for r in caplog.records
            if "SGLANG_ENABLE_AITER_FP8_PREFILL_Q" in r.message
        ]
        assert len(messages) == 1
        quant.assert_not_called()
        assert attention.call_args.kwargs["q"].data_ptr() == q.data_ptr()
        assert attention.call_args.kwargs["q_descale"] is None
    finally:
        aiter_backend._log_inactive_fp8_prefill_q_once.cache_clear()


def test_generic_mixed_wide_softcap_uses_static_q(case, monkeypatch):
    backend, layer, batch, _, caches, quant, attention = case
    configure(backend, enabled=True)
    layer.qk_head_dim = layer.v_head_dim = 512
    layer.scaling = 512**-0.5
    layer.logit_cap = 2.0
    batch.forward_mode = ForwardMode.MIXED
    q = torch.randn(5, 4096, dtype=torch.bfloat16)[:, :2048]
    before = q.clone()
    caches[:] = [
        torch.zeros(128, 2, 512, dtype=aiter_backend.fp8_dtype) for _ in range(2)
    ]
    batch._attn_output = torch.empty(5, 2048, dtype=torch.bfloat16)
    output = run((*case[:3], q, *case[4:]))
    quant.assert_called_once()
    assert quant.call_args.args[0].is_contiguous()
    observed = attention.call_args.kwargs
    assert observed["q"].shape == (5, 4, 512)
    assert observed["q"].dtype == aiter_backend.fp8_dtype
    assert observed["q_descale"] is backend.q_scale
    assert observed["softcap"] == 2.0
    torch.testing.assert_close(q, before)
    assert output.data_ptr() == batch._attn_output.data_ptr()


@pytest.mark.parametrize(
    "mode",
    [ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2, ForwardMode.DLLM_EXTEND],
)
def test_generic_speculative_and_diffusion_modes_preserve_original_q(case, mode):
    """Target verify and draft/diffusion extend must not acquire static FP8 Q."""
    backend, _, batch, q, _, quant, attention = case
    configure(backend, enabled=True)
    batch.forward_mode = mode
    before = q.clone()
    output = run(case)
    quant.assert_not_called()
    assert attention.call_args.kwargs["q"].data_ptr() == q.data_ptr()
    assert attention.call_args.kwargs["q_descale"] is None
    torch.testing.assert_close(q, before, rtol=0, atol=0)
    assert output.data_ptr() == batch._attn_output.data_ptr()


@pytest.mark.parametrize("mode", [ForwardMode.EXTEND, ForwardMode.MIXED])
def test_draft_backend_preserves_q_even_in_prefill_modes(case, mode):
    """Draft backends can prefill in EXTEND/MIXED; mode alone cannot exclude them."""
    backend, _, batch, q, _, quant, attention = case
    configure(backend, enabled=True, is_draft_worker=True)
    batch.forward_mode = mode
    output = run(case)
    quant.assert_not_called()
    assert attention.call_args.kwargs["q"].data_ptr() == q.data_ptr()
    assert attention.call_args.kwargs["q_descale"] is None
    assert output.data_ptr() == batch._attn_output.data_ptr()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
