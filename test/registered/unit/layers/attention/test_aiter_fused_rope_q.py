"""CPU tests for the backend/writer contract; GPU tests cover RoPE numerics."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import sglang.srt.layers.attention.aiter_backend as aiter_backend
import sglang.srt.layers.attention.fused_set_kv_buffer as model_utils
import sglang.srt.layers.rotary_embedding.base as rotary_base
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.layers import radix_attention
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FusedRope:
    """Module dispatch stand-in: calls RotaryEmbedding's HIP fused KV-store branch."""

    use_fallback_kernel = True
    cos_sin_cache = None
    is_neox_style = True

    def can_fuse_kv_store(self, head_dim):
        return True

    def __call__(self, *args, **kwargs):
        return rotary_base.RotaryEmbedding.forward_cuda(self, *args, **kwargs)


def _runner():
    pool = SimpleNamespace(
        get_v_head_dim=lambda: 64,
        requires_physical_write_loc=False,
        layer_router=SimpleNamespace(sub_pool=lambda _: None),
    )
    return SimpleNamespace(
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
            req_to_token=torch.zeros(2, 4096, dtype=torch.int32),
        ),
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: pool),
    )


@pytest.fixture
def case(monkeypatch):
    with (
        published_topology(page_size=64),
        envs.SGLANG_USE_AITER_UNIFIED_ATTN.override(True),
    ):
        backend = aiter_backend.AiterAttnBackend(_runner(), skip_prefill=True)
    backend._rope_fp8_q_enabled = True
    backend.use_mla = False
    backend.dcp_world_size = 1
    backend.use_triton_unified_attention = True
    backend.kv_cache_is_vectorized_5d = False
    backend.use_sliding_window_kv_pool = False
    backend.use_muse_attention_paths = False
    backend.page_size = 64
    backend.kv_cache_dtype = aiter_backend.fp8_dtype
    backend.input_dtype = torch.bfloat16
    backend.q_scale = torch.ones(1)
    backend.k_scale = torch.tensor([0.2])
    backend.v_scale = torch.tensor([0.3])
    kc = torch.zeros(128, 2, 64, dtype=backend.kv_cache_dtype)
    vc = torch.zeros_like(kc)
    kv = SimpleNamespace(key=lambda: kc, value=lambda: vc, kv=lambda: (kc, vc))
    backend.token_to_kv_pool = SimpleNamespace(
        page_size=64,
        requires_physical_write_loc=False,
        layer_router=SimpleNamespace(read=lambda _: kv, sub_pool=lambda _: None),
    )
    backend.forward_metadata = SimpleNamespace(
        kv_indices=torch.tensor([[0], [1]], dtype=torch.int32),
        swa_page_table=None,
        qo_indptr=torch.arange(3, dtype=torch.int32),
        max_q_len=1,
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=4,
        tp_k_head_num=2,
        tp_v_head_num=2,
        head_dim=64,
        qk_head_dim=64,
        v_head_dim=64,
        is_cross_attention=False,
        sliding_window_size=-1,
        scaling=0.125,
        logit_cap=0.0,
        k_scale=backend.k_scale,
        v_scale=backend.v_scale,
        rope_output_dtype=None,
        rotary_emb=_FusedRope(),
        allow_fused_kv_store=True,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        spec_info=None,
        batch_size=2,
        seq_lens=torch.ones(2, dtype=torch.int32),
        out_cache_loc=torch.tensor([0, 64]),
    )
    monkeypatch.setattr(aiter_backend, "_is_gfx1250_device", lambda: True)
    monkeypatch.setattr(aiter_backend, "_muse_gfx95_like", lambda: False)
    return backend, layer, batch, kc.view(2, 64, 2, 64), vc.view(2, 64, 2, 64)


def dtype_for(case):
    backend, layer, batch, _, _ = case
    return backend.fp8_query_dtype(layer, batch)


@pytest.mark.parametrize(
    "target,field,value",
    [
        (0, "_rope_fp8_q_enabled", False),
        (0, "use_mla", True),
        (0, "dcp_world_size", 2),
        (0, "use_triton_unified_attention", False),
        (0, "kv_cache_is_vectorized_5d", True),
        (0, "page_size", 16),
        (0, "kv_cache_dtype", torch.bfloat16),
        (1, "is_cross_attention", True),
        (1, "v_head_dim", 128),
        (1, "tp_v_head_num", 1),
        # RoPE outside the fused writer (a model's own call) keeps 16-bit Q.
        (1, "rotary_emb", None),
        (1, "allow_fused_kv_store", False),
        (1, "rope_output_dtype", torch.bfloat16),
        (2, "forward_mode", ForwardMode.EXTEND),
        (2, "forward_mode", ForwardMode.MIXED),
        (2, "forward_mode", ForwardMode.TARGET_VERIFY),
        (2, "forward_mode", ForwardMode.IDLE),
        (2, "spec_info", object()),
    ],
)
def test_unsupported_batches_keep_original_q(case, target, field, value):
    setattr(case[target], field, value)
    assert dtype_for(case) is None
    backend, layer, batch, _, _ = case
    if field == "use_mla":
        return  # MLA brings its own FP8 decode Q: test_mla_fp8_q_is_not_rejected
    q = torch.empty(2, 256, dtype=aiter_backend.fp8_dtype)
    with pytest.raises(AssertionError, match="requested"):
        backend.forward_decode(q, None, None, layer, batch, save_kv_cache=False)


def test_mla_fp8_q_is_not_rejected(case):
    # DeepSeek-V2-style MLA (e.g. Kimi-K2.5) passes its own FP8 absorbed Q to
    # forward_decode; the fused-RoPE FP8-Q authorization must not reject it.
    backend, layer, batch, _, _ = case
    backend.use_mla = True
    q = torch.empty(2, 256, dtype=aiter_backend.fp8_dtype)
    expected = torch.randn(
        2, layer.tp_q_head_num, layer.v_head_dim, dtype=torch.bfloat16
    )
    mla = Mock(return_value=expected)
    backend._forward_mla_decode = mla
    output = backend.forward_decode(q, None, None, layer, batch, save_kv_cache=False)
    mla.assert_called_once()
    torch.testing.assert_close(output, expected.flatten(1))


def test_unsupported_device_arena_and_rope(case, monkeypatch):
    backend, layer, _, _, _ = case
    monkeypatch.setattr(aiter_backend, "_is_gfx1250_device", lambda: False)
    assert dtype_for(case) is None
    monkeypatch.setattr(aiter_backend, "_is_gfx1250_device", lambda: True)
    backend.token_to_kv_pool.requires_physical_write_loc = True
    assert dtype_for(case) is None
    backend.token_to_kv_pool.requires_physical_write_loc = False
    layer.rotary_emb.can_fuse_kv_store = lambda head_dim: False
    assert dtype_for(case) is None


@pytest.mark.parametrize("wrong_dtype", [False, True])
def test_unrequested_fp8_q_is_rejected_before_reshape(case, wrong_dtype):
    backend, layer, batch, _, _ = case
    dtype = (
        (
            torch.float8_e4m3fnuz
            if backend.kv_cache_dtype == torch.float8_e4m3fn
            else torch.float8_e4m3fn
        )
        if wrong_dtype
        else backend.kv_cache_dtype
    )
    # Wrong shape would fail the first reshape if the authorization were late.
    q = torch.empty(1, dtype=dtype)
    with pytest.raises(AssertionError, match="requested"):
        backend.forward_decode(
            q, None, None, layer, batch, save_kv_cache=not wrong_dtype
        )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("output_dtype", [None, torch.bfloat16])
def test_writer_to_unified_attention_contract(case, monkeypatch, enabled, output_dtype):
    backend, _, batch, _, _ = case
    backend._rope_fp8_q_enabled = enabled
    fused_q = enabled and output_dtype is None
    layer = radix_attention.RadixAttention(
        4, 64, 0.125, 2, 0, rotary_emb=_FusedRope(), rope_output_dtype=output_dtype
    )
    layer.k_scale, layer.v_scale = backend.k_scale, backend.v_scale
    # The backend's decode entry; its generic forward() dispatch is not under test.
    consumer = SimpleNamespace(
        fp8_query_dtype=backend.fp8_query_dtype,
        forward=lambda q, k, v, layer, batch, save_kv_cache: backend.forward_decode(
            q, k, v, layer, batch, save_kv_cache=save_kv_cache
        ),
    )
    monkeypatch.setattr(radix_attention, "get_attn_backend", lambda: consumer)
    monkeypatch.setattr(radix_attention, "padded_extend_real_tokens", lambda *_: None)
    monkeypatch.setattr(model_utils, "enable_fused_set_kv_buffer", lambda _: True)
    monkeypatch.setattr(model_utils, "_is_hip", True)
    monkeypatch.setattr(
        model_utils, "get_token_to_kv_pool", lambda: backend.token_to_kv_pool
    )
    monkeypatch.setattr(model_utils, "get_kv_layers", lambda: backend.kv_layers)
    written = {}

    def writer(**kwargs):
        # Stand in for GPU RoPE: fill the requested output and return its view.
        output = kwargs["q_out"]
        output.copy_(kwargs["q"])
        written["q_out"] = output
        return (
            output.view(2, -1),
            kwargs["k_out"],
            kwargs["key_cache"],
            kwargs["value_cache"],
        )

    monkeypatch.setattr(rotary_base, "_is_hip", True)
    monkeypatch.setattr(
        rotary_base, "fused_qk_rope_reshape_and_cache", writer, raising=False
    )
    quant = Mock(
        side_effect=lambda q, scale: (q.to(backend.kv_cache_dtype), backend.q_scale)
    )
    attention = Mock()
    monkeypatch.setattr(aiter_backend, "scaled_fp8_quant", quant)
    monkeypatch.setattr(aiter_backend, "unified_attention", attention, raising=False)
    q = torch.randn(2, 256, dtype=torch.bfloat16)
    k = torch.randn(2, 128, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    before = q.clone()
    layer(q, k, v, batch, positions=torch.arange(2))
    torch.testing.assert_close(q, before)
    assert (written["q_out"].dtype == backend.kv_cache_dtype) is fused_q
    assert quant.call_count == (0 if fused_q else 1)
    observed = attention.call_args.kwargs
    assert observed["q"].dtype == backend.kv_cache_dtype
    assert observed["q_descale"] is backend.q_scale
    assert observed["k_descale"] is backend.k_scale
    assert observed["v_descale"] is backend.v_scale


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
