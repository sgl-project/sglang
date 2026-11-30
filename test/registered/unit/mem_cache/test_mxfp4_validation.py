"""Launch guards for the ROCm native mxfp4_ds_mla latent KV cache."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.mxfp4_validation import (
    validate_mxfp4_args,
    validate_mxfp4_model,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def config(**changes):
    defaults = dict(
        model_path="/models/kimi-k31",
        kv_cache_dtype="mxfp4_ds_mla",
        device="cuda",
        page_size=1,
        attention_backend="dsa",
        dsa_prefill_backend="triton",
        dsa_decode_backend="triton",
    )
    return ServerArgs(**(defaults | changes))


@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("disable_radix_cache", [False, True])
def test_native_device_radix_is_admitted(page_size, disable_radix_cache):
    cfg = config(page_size=page_size, disable_radix_cache=disable_radix_cache)
    validate_mxfp4_args(cfg, is_hip=True)


def test_effective_phase_backends_override_global_attention_backend():
    cfg = config(
        attention_backend="triton",
        prefill_attention_backend="dsa",
        decode_attention_backend="dsa",
    )
    validate_mxfp4_args(cfg, is_hip=True)


@pytest.mark.parametrize(
    "field,value",
    dict(
        enable_hisparse=True,
        enable_hierarchical_cache=True,
        enable_lmcache=True,
        enable_flexkv=True,
        enable_session_radix_cache=True,
        radix_cache_backend="custom",
        enable_unified_memory=True,
        enable_page_major_kv_layout=True,
        enable_unified_cache_external_linker=True,
        enable_linker_mla_dedup=True,
        enable_kv_cache_sharding=True,
        disaggregation_mode="prefill",
        enable_pd_role_switch=True,
        disaggregation_decode_enable_radix_cache=True,
        disaggregation_decode_enable_offload_kvcache=True,
        disaggregation_decode_retraction_backup="host_pool",
        disaggregation_decode_host_receive_threshold=0.5,
        prefill_only_disable_kv_cache=True,
        speculative_algorithm="DFLASH",
        quantization_param_path="scales.json",
        enable_dsa_fp4_indexer=True,
        enable_fp4_indexer=True,
        enable_amd_monokernel=True,
        page_size=32,
        dsa_paged_mqa_logits_backend="deepgemm",
        dsa_prefill_backend="aiter",
        dsa_decode_backend="aiter",
        dcp_size=2,
        attn_cp_size=2,
        enable_prefill_cp=True,
        attention_backend="triton",
    ).items(),
)
def test_unsupported_flags(field, value):
    match = "--" + field.replace("_", "-")
    if field in ("dcp_size", "attn_cp_size", "enable_prefill_cp"):
        match = "requires DCP1"
    elif field == "attention_backend":
        match = "requires the DSA attention backend"
    with pytest.raises(ValueError, match=match):
        validate_mxfp4_args(config(**{field: value}), is_hip=True)


def test_other_dtype_returns_early_but_native_draft_is_rejected():
    cfg = SimpleNamespace(kv_cache_dtype="auto", speculative_draft_kv_cache_dtype=None)
    validate_mxfp4_args(cfg, is_hip=False)
    cfg.speculative_draft_kv_cache_dtype = "mxfp4_ds_mla"
    with pytest.raises(ValueError, match="does not support speculative draft pools"):
        validate_mxfp4_args(cfg, is_hip=False)


def test_native_cache_requires_rocm_and_kimi_k31():
    with pytest.raises(ValueError, match="requires ROCm"):
        validate_mxfp4_args(config(), is_hip=False)
    model = SimpleNamespace(hf_config=SimpleNamespace(architectures=["OtherModel"]))
    with pytest.raises(ValueError, match="only supports KimiK31"):
        validate_mxfp4_model(model)
    no_dsa = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"]),
        dtype=torch.bfloat16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    with pytest.raises(ValueError, match="only supports KimiK31"):
        validate_mxfp4_model(no_dsa)


def test_native_cache_requires_identity_k_scale():
    from sglang.srt.layers.attention.dsa_backend import _validate_mxfp4_k_scales
    from sglang.srt.layers.radix_attention import RadixAttention

    attention = RadixAttention(1, 64, 0.125, 1, layer_id=2)
    for scale in (None, 1.0):
        attention.k_scale_float = scale
        _validate_mxfp4_k_scales(attention)
    attention.k_scale_float = 0.5
    with pytest.raises(ValueError, match="non-identity per-tensor k_scale"):
        _validate_mxfp4_k_scales(attention)


def test_uint8_row_sizing_requires_native_recipe(monkeypatch):
    from sglang.srt.mem_cache import kv_cache_configurator as pools
    from sglang.srt.runtime_context import get_context

    hf = SimpleNamespace(
        architectures=["KimiK31ForConditionalGeneration"], index_topk=2048
    )
    model = SimpleNamespace(hf_config=hf, hf_text_config=hf, dtype=torch.bfloat16)
    model.kv_lora_rank, model.qk_rope_head_dim = 512, 64
    monkeypatch.setattr(pools, "_is_hip", True)
    kwargs = dict(model_config=model, kv_cache_dtype=torch.uint8)
    with get_context().override_server_args(
        kv_cache_dtype="mxfp4_ds_mla",
        dsa_prefill_backend="triton",
        dsa_decode_backend="triton",
    ):
        assert pools.calculate_mla_kv_cache_dim(**kwargs) == 400
    with get_context().override_server_args(
        kv_cache_dtype="auto",
        dsa_prefill_backend="triton",
        dsa_decode_backend="triton",
    ):
        with pytest.raises(ValueError, match="requires ROCm Triton DSA with mxfp4_ds_mla"):
            pools.calculate_mla_kv_cache_dim(**kwargs)


def test_kv_pool_wrappers_forward_mxfp4_flag():
    from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MLATokenToKVPool

    mla = MLATokenToKVPool.__new__(MLATokenToKVPool)
    hybrid = HybridLinearKVPool.__new__(HybridLinearKVPool)
    hybrid.full_kv_pool = mla
    mla.dsa_kv_cache_store_mxfp4 = False
    assert hybrid.dsa_kv_cache_store_mxfp4 is False
    mla.dsa_kv_cache_store_mxfp4 = True
    assert hybrid.dsa_kv_cache_store_mxfp4 is True
    hybrid.full_kv_pool = SimpleNamespace()
    assert hybrid.dsa_kv_cache_store_mxfp4 is False

    routed = RoutedKVCache.__new__(RoutedKVCache)
    routed._owner_view = SimpleNamespace()
    assert routed.dsa_kv_cache_store_mxfp4 is False
    routed._owner_view = SimpleNamespace(dsa_kv_cache_store_mxfp4=True)
    assert routed.dsa_kv_cache_store_mxfp4 is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
