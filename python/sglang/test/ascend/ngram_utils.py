"""Shared fixtures for NGRAM attention and graph metadata tests."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.hardware_backend.npu.attention import ascend_backend
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def make_ngram_backend(
    bs,
    draft_tokens,
    page_size,
    *,
    device="npu",
    kv_pool=None,
    mla_heads=None,
    is_ngram=True,
):
    """Construct a single-rank verify backend with two KV pages per request."""
    use_mla = mla_heads is not None
    dtype = kv_pool.dtype if use_mla else torch.bfloat16
    model_config = SimpleNamespace(
        dtype=dtype,
        attention_arch=AttentionArch.MLA if use_mla else AttentionArch.MHA,
        hf_config=SimpleNamespace(architectures=[]),
    )
    if use_mla:
        model_config.num_attention_heads = mla_heads
        model_config.kv_lora_rank = kv_pool.kv_lora_rank
        model_config.qk_rope_head_dim = kv_pool.qk_rope_head_dim
        model_config.qk_nope_head_dim = 128
    row_width = 2 * page_size
    runner = SimpleNamespace(
        device=device,
        dtype=dtype,
        is_draft_worker=False,
        page_size=page_size,
        model_config=model_config,
        kv_cache_dtype=dtype,
        kv_cache_configurator=SimpleNamespace(modelslim_cache_layout=None),
        req_to_token_pool=SimpleNamespace(
            row_width=row_width,
            req_to_token=torch.arange(bs * row_width, device=device).view(
                bs, row_width
            ),
        ),
        token_to_kv_pool=kv_pool,
        use_mla_backend=use_mla,
        spec_algorithm=SpeculativeAlgorithm.NGRAM
        if is_ngram
        else SpeculativeAlgorithm.EAGLE,
        is_hybrid_swa=False,
        server_args=SimpleNamespace(dllm_algorithm=None),
    )
    with (
        get_parallel().override(
            attn_tp_size=1, attn_cp_size=1, attn_dcp_size=1, attn_dcp_rank=0
        ),
        patch.object(
            ascend_backend,
            "get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=draft_tokens),
        ),
    ):
        return ascend_backend.AscendAttnBackend(runner)
