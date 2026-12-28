from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention import aiter_backend
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def init_mla_prefill_backend(*, device="cpu", num_heads=16, extended=True):
    pool = SimpleNamespace(
        start_layer=0,
        layer_num=1,
        requires_physical_write_loc=False,
        kv_cache_layout="nhd",
    )
    pool.layer_router = PlainPoolRouter(pool, "full")
    architecture = (
        "KimiK3ForConditionalGeneration" if extended else "DeepseekV3ForCausalLM"
    )
    model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        is_multimodal=False,
        num_attention_heads=num_heads,
        head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=128,
        get_num_kv_heads=lambda _tp_size: num_heads,
        attention_arch=AttentionArch.MLA,
        context_len=4096,
        hf_config=SimpleNamespace(
            architectures=[architecture], model_type="deepseek_v3"
        ),
    )
    model_runner = SimpleNamespace(
        model_config=model_config,
        device=torch.device(device),
        decode_attention_backend_str="aiter",
        kv_cache_dtype=torch.bfloat16,
        req_to_token_pool=SimpleNamespace(req_to_token=None, size=3, row_width=4096),
        runner_ids=None,
        token_to_kv_pool=pool,
        is_draft_worker=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        sliding_window_size=None,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: pool),
    )
    with (
        get_context().override_server_args(page_size=1, attention_backend="aiter"),
        patch.multiple(
            aiter_backend,
            _use_fp8_prefill_attn=True,
            _use_mla_ps_kernel=False,
            fast_mode=False,
            intra_batch_mode=False,
        ),
    ):
        return aiter_backend.AiterAttnBackend(
            model_runner=model_runner, skip_prefill=True
        )
