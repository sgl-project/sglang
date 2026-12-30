from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention import aiter_backend
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

_BATCH_SIZE = 2


class _MHAPool:
    start_layer = 0
    layer_num = 1
    requires_physical_write_loc = False

    def __init__(self, kv_cache_layout):
        self.kv_cache_layout = kv_cache_layout
        self.layer_router = PlainPoolRouter(self, "full")

    def get_value_buffer(self, _layer_id):
        return torch.empty(1, 1, 8, 128)


def init_mha_backend(
    kv_cache_layout,
    *,
    spec_algorithm=SpeculativeAlgorithm.NONE,
    sliding_window_size=None,
):
    pool = _MHAPool(kv_cache_layout)
    model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        is_multimodal=False,
        num_attention_heads=32,
        head_dim=128,
        get_num_kv_heads=lambda _tp_size: 8,
        attention_arch=AttentionArch.MHA,
        context_len=4096,
        hf_config=SimpleNamespace(model_type="llama"),
    )
    model_runner = SimpleNamespace(
        model_config=model_config,
        device=torch.device("cpu"),
        kv_cache_dtype=torch.bfloat16,
        req_to_token_pool=SimpleNamespace(
            req_to_token=None, size=_BATCH_SIZE, row_width=4096
        ),
        runner_ids=None,
        token_to_kv_pool=pool,
        is_draft_worker=spec_algorithm != SpeculativeAlgorithm.NONE,
        spec_algorithm=spec_algorithm,
        sliding_window_size=sliding_window_size,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: pool),
    )
    spec = SimpleNamespace(
        speculative_num_draft_tokens=None,
        speculative_num_steps=None,
        speculative_algorithm=(
            None if spec_algorithm == SpeculativeAlgorithm.NONE else spec_algorithm.name
        ),
    )
    parallel = SimpleNamespace(attn_tp_size=1, attn_dcp_size=1)
    exec_config = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False)
    )
    with (
        patch.object(
            aiter_backend, "get_schedule", lambda: SimpleNamespace(page_size=1)
        ),
        patch.object(aiter_backend, "get_exec", lambda: exec_config),
        patch.object(aiter_backend, "get_spec", lambda: spec),
        patch.object(aiter_backend, "get_parallel", lambda: parallel),
        get_context().override_server_args(enable_unified_memory=False),
    ):
        return aiter_backend.AiterAttnBackend(model_runner, skip_prefill=True)
