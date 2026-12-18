from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention import triton_backend
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import published_topology


def make_triton_backend(*, window, pool=None):
    if pool is None:
        pool = SimpleNamespace(
            start_layer=0,
            layer_num=1,
            get_value_buffer=lambda layer: torch.empty(8, 2, 4),
        )
        pool.layer_router = PlainPoolRouter(pool, "full")
    config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["DSparkDraftModel"]),
        attention_arch=AttentionArch.MHA,
        get_max_num_attention_heads=lambda: 4,
        get_num_kv_heads=lambda tp, dcp: 2,
        head_dim=4,
        v_head_dim=4,
        swa_v_head_dim=4,
        is_encoder_decoder=False,
    )
    runner = SimpleNamespace(
        model_config=config,
        device="cpu",
        gpu_id=0,
        page_size=1,
        is_draft_worker=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        sliding_window_size=window,
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=None,
        req_to_token_pool=SimpleNamespace(size=4, row_width=128, req_to_token=None),
        runner_ids=SimpleNamespace(
            window_sub_pools=(), is_translating=False, window_storage="full"
        ),
        decode_num_tokens_per_req=lambda: 2,
    )
    with (
        published_topology(speculative_eagle_topk=1),
        patch.object(triton_backend, "get_device_core_count", return_value=1),
        patch.object(triton_backend, "mambaish_config", return_value=None),
    ):
        return triton_backend.TritonAttnBackend(model_runner=runner)
