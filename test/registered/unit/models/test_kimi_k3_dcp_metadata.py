"""Kimi DCP must keep prefix indices even when the sharded DSA backend gathers KV."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from sglang.srt.layers.dcp import layout, planner
from sglang.srt.models import kimi_k3
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "gfx95,sharded,k31,prefill,decode,need_buffer",
    [
        (True, True, True, "dsa", "dsa", False),
        (True, False, True, "dsa", "dsa", True),
        (True, True, False, "dsa", "dsa", True),
        (False, True, True, "dsa", "dsa", True),
        (True, True, True, "aiter", "dsa", True),
        (True, True, True, "dsa", "aiter", True),
    ],
)
def test_kimi_dcp_prefill_metadata(
    monkeypatch, dtype, gfx95, sharded, k31, prefill, decode, need_buffer
):
    model = SimpleNamespace(
        config={
            "architectures": ["KimiK3LinearForCausalLM"],
            "index_topk": 2048 if k31 else None,
        }
    )
    backend = SimpleNamespace(
        prefill_attention_backend_str=prefill,
        decode_attention_backend_str=decode,
        runner_ids=SimpleNamespace(translate_dcp_read_ids=lambda ids: ids),
    )
    parallel = SimpleNamespace(
        dcp_enabled=True, dcp_rank=1, dcp_size=8, attn_dcp_size=8
    )
    monkeypatch.setattr(kimi_k3, "_is_npu", False)
    monkeypatch.setattr(kimi_k3, "_is_gfx95", gfx95)
    monkeypatch.setattr(kimi_k3, "get_attn_backend", lambda: backend)
    monkeypatch.setattr(layout, "_dsa_shards_index_k", sharded)
    monkeypatch.setattr(layout, "get_parallel", lambda: parallel)
    monkeypatch.setattr(planner, "get_parallel", lambda: parallel)
    monkeypatch.setattr(planner, "get_attn_backend", lambda: backend)
    monkeypatch.setattr(planner, "get_device", lambda: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(planner, "create_dcp_kv_indices", MagicMock())

    def prefix_indices(req, pool_indices, starts, lens, offsets, out, stride):
        out.copy_(torch.arange(out.numel()))

    plan = kimi_k3.KimiK3LinearForCausalLM.prepare_context_parallel_metadata_for_dcp
    metadata = plan(
        model,
        seq_lens=torch.tensor([19, 2]),
        extend_prefix_lens=torch.tensor([16, 0]),
        extend_prefix_lens_cpu=[16, 0],
        extend_seq_lens=torch.tensor([3, 2]),
        req_pool_indices=torch.tensor([0, 1]),
        req_to_token=torch.zeros((2, 24), dtype=torch.int32),
        seq_lens_sum=21,
        kv_buffer_shape=torch.Size((64, 1, 656)),
        kv_cache_dtype=dtype,
        kv_cache_device="cpu",
        create_chunked_prefix_cache_kv_indices_fn={(2,): prefix_indices},
    )
    assert metadata.dcp_local_prefix_kv_indices.tolist() == [1, 9]
    assert metadata.dcp_extend_prefix_lens_sum == 16
    assert metadata.dcp_kv_indptr.tolist() == [0, 19, 21]
    if need_buffer:
        assert metadata.dcp_kv_buffer.shape == (21, 1, 656)
        assert metadata.dcp_kv_buffer.dtype == dtype
    else:
        assert metadata.dcp_kv_buffer is None
