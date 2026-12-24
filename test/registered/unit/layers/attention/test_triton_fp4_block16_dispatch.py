# Copyright 2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Unit tests for TritonAttnBackend FP4 block-16 dispatch, page_size gating, and caching."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import PretrainedConfig

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.triton_backend import (
    ForwardMetadata,
    TritonAttnBackend,
)
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4E4M3Block16KVCacheMethod,
    FP4MXBlock16KVCacheMethod,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeCudaRawTensor:
    """Minimal 3D CUDA-flagged raw KV buffer stub for CPU dispatch unit tests."""

    def __init__(self, shape: tuple[int, ...]):
        self.shape = shape
        self.ndim = len(shape)
        self.is_cuda = True


class _FakeKVPool:
    def __init__(
        self,
        *,
        quant_method=None,
        pool_size: int = 1024,
        kv_heads: int = 4,
        head_dim: int = 64,
        layer_num: int = 2,
        start_layer: int = 0,
    ):
        self.is_quantized_kv_cache = quant_method is not None
        self.quant_method = quant_method
        self.layer_num = layer_num
        self.start_layer = start_layer
        self.layer_transfer_counter = None
        self.requires_physical_write_loc = False
        self._pool_size = pool_size
        self._kv_heads = kv_heads
        self._head_dim = head_dim
        self._k_plain = torch.zeros(
            (pool_size, kv_heads, head_dim), dtype=torch.bfloat16
        )
        self._v_plain = torch.zeros(
            (pool_size, kv_heads, head_dim), dtype=torch.bfloat16
        )
        self._raw_k = _FakeCudaRawTensor((pool_size, kv_heads, head_dim // 2))
        self._raw_v = _FakeCudaRawTensor((pool_size, kv_heads, head_dim // 2))
        self._raw_ks = _FakeCudaRawTensor((pool_size, kv_heads, head_dim // 16))
        self._raw_vs = _FakeCudaRawTensor((pool_size, kv_heads, head_dim // 16))
        self.plain_read_calls = 0
        self.raw_read_calls = 0
        self.layer_router = PlainPoolRouter(self, IdSpaceKind.FULL.value)

    def get_key_buffer(self, layer_id: int, scale=None):
        self.plain_read_calls += 1
        return self._k_plain

    def get_value_buffer(self, layer_id: int, scale=None):
        self.plain_read_calls += 1
        return self._v_plain

    def get_kv_buffer(self, layer_id: int):
        self.plain_read_calls += 1
        return self._k_plain, self._v_plain

    def get_raw_kv_buffer(self, layer_id: int):
        self.raw_read_calls += 1
        return self._raw_k, self._raw_v, self._raw_ks, self._raw_vs

    def get_v_head_dim(self) -> int:
        return self._head_dim


def _make_runner(pool: _FakeKVPool, *, page_size: int = 1):
    head_dim = pool._head_dim
    kv_heads = pool._kv_heads
    q_heads = kv_heads * 2
    model_config = SimpleNamespace(
        attention_arch=AttentionArch.MHA,
        hf_config=PretrainedConfig(),
        linear_attn_registry_result=None,
        head_dim=head_dim,
        v_head_dim=head_dim,
        swa_v_head_dim=head_dim,
        is_encoder_decoder=False,
        get_max_num_attention_heads=lambda: q_heads,
        get_num_kv_heads=lambda _tp, _dcp: kv_heads,
    )
    return SimpleNamespace(
        req_to_token_pool=SimpleNamespace(
            size=8,
            row_width=128,
            req_to_token=torch.zeros((8, 128), dtype=torch.int32),
        ),
        sliding_window_size=None,
        model_config=model_config,
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=None,
        page_size=page_size,
        runner_ids=SimpleNamespace(
            window_sub_pools=(),
            is_translating=False,
            window_storage=IdSpaceKind.FULL.value,
        ),
        is_draft_worker=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        kv_cache_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        gpu_id=0,
        decode_num_tokens_per_req=lambda: 1,
    )


def _make_layer(head_dim: int = 64, q_heads: int = 8, kv_heads: int = 4):
    return SimpleNamespace(
        layer_id=0,
        qk_head_dim=head_dim,
        v_head_dim=head_dim,
        tp_q_head_num=q_heads,
        tp_k_head_num=kv_heads,
        tp_v_head_num=kv_heads,
        k_scale=None,
        v_scale=None,
        logit_capping_method="tanh",
        logit_cap=0.0,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
        sliding_window_size=-1,
        scaling=head_dim**-0.5,
        xai_temperature_len=None,
        window_anchor_at_start=False,
    )


def _make_backend(pool: _FakeKVPool, *, page_size: int = 1) -> TritonAttnBackend:
    runner = _make_runner(pool, page_size=page_size)
    cfg = get_context().override_server_args(disable_cuda_graph=True)
    cfg.install()
    try:
        with patch(
            "sglang.srt.layers.attention.triton_backend.get_device_core_count",
            return_value=1,
        ):
            backend = TritonAttnBackend(runner)
    finally:
        cfg.restore()
    pool.plain_read_calls = 0
    pool.raw_read_calls = 0
    backend.forward_metadata = ForwardMetadata(
        attn_logits=torch.zeros((2, 8, 4, 64), dtype=torch.float32),
        attn_lse=torch.zeros((2, 8, 4), dtype=torch.float32),
        max_extend_len=4,
        num_kv_splits=torch.tensor([2, 2], dtype=torch.int32),
        kv_indptr=torch.tensor([0, 3, 6], dtype=torch.int32),
        kv_indices=torch.tensor([10, 11, 12, 20, 21, 22], dtype=torch.int32),
        qo_indptr=torch.tensor([0, 2, 4], dtype=torch.int32),
        custom_mask=None,
        mask_indptr=torch.zeros(3, dtype=torch.int64),
    )
    return backend


@pytest.mark.parametrize(
    "quant_cls,expected_ue8m0",
    [
        (FP4MXBlock16KVCacheMethod, True),
        (FP4E4M3Block16KVCacheMethod, False),
    ],
)
def test_page_size_one_uses_fp4_block16_decode_and_extend_fast_paths(
    quant_cls, expected_ue8m0
):
    quant_method = quant_cls()
    pool = _FakeKVPool(quant_method=quant_method)
    backend = _make_backend(pool, page_size=1)

    assert backend._fp4_block16_kv_enabled is True
    assert backend.decode_attention_fp4_block16_fwd is not None
    assert backend.gather_dequant_fp4_block16_kv is not None

    # Register layer_transfer_counter after __init__ (matching HiCache load-back).
    waited_layers = []
    pool.layer_transfer_counter = SimpleNamespace(
        wait_until=lambda idx: waited_layers.append(idx)
    )

    fp4_decode_calls = []
    fallback_decode_calls = []
    gather_calls = []

    def _record_fp4_decode(*args, **kwargs):
        fp4_decode_calls.append((args, kwargs))

    def _record_fallback_decode(*args, **kwargs):
        fallback_decode_calls.append((args, kwargs))

    def _record_gather(k_fp4, k_scale, v_fp4, v_scale, indices, **kwargs):
        gather_calls.append((indices.clone(), kwargs))
        out = torch.zeros((indices.numel(), 4, 64), dtype=torch.bfloat16)
        return out, out.clone()

    backend.decode_attention_fp4_block16_fwd = _record_fp4_decode
    backend.decode_attention_fwd = _record_fallback_decode
    backend.gather_dequant_fp4_block16_kv = _record_gather

    layer = _make_layer()
    q = torch.zeros((2, 8 * 64), dtype=torch.bfloat16)
    k = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    v = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    decode_batch = SimpleNamespace(
        batch_size=2,
        seq_lens_sum=6,
        forward_mode=ForwardMode.DECODE,
        out_cache_loc=torch.tensor([12, 22], dtype=torch.int32),
    )

    # Standard decode path uses fused FP4 kernel.
    backend.forward_decode(q, k, v, layer, decode_batch, save_kv_cache=False)
    assert len(fp4_decode_calls) == 1
    assert len(fallback_decode_calls) == 0
    assert fp4_decode_calls[0][1]["is_ue8m0"] is expected_ue8m0
    assert pool.plain_read_calls == 0
    assert 0 in waited_layers

    # DCP decode path also uses fused FP4 kernel when page_size == 1.
    backend.dcp_size = 2
    fake_group = SimpleNamespace(all_gather=lambda x, dim=1: x)
    with (
        patch(
            "sglang.srt.layers.attention.triton_backend.get_parallel",
            return_value=SimpleNamespace(dcp_group=fake_group),
        ),
        patch(
            "sglang.srt.layers.attention.triton_backend.use_symmetric_memory",
            return_value=nullcontext(),
        ),
        patch(
            "sglang.srt.layers.attention.triton_backend.cp_lse_ag_out_rs_mha",
            side_effect=lambda o_for_decode, _lse, _group: o_for_decode,
        ),
    ):
        backend.forward_decode(q, k, v, layer, decode_batch, save_kv_cache=False)
    assert len(fp4_decode_calls) == 2
    assert len(fallback_decode_calls) == 0
    assert fp4_decode_calls[1][1]["is_ue8m0"] is expected_ue8m0
    backend.dcp_size = 1

    # Extend row-selective path compacts kv_indices and returns page_size=1.
    kv_indices = torch.tensor([10, 11, 12, 20, 21, 22], dtype=torch.int32)
    ck, cv, cidx, cpage = backend._read_extend_kv_for_indices(
        0, kv_indices, ForwardMode.EXTEND
    )
    assert len(gather_calls) == 1
    assert gather_calls[0][1]["is_ue8m0"] is expected_ue8m0
    assert ck.shape == (6, 4, 64)
    assert cv.shape == (6, 4, 64)
    assert torch.equal(cidx, torch.arange(6, dtype=torch.int32))
    assert cpage == 1
    assert pool.plain_read_calls == 0

    # forward_extend with k=None, v=None also uses row-selective gather on page_size == 1.
    extend_calls = []
    backend.extend_attention_fwd = lambda *a, **kw: extend_calls.append((a, kw))
    q_ext = torch.zeros((4, 8 * 64), dtype=torch.bfloat16)
    extend_batch = SimpleNamespace(
        batch_size=2,
        forward_mode=ForwardMode.EXTEND,
        mha_one_shot=False,
        attn_attend_prefix_cache=False,
        out_cache_loc=torch.tensor([10, 11, 20, 21], dtype=torch.int32),
        extend_seq_lens_cpu=[2, 2],
    )
    backend.forward_extend(q_ext, None, None, layer, extend_batch, save_kv_cache=False)
    assert len(gather_calls) == 3  # 1 earlier + 1 for k/v read + 1 for kv_indices
    assert len(extend_calls) == 1
    assert extend_calls[0][1]["page_size"] == 1
    assert pool.plain_read_calls == 0


@pytest.mark.parametrize(
    "quant_cls", [FP4MXBlock16KVCacheMethod, FP4E4M3Block16KVCacheMethod]
)
def test_page_size_gt_one_falls_back_in_decode_and_extend(quant_cls):
    quant_method = quant_cls()
    pool = _FakeKVPool(quant_method=quant_method)
    backend = _make_backend(pool, page_size=16)

    assert backend._get_fp4_block16_raw_kv(0) is None
    assert pool.raw_read_calls == 0

    fp4_decode_calls = []
    fallback_decode_calls = []
    gather_calls = []

    backend.decode_attention_fp4_block16_fwd = lambda *a, **kw: fp4_decode_calls.append(
        (a, kw)
    )
    backend.decode_attention_fwd = lambda *a, **kw: fallback_decode_calls.append(
        (a, kw)
    )
    backend.gather_dequant_fp4_block16_kv = lambda *a, **kw: gather_calls.append(
        (a, kw)
    )

    layer = _make_layer()
    q = torch.zeros((2, 8 * 64), dtype=torch.bfloat16)
    k = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    v = torch.zeros((2, 4, 64), dtype=torch.bfloat16)
    decode_batch = SimpleNamespace(
        batch_size=2,
        seq_lens_sum=6,
        forward_mode=ForwardMode.DECODE,
        out_cache_loc=torch.tensor([12, 22], dtype=torch.int32),
    )

    # Standard decode must fall back to paged decode_attention_fwd(page_size=16).
    backend.forward_decode(q, k, v, layer, decode_batch, save_kv_cache=False)
    assert len(fp4_decode_calls) == 0
    assert len(fallback_decode_calls) == 1
    assert fallback_decode_calls[0][1]["page_size"] == 16
    assert pool.raw_read_calls == 0
    assert pool.plain_read_calls > 0

    # DCP decode must also fall back when page_size > 1.
    backend.dcp_size = 2
    fake_group = SimpleNamespace(all_gather=lambda x, dim=1: x)
    with (
        patch(
            "sglang.srt.layers.attention.triton_backend.get_parallel",
            return_value=SimpleNamespace(dcp_group=fake_group),
        ),
        patch(
            "sglang.srt.layers.attention.triton_backend.use_symmetric_memory",
            return_value=nullcontext(),
        ),
        patch(
            "sglang.srt.layers.attention.triton_backend.cp_lse_ag_out_rs_mha",
            side_effect=lambda o_for_decode, _lse, _group: o_for_decode,
        ),
    ):
        backend.forward_decode(q, k, v, layer, decode_batch, save_kv_cache=False)
    assert len(fp4_decode_calls) == 0
    assert len(fallback_decode_calls) == 2
    backend.dcp_size = 1

    # Extend must not gather-dequantize or override page_size when page_size > 1.
    kv_indices = torch.tensor([0, 1, 2], dtype=torch.int32)
    kb, vb, out_indices, out_page_size = backend._read_extend_kv_for_indices(
        0, kv_indices, ForwardMode.EXTEND
    )
    assert len(gather_calls) == 0
    assert kb is pool._k_plain
    assert vb is pool._v_plain
    assert out_indices is kv_indices
    assert out_page_size == 16

    # forward_extend with k=None, v=None must also fall back with page_size == 16.
    extend_calls = []
    backend.extend_attention_fwd = lambda *a, **kw: extend_calls.append((a, kw))
    q_ext = torch.zeros((4, 8 * 64), dtype=torch.bfloat16)
    extend_batch = SimpleNamespace(
        batch_size=2,
        forward_mode=ForwardMode.EXTEND,
        mha_one_shot=False,
        attn_attend_prefix_cache=False,
        out_cache_loc=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        extend_seq_lens_cpu=[2, 2],
    )
    backend.forward_extend(q_ext, None, None, layer, extend_batch, save_kv_cache=False)
    assert len(gather_calls) == 0
    assert len(extend_calls) == 1
    assert extend_calls[0][1]["page_size"] == 16
    assert pool.raw_read_calls == 0


def test_non_fp4_pool_caches_disabled_flag_and_pool_swap_refreshes():
    plain_pool = _FakeKVPool(quant_method=None)
    backend = _make_backend(plain_pool, page_size=1)
    assert backend._fp4_block16_kv_enabled is False

    # Hot path must short-circuit on cached boolean without touching kv_layers.read.
    with patch.object(
        plain_pool.layer_router,
        "read",
        side_effect=AssertionError("non-FP4 hot path should not read kv_layers"),
    ):
        assert backend._get_fp4_block16_raw_kv(0) is None
        assert backend._get_fp4_block16_raw_kv(1) is None

    # Swapping token_to_kv_pool (e.g. frozen-KV MTP draft) refreshes cache cleanly.
    fp4_pool = _FakeKVPool(quant_method=FP4MXBlock16KVCacheMethod())
    backend.token_to_kv_pool = fp4_pool
    raw = backend._get_fp4_block16_raw_kv(0)
    assert backend._fp4_block16_kv_enabled is True
    assert raw is not None
    assert raw[4] is True  # is_ue8m0

    # Swapping back disables it again.
    backend.token_to_kv_pool = plain_pool
    assert backend._get_fp4_block16_raw_kv(0) is None
    assert backend._fp4_block16_kv_enabled is False


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
