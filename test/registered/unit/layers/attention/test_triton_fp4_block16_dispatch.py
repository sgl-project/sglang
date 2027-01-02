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
"""Unit tests for TritonAttnBackend FP4-MX block-16 dispatch, layout gating, and caching."""

from __future__ import annotations

import logging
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
    """Minimal CUDA-flagged raw KV buffer stub for CPU dispatch unit tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        strides: tuple[int, ...] | None = None,
        is_cuda: bool = True,
    ):
        self.shape = shape
        self.ndim = len(shape)
        self.is_cuda = is_cuda
        if strides is None:
            computed = []
            acc = 1
            for dim in reversed(shape):
                computed.append(acc)
                acc *= dim
            strides = tuple(reversed(computed))
        self._strides = strides

    def stride(self, dim: int) -> int:
        return self._strides[dim]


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
        raw_k=None,
        raw_v=None,
        raw_ks=None,
        raw_vs=None,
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
        self._raw_k = raw_k or _FakeCudaRawTensor((pool_size, kv_heads, head_dim // 2))
        self._raw_v = raw_v or _FakeCudaRawTensor((pool_size, kv_heads, head_dim // 2))
        self._raw_ks = raw_ks or _FakeCudaRawTensor(
            (pool_size, (kv_heads * head_dim) // 16)
        )
        self._raw_vs = raw_vs or _FakeCudaRawTensor(
            (pool_size, (kv_heads * head_dim) // 16)
        )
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


@pytest.mark.parametrize("page_size", [1, 16])
def test_flat_fp4_mx_uses_fast_paths_across_page_sizes(page_size):
    """Flat 3D FP4-MX pools use fused decode and identity-indexed compact extend
    for both page_size=1 and page_size=16."""
    pool = _FakeKVPool(quant_method=FP4MXBlock16KVCacheMethod())
    backend = _make_backend(pool, page_size=page_size)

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

    def _record_gather(k_fp4, k_scale, v_fp4, v_scale, kv_indices, **kwargs):
        gather_calls.append((kv_indices, kwargs))
        rows = kv_indices.numel() if kv_indices is not None else k_fp4.shape[0]
        out = torch.zeros((rows, 4, 64), dtype=torch.bfloat16)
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

    # Standard decode uses fused FP4-MX kernel without full-pool dequantization.
    backend.forward_decode(q, k, v, layer, decode_batch, save_kv_cache=False)
    assert len(fp4_decode_calls) == 1
    assert len(fallback_decode_calls) == 0
    assert pool.plain_read_calls == 0
    assert 0 in waited_layers

    # DCP decode stays on the regular decode_attention_fwd path (writer rejects DCP).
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
    assert len(fp4_decode_calls) == 1
    assert len(fallback_decode_calls) == 1
    backend.dcp_size = 1
    pool.plain_read_calls = 0

    # Compact prefix extend passes kv_indptr and uses identity_kv_indices=True without arange.
    kv_indptr = torch.tensor([0, 3, 6], dtype=torch.int32)
    kv_indices = torch.tensor([10, 11, 12, 20, 21, 22], dtype=torch.int32)
    with patch.object(
        torch, "arange", side_effect=AssertionError("unexpected arange launch")
    ):
        ck, cv, cidx, cpage, is_identity = backend._read_extend_kv_for_indices(
            0,
            kv_indices,
            ForwardMode.EXTEND,
            kv_indptr=kv_indptr,
            allow_identity_indices=True,
        )
    assert len(gather_calls) == 1
    assert gather_calls[0][1]["kv_indptr"] is kv_indptr
    assert ck.shape == (6, 4, 64)
    assert cv.shape == (6, 4, 64)
    assert cidx is kv_indices
    assert cpage == 1
    assert is_identity is True
    assert pool.plain_read_calls == 0

    # Consumers that require explicit IDs (e.g. unified deterministic extend) still get arange.
    ck2, cv2, cidx2, cpage2, is_identity2 = backend._read_extend_kv_for_indices(
        0,
        kv_indices,
        ForwardMode.EXTEND,
        kv_indptr=kv_indptr,
        allow_identity_indices=False,
    )
    assert len(gather_calls) == 2
    assert gather_calls[1][1]["kv_indptr"] is kv_indptr
    assert torch.equal(cidx2, torch.arange(6, dtype=torch.int32))
    assert cpage2 == 1
    assert is_identity2 is False

    # forward_extend with k=None, v=None gathers cache_loc and sets identity_kv_indices=True.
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
    assert len(gather_calls) == 4  # 2 earlier + 1 for k/v read + 1 for kv_indices
    assert gather_calls[3][1]["kv_indptr"] is backend.forward_metadata.kv_indptr
    assert len(extend_calls) == 1
    assert extend_calls[0][1]["page_size"] == 1
    assert extend_calls[0][1]["identity_kv_indices"] is True
    assert pool.plain_read_calls == 0

    # Shared prefixes can exceed the pool in both prefill and mixed batches.
    shared_ids = torch.arange(768, dtype=torch.int32).repeat(2)
    shared_indptr = torch.tensor([0, 768, 1536], dtype=torch.int32)
    for mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
        gather_calls.clear()
        pk, pv, ids, ps, identity = backend._read_extend_kv_for_indices(
            0,
            shared_ids,
            mode,
            kv_indptr=shared_indptr,
            allow_identity_indices=True,
        )
        assert pool.plain_read_calls == 0
        assert pk.shape == pv.shape == (1024, 4, 64)
        assert ids is shared_ids and ps == page_size and not identity
        assert len(gather_calls) == 1 and gather_calls[0][0] is None


def test_e4m3_block16_is_not_dispatched_on_triton_backend():
    """FP4-E4M3 block-16 is restricted to compressed QSA and skipped by Triton."""
    pool = _FakeKVPool(quant_method=FP4E4M3Block16KVCacheMethod())
    backend = _make_backend(pool, page_size=1)

    assert backend._fp4_block16_kv_enabled is False
    assert backend._get_fp4_block16_raw_kv(0) is None
    assert pool.raw_read_calls == 0


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"raw_k": _FakeCudaRawTensor((64, 16, 4, 32))},  # 4D non-flat layout
        {
            "raw_k": _FakeCudaRawTensor((1024, 4, 32), strides=(256, 64, 2))
        },  # strided inner dim
        {
            "raw_ks": _FakeCudaRawTensor((1024, 4, 4), strides=(32, 8, 2))
        },  # strided scale
        {"raw_k": _FakeCudaRawTensor((1024, 4, 32), is_cuda=False)},  # non-CUDA buffer
    ],
)
def test_non_flat_raw_layout_falls_back_and_logs_once(bad_kwargs, caplog):
    pool = _FakeKVPool(quant_method=FP4MXBlock16KVCacheMethod(), **bad_kwargs)
    backend = _make_backend(pool, page_size=16)

    with caplog.at_level(
        logging.WARNING, logger="sglang.srt.layers.attention.triton_backend"
    ):
        assert backend._get_fp4_block16_raw_kv(0) is None
        assert backend._get_fp4_block16_raw_kv(1) is None
    warnings = [
        r for r in caplog.records if "Falling back to full-pool FP4-MX" in r.message
    ]
    assert len(warnings) == 1

    kv_indices = torch.tensor([0, 1, 2], dtype=torch.int32)
    kb, vb, out_indices, out_page_size, is_identity = (
        backend._read_extend_kv_for_indices(
            0, kv_indices, ForwardMode.EXTEND, allow_identity_indices=True
        )
    )
    assert kb is pool._k_plain
    assert vb is pool._v_plain
    assert out_indices is kv_indices
    assert out_page_size == 16
    assert is_identity is False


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
    assert raw[4] is torch.bfloat16

    # Swapping back disables it again.
    backend.token_to_kv_pool = plain_pool
    assert backend._get_fp4_block16_raw_kv(0) is None
    assert backend._fp4_block16_kv_enabled is False


@pytest.mark.parametrize(
    "q_heads,kv_heads,use_pdl,expect_grouped,expect_stage2_pdl",
    [
        (16, 8, True, True, True),
        (16, 8, False, True, False),
        (8, 8, True, False, False),
        (8, 8, False, False, False),
    ],
)
def test_decode_attention_fp4_block16_pdl_launch_contract(
    q_heads, kv_heads, use_pdl, expect_grouped, expect_stage2_pdl
):
    """Stage 1 must never launch with launch_pdl=True (it reads upstream Q/KV without
    gdc_wait); only grouped Stage 1 triggers Stage 2 via USE_PDL/gdc_launch_dependents."""
    import sglang.kernels.ops.attention.fp4_block16_attention as fp4_attn

    batch, head_dim, pool_size, max_kv_splits = 2, 64, 64, 4
    q = torch.zeros((batch, q_heads, head_dim), dtype=torch.bfloat16)
    k_fp4 = torch.zeros((pool_size, kv_heads, head_dim // 2), dtype=torch.uint8)
    v_fp4 = torch.zeros((pool_size, kv_heads, head_dim // 2), dtype=torch.uint8)
    k_scale = torch.zeros((pool_size, (kv_heads * head_dim) // 16), dtype=torch.uint8)
    v_scale = torch.zeros((pool_size, (kv_heads * head_dim) // 16), dtype=torch.uint8)
    o = torch.zeros_like(q)
    kv_indptr = torch.tensor([0, 4, 8], dtype=torch.int32)
    kv_indices = torch.arange(8, dtype=torch.int32)
    attn_logits = torch.zeros((batch, q_heads, max_kv_splits, head_dim))
    attn_lse = torch.zeros((batch, q_heads, max_kv_splits))
    num_kv_splits = torch.tensor([2, 2], dtype=torch.int32)

    grouped_calls: list[dict] = []
    mha_calls: list[dict] = []
    stage2_calls: list[dict] = []

    class _RecordingKernel:
        def __init__(self, sink: list[dict]):
            self._sink = sink

        def __getitem__(self, _grid):
            def _launch(*_args, **kwargs):
                self._sink.append(kwargs)

            return _launch

    with (
        patch.object(
            fp4_attn,
            "_fwd_grouped_kernel_fp4_block16_stage1",
            _RecordingKernel(grouped_calls),
        ),
        patch.object(
            fp4_attn,
            "_fwd_kernel_fp4_block16_stage1",
            _RecordingKernel(mha_calls),
        ),
        patch.object(
            fp4_attn,
            "_decode_softmax_reducev_fwd",
            side_effect=lambda *_args, **kwargs: stage2_calls.append(kwargs),
        ),
    ):
        fp4_attn.decode_attention_fp4_block16_fwd(
            q,
            k_fp4,
            k_scale,
            v_fp4,
            v_scale,
            o,
            kv_indptr,
            kv_indices,
            attn_logits,
            attn_lse,
            num_kv_splits,
            max_kv_splits,
            head_dim**-0.5,
            use_pdl=use_pdl,
        )

    assert len(stage2_calls) == 1
    assert stage2_calls[0]["use_pdl"] is expect_stage2_pdl
    if expect_grouped:
        assert len(grouped_calls) == 1
        assert len(mha_calls) == 0
        assert "launch_pdl" not in grouped_calls[0]
        assert grouped_calls[0]["USE_PDL"] is use_pdl
    else:
        assert len(mha_calls) == 1
        assert len(grouped_calls) == 0
        assert "launch_pdl" not in mha_calls[0]
        assert "USE_PDL" not in mha_calls[0]


def test_decode_attention_fp4_block16_caps_large_split_grid():
    """Large deterministic split budgets (e.g. max_kv_splits=65536) must cap gridDim.z
    via SPLIT_STRIDE (matching decode_attention._decode_grouped_att_m_fwd)."""
    import sglang.kernels.ops.attention.fp4_block16_attention as fp4_attn

    batch, q_heads, kv_heads, head_dim = 1, 16, 8, 64
    max_kv_splits = 65536
    q = torch.zeros((batch, q_heads, head_dim), dtype=torch.float16)
    k_fp4 = torch.zeros((8, kv_heads, head_dim // 2), dtype=torch.uint8)
    v_fp4 = torch.zeros((8, kv_heads, head_dim // 2), dtype=torch.uint8)
    k_scale = torch.zeros((8, (kv_heads * head_dim) // 16), dtype=torch.uint8)
    v_scale = torch.zeros((8, (kv_heads * head_dim) // 16), dtype=torch.uint8)
    o = torch.zeros_like(q)
    kv_indptr = torch.tensor([0, 4], dtype=torch.int32)
    kv_indices = torch.arange(4, dtype=torch.int32)
    attn_logits = torch.empty((batch, q_heads, max_kv_splits, head_dim)).as_strided(
        (batch, q_heads, max_kv_splits, head_dim), (0, 0, 0, 1)
    )
    attn_lse = torch.empty((batch, q_heads, max_kv_splits)).as_strided(
        (batch, q_heads, max_kv_splits), (0, 0, 1)
    )
    num_kv_splits = torch.tensor([4], dtype=torch.int32)

    recorded: list[tuple[tuple[int, int, int], dict]] = []

    class _GridRecorder:
        def __getitem__(self, grid):
            def _launch(*_args, **kwargs):
                recorded.append((grid, kwargs))

            return _launch

    with (
        patch.object(
            fp4_attn, "_fwd_grouped_kernel_fp4_block16_stage1", _GridRecorder()
        ),
        patch.object(fp4_attn, "_decode_softmax_reducev_fwd"),
        patch.object(fp4_attn, "_device_core_count", return_value=132),
    ):
        fp4_attn.decode_attention_fp4_block16_fwd(
            q,
            k_fp4,
            k_scale,
            v_fp4,
            v_scale,
            o,
            kv_indptr,
            kv_indices,
            attn_logits,
            attn_lse,
            num_kv_splits,
            max_kv_splits,
            head_dim**-0.5,
            kv_dtype=torch.bfloat16,
        )

    assert len(recorded) == 1
    grid, kwargs = recorded[0]
    assert grid[2] < 65536
    assert kwargs["SPLIT_STRIDE"] == grid[2]
    assert kwargs["SPLIT_STRIDE"] > 0
    assert kwargs["KV_DTYPE"] == fp4_attn.tl.bfloat16


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
