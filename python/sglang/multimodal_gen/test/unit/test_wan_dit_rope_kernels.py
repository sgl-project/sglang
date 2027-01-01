# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

from sglang.multimodal_gen.configs.cfg_policy import CFGBranch
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.runtime.distributed.parallelism import (
    cfg as cfg_parallel_utils,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    DENOISING_LOOP_STATE,
    set_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits import wanvideo
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    enable_breakable_cuda_graph,
)


def test_zero_scalar_reuses_singleton():
    z1 = wanvideo._get_zero_scalar(torch.device("cpu"), torch.bfloat16)
    z2 = wanvideo._get_zero_scalar(torch.device("cpu"), torch.bfloat16)
    assert z1 is z2
    assert z1.shape == (1,)
    assert z1.item() == 0.0


def test_derived_rope_cache_reuses_and_bounds_entries():
    model = object.__new__(wanvideo.WanTransformer3DModel)
    cos1 = torch.ones((16, 64), dtype=torch.float32)
    sin1 = torch.zeros((16, 64), dtype=torch.float32)

    cis1, cpx1, cs1 = model._derived_rope_tensors(cos1, sin1)
    cis2, cpx2, cs2 = model._derived_rope_tensors(cos1, sin1)

    assert cis1 is cis2
    assert cpx1 is cpx2
    assert cs1 is cs2

    cos2 = torch.ones((32, 64), dtype=torch.float32)
    sin2 = torch.zeros((32, 64), dtype=torch.float32)
    cos3 = torch.ones((48, 64), dtype=torch.float32)
    sin3 = torch.zeros((48, 64), dtype=torch.float32)
    model._derived_rope_tensors(cos2, sin2)
    model._derived_rope_tensors(cos3, sin3)

    assert len(model._rope_derived_cache) == 2

    cos4 = torch.ones((64, 64), dtype=torch.float32)
    sin4 = torch.zeros((64, 64), dtype=torch.float32)
    with patch.object(wanvideo, "is_device_stream_capturing", return_value=True):
        hit_cis, hit_cpx, _ = model._derived_rope_tensors(cos3, sin3)
        miss_cis, miss_cpx, _ = model._derived_rope_tensors(cos4, sin4)
    assert hit_cis is not None and hit_cpx is not None
    assert miss_cis is not None and miss_cpx is not None
    assert len(model._rope_derived_cache) == 2


def test_text_kvs_caches_context_and_supports_graph_capture():
    model = object.__new__(wanvideo.WanTransformer3DModel)
    nn.Module.__init__(model)
    model.layerwise_offload_managers = []

    kv_calls = 0

    attn2 = object.__new__(wanvideo.WanT2VCrossAttention)
    nn.Module.__init__(attn2)
    attn2.to_k = object.__new__(wanvideo.ColumnParallelLinear)
    attn2.to_v = object.__new__(wanvideo.ColumnParallelLinear)

    def _fake_project(context: torch.Tensor):
        nonlocal kv_calls
        kv_calls += 1
        return context + 1.0, context + 2.0

    attn2.project_context_kv = _fake_project

    block = object.__new__(wanvideo.WanTransformerBlock)
    nn.Module.__init__(block)
    block.attn2 = attn2
    model.blocks = nn.ModuleList([block])

    req = SimpleNamespace(extra={}, runtime_lora_scale=1.0)
    src_pos = torch.randn(1, 8, 16)
    ctx_pos = torch.randn(1, 8, 32, dtype=torch.bfloat16)
    src_neg = torch.randn(1, 8, 16)
    ctx_neg = torch.randn(1, 8, 32, dtype=torch.bfloat16)

    with set_forward_context(0, None, forward_batch=req):
        kvs1 = model._text_kvs(src_pos, ctx_pos)
        assert kvs1 is not None and kv_calls == 1
        assert model._text_kvs(src_pos, ctx_pos) is kvs1
        assert kv_calls == 1

        hit = model._lookup_cached_text_state(src_pos, ctx_pos.device, ctx_pos.dtype)
        assert hit is not None
        assert hit[0] is ctx_pos
        assert hit[1] is kvs1

        # A BCG static input keeps its identity across changes in conditioning.
        # Neither a hit nor a miss may capture request-owned projections.
        with enable_breakable_cuda_graph():
            assert (
                model._lookup_cached_text_state(src_pos, ctx_pos.device, ctx_pos.dtype)
                is None
            )
            assert model._text_kvs(src_pos, ctx_pos) is None
            assert model._text_kvs(src_neg, ctx_neg) is None
        assert kv_calls == 1

        # Pre-populated hits work during CUDA graph capture; misses bail out.
        with patch.object(wanvideo, "is_device_stream_capturing", return_value=True):
            cap_hit = model._lookup_cached_text_state(
                src_pos, ctx_pos.device, ctx_pos.dtype
            )
            assert cap_hit is not None and cap_hit[1] is kvs1
            assert model._text_kvs(src_pos, ctx_pos) is kvs1
            assert model._text_kvs(src_neg, ctx_neg) is None
        assert kv_calls == 1

        # Both CFG branches stay cached; changing runtime_lora_scale invalidates.
        kvs_neg = model._text_kvs(src_neg, ctx_neg)
        assert kvs_neg is not None and kv_calls == 2
        assert model._text_kvs(src_pos, ctx_pos) is kvs1
        req.runtime_lora_scale = 0.5
        assert (
            model._lookup_cached_text_state(src_pos, ctx_pos.device, ctx_pos.dtype)
            is None
        )
        kvs_new_scale = model._text_kvs(src_pos, ctx_pos)
        assert kvs_new_scale is not kvs1 and kv_calls == 3

    assert DENOISING_LOOP_STATE in req.extra


def test_cfg_parallel_skips_dead_cond_broadcast_when_postprocess_is_noop():
    class _DefaultConfig(PipelineConfig):
        pass

    class _CustomConfig(PipelineConfig):
        def postprocess_cfg_noise(self, batch, noise_pred, noise_pred_cond):
            return noise_pred + 0.0 * noise_pred_cond

    batch_noop = SimpleNamespace(cfg_normalization=0, guidance_rescale=0.0)
    batch_norm = SimpleNamespace(cfg_normalization=1.0, guidance_rescale=0.0)
    batch_rescale = SimpleNamespace(cfg_normalization=0, guidance_rescale=0.7)

    assert not cfg_parallel_utils._needs_cond_branch_for_postprocess(
        batch_noop, _DefaultConfig()
    )
    assert cfg_parallel_utils._needs_cond_branch_for_postprocess(
        batch_norm, _DefaultConfig()
    )
    assert cfg_parallel_utils._needs_cond_branch_for_postprocess(
        batch_rescale, _DefaultConfig()
    )
    assert cfg_parallel_utils._needs_cond_branch_for_postprocess(
        batch_noop, _CustomConfig()
    )

    fake_group = MagicMock()
    fake_group.broadcast.side_effect = lambda p, src=0: p
    branch0 = CFGBranch("conditional", True, {})
    branch1 = CFGBranch("unconditional", False, {})
    policy = SimpleNamespace(branches=[branch0, branch1])
    pred = torch.ones((1, 4), dtype=torch.bfloat16)

    with (
        patch.object(
            cfg_parallel_utils, "get_classifier_free_guidance_rank", return_value=1
        ),
        patch.object(
            cfg_parallel_utils,
            "get_local_torch_device",
            return_value=torch.device("cpu"),
        ),
        patch.object(
            cfg_parallel_utils,
            "cfg_model_parallel_all_reduce",
            side_effect=lambda p: p,
        ),
        patch.object(cfg_parallel_utils, "get_cfg_group", return_value=fake_group),
    ):
        out = cfg_parallel_utils.run_two_branch_cfg_parallel(
            policy, lambda _: pred, 4.0, batch_noop, _DefaultConfig()
        )
        assert out.shape == pred.shape
        fake_group.broadcast.assert_not_called()

        cfg_parallel_utils.run_two_branch_cfg_parallel(
            policy, lambda _: pred, 4.0, batch_norm, _DefaultConfig()
        )
        fake_group.broadcast.assert_called_once()


@pytest.mark.parametrize(
    "group_sizes",
    [
        [4] * 10,  # ulysses=2 4-head blocks
        [2] * 20,  # ulysses=4 2-head blocks
        [1] * 40,  # ulysses=8 1-head blocks
        [5, 5, 4, 4, 4, 4, 4, 4, 3, 3],  # non-uniform blocks
    ],
)
def test_qk_head_tables_support_arbitrary_head_groupings(group_sizes):
    block = object.__new__(wanvideo.WanTransformerBlock)
    block.dim_head = 128
    block.local_num_heads = 40

    blocks = []
    head_start = 0
    for hc in group_sizes:
        q_buf = torch.empty((8, hc, 128), dtype=torch.bfloat16)
        k_buf = torch.empty((8, hc, 128), dtype=torch.bfloat16)
        if q_buf.data_ptr() % 16 != 0 or k_buf.data_ptr() % 16 != 0:
            pytest.skip("CPU allocator returned <16B aligned buffer")
        blocks.append((head_start, hc, q_buf, k_buf))
        head_start += hc

    tables = block._qk_head_tables(blocks, block_cols=512)
    assert tables is not None
    q_table, k_table = tables
    assert q_table.shape == (80,) and k_table.shape == (80,)

    h = 0
    for _, hc, q_buf, k_buf in blocks:
        expected_stride = hc * 128 * 2
        for lh in range(hc):
            assert q_table[h].item() == q_buf.data_ptr() + lh * 256
            assert k_table[h].item() == k_buf.data_ptr() + lh * 256
            assert q_table[40 + h].item() == expected_stride
            assert k_table[40 + h].item() == expected_stride
            h += 1


@pytest.mark.parametrize(
    "group_sizes",
    [
        [4] * 10,  # ulysses=2 4-head blocks
        [2] * 20,  # ulysses=4 2-head blocks
        [1] * 40,  # ulysses=8 1-head blocks
        [5, 5, 4, 4, 4, 4, 4, 4, 3, 3],  # non-uniform blocks
    ],
)
def test_rmsnorm_interleaved_rope_into_head_blocks_bit_exact_cuda(group_sizes):
    if not (torch.cuda.is_available() and current_platform.is_cuda()):
        pytest.skip("NVIDIA CUDA not available")
    from sglang.kernels.ops.diffusion import (
        fused_rmsnorm_interleaved_rope_,
        fused_rmsnorm_interleaved_rope_into_head_blocks,
    )

    torch.manual_seed(7)
    device = torch.device("cuda")
    M, D, head_dim = 256, 5120, 128
    eps = 1e-6

    # Strided packed QKV slice matching Wan2.2 fused QKV GEMM layout.
    qkv = torch.randn((M, 3 * D), device=device, dtype=torch.bfloat16)
    x_src = qkv[:, :D]
    x_ref = x_src.clone()
    weight = torch.randn((D,), device=device, dtype=torch.bfloat16)
    angles = torch.randn((M, head_dim // 2), device=device, dtype=torch.float32)
    cs = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()

    fused_rmsnorm_interleaved_rope_(x_ref, weight, cs, eps, head_dim)

    dst_blocks = [
        torch.empty((M, hc, head_dim), device=device, dtype=torch.bfloat16)
        for hc in group_sizes
    ]
    ptrs, strides = [], []
    for hc, buf in zip(group_sizes, dst_blocks):
        row_stride_bytes = hc * head_dim * 2
        for lh in range(hc):
            ptrs.append(buf.data_ptr() + lh * head_dim * 2)
            strides.append(row_stride_bytes)
    head_table = torch.tensor(ptrs + strides, dtype=torch.int64, device=device)

    orig_src_copy = x_src.clone()
    fused_rmsnorm_interleaved_rope_into_head_blocks(
        x_src, weight, cs, eps, head_dim, head_table
    )
    # Input x_src stays untouched; output blocks are 100% bit-exact to in-place reference.
    assert torch.equal(x_src, orig_src_copy)
    reconstructed = torch.cat([b.view(M, -1) for b in dst_blocks], dim=-1)
    assert torch.equal(reconstructed, x_ref)
