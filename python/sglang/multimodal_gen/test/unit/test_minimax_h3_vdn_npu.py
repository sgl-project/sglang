# SPDX-License-Identifier: Apache-2.0
"""CPU tests for running VDN-H3's window branch on NPU.

The window decomposes into varlen attention calls whose query and key lengths
differ. NPU takes those lengths as python ints, so they are carried on the
host beside the device tensors; a mismatch between the two would feed the
kernel a layout the gather does not match, which these tests rule out without
an NPU. The dispatch itself is exercised with the platform faked, the way
``test_ascend_fa.py`` does.
"""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.configs.models.dits.minimax_h3_vdn import (
    VDNHybridAttentionArchConfig,
)
from sglang.multimodal_gen.runtime.layers.attention.backends import (
    hybrid_window_attn_h3 as window_backend,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_vdn import VDNH3Layout
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.platforms.npu import NPUPlatformBase

_HYBRID = VDNHybridAttentionArchConfig(chunk=4, radius=1, anchor_frames="both")


def _layout(num_frames: int = 24) -> VDNH3Layout:
    return VDNH3Layout(
        seq_len=4096,
        used=4000,
        text_len=256,
        video_start=512,
        num_frames=num_frames,
        tokens_per_frame=144,
        frame_height=12,
        frame_width=12,
    )


def _plan(layout: VDNH3Layout) -> window_backend._DecomposedPlan:
    return window_backend._DecomposedPlan(layout, _HYBRID, torch.device("cpu"))


def test_host_lengths_match_the_device_tensors():
    """The NPU leg reads the host copy; it must equal what CUDA sends."""
    plan = _plan(_layout())
    assert plan.dense_cu_q_host == tuple(plan.dense_cu_q.tolist())
    assert plan.dense_cu_k_host == tuple(plan.dense_cu_k.tolist())
    assert plan.passes, "the window must decompose into at least one pass"
    for window in plan.passes:
        assert window.cu_q_host == tuple(window.cu_q.tolist())
        assert window.cu_k_host == tuple(window.cu_k.tolist())


def test_window_passes_have_more_keys_than_queries():
    """Each chunk attends to gathered [globals | window | anchors] keys, so
    the two length sets differ: the NPU op must take both."""
    plan = _plan(_layout())
    for window in plan.passes:
        q_lens = [b - a for a, b in zip(window.cu_q_host, window.cu_q_host[1:])]
        k_lens = [b - a for a, b in zip(window.cu_k_host, window.cu_k_host[1:])]
        assert len(q_lens) == len(k_lens)
        assert all(k > q for q, k in zip(q_lens, k_lens))


def test_decomposition_covers_every_used_row():
    layout = _layout()
    plan = _plan(layout)
    covered = int(plan.dense_q.numel()) + sum(
        int(window.query_rows.numel()) for window in plan.passes
    )
    assert covered == layout.used


@pytest.fixture
def npu_varlen(monkeypatch):
    """Stand in for the Ascend kernel and capture its arguments."""
    kernel = Mock(side_effect=lambda q, *a, **kw: torch.zeros_like(q))
    module = ModuleType("ascend_fa_stub")
    module.fused_infer_attention_varlen = kernel
    monkeypatch.setattr(window_backend, "_ascend_fa", lambda: module)
    return kernel


def test_npu_leg_passes_both_length_sets(npu_varlen):
    q = torch.zeros(8, 2, 128)
    k = torch.zeros(20, 2, 128)
    window_backend._attn_varlen(
        q,
        k,
        k,
        cu_q=torch.tensor([0, 3, 8], dtype=torch.int32),
        cu_k=torch.tensor([0, 9, 20], dtype=torch.int32),
        cu_q_host=(0, 3, 8),
        cu_k_host=(0, 9, 20),
        max_q=5,
        max_k=11,
        scale=0.125,
        use_ascend=True,
    )
    options = npu_varlen.call_args.kwargs
    assert options["cu_seqlens_q_host"] == (0, 3, 8)
    assert options["cu_seqlens_k_host"] == (0, 9, 20)
    assert options["softmax_scale"] == 0.125


def test_npu_leg_writes_through_to_out(npu_varlen):
    """The contiguous-query path hands the kernel a destination slice; the
    Ascend op has no out= parameter, so the result must still land there."""
    q = torch.zeros(4, 2, 128)
    out = torch.ones(4, 2, 128)
    returned = window_backend._attn_varlen(
        q,
        q,
        q,
        cu_q=torch.tensor([0, 4], dtype=torch.int32),
        cu_k=torch.tensor([0, 4], dtype=torch.int32),
        cu_q_host=(0, 4),
        cu_k_host=(0, 4),
        max_q=4,
        max_k=4,
        scale=0.1,
        use_ascend=True,
        out=out,
    )
    assert returned.data_ptr() == out.data_ptr()
    assert torch.equal(out, torch.zeros_like(out))


def test_npu_platform_resolves_the_vdn_backend(monkeypatch):
    stub = ModuleType(
        "sglang.multimodal_gen.runtime.layers.attention.backends.hybrid_window_attn_h3"
    )
    stub.HybridWindowAttentionH3Backend = object
    monkeypatch.setitem(
        sys.modules,
        "sglang.multimodal_gen.runtime.layers.attention.backends.hybrid_window_attn_h3",
        stub,
    )
    resolved = NPUPlatformBase.get_attn_backend_cls_str(
        AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3, 128, torch.bfloat16
    )
    assert resolved.endswith("hybrid_window_attn_h3.HybridWindowAttentionH3Backend")


def test_npu_platform_rejects_a_backend_it_does_not_implement():
    """Falling back to SDPA would silently drop the requested kernel's
    semantics and still serve traffic."""
    with pytest.raises(ValueError, match="not implemented on NPU"):
        NPUPlatformBase.get_attn_backend_cls_str(
            AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3, 128, torch.bfloat16
        )


@pytest.mark.parametrize("selected", [None, AttentionBackendEnum.TORCH_SDPA])
def test_npu_platform_still_defaults_to_sdpa(selected):
    resolved = NPUPlatformBase.get_attn_backend_cls_str(selected, 128, torch.bfloat16)
    assert resolved.endswith("sdpa.SDPABackend")


def test_impl_resolves_the_platform_once_at_construction(monkeypatch):
    """is_npu() queries the device, so it must not run per attention leg."""
    calls = []

    def fake_is_npu():
        calls.append(1)
        return True

    stub = ModuleType("ascend_fa_stub")
    stub.AscendFAImpl = lambda **kwargs: object()
    monkeypatch.setattr(window_backend, "_ascend_fa", lambda: stub)
    monkeypatch.setattr(
        window_backend.current_platform, "is_npu", fake_is_npu, raising=False
    )

    impl = window_backend.HybridWindowAttentionH3Impl(
        num_heads=4,
        head_size=128,
        causal=False,
        softmax_scale=0.1,
        prefix="blocks.0.attn",
    )
    assert impl._use_ascend is True
    assert len(calls) == 1
