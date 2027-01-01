# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU bit-exact parity and guard tests for hunyuan_qkv_rope_pack."""

from __future__ import annotations

import sys
from unittest import mock

import pytest
import torch

import sglang.kernels.ops.diffusion.rope.hunyuan_qkv_pack_npu_triton as npu_mod
from sglang.kernels.ops.diffusion import (
    can_use_hunyuan_qkv_rope_pack_npu,
    hunyuan_qkv_rope_pack,
    hunyuan_qkv_rope_pack_npu,
    try_hunyuan_qkv_rope_pack_npu,
)
from sglang.kernels.ops.diffusion.common.fallback_torch import (
    apply_rotary_embedding_native,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _reference_pack_qkv(img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin):
    s_img = img_q.shape[1]
    cos_s = cos[:s_img]
    sin_s = sin[:s_img]
    return (
        torch.cat(
            (
                apply_rotary_embedding_native(img_q, cos_s, sin_s, interleaved=False),
                txt_q,
            ),
            dim=1,
        ),
        torch.cat(
            (
                apply_rotary_embedding_native(img_k, cos_s, sin_s, interleaved=False),
                txt_k,
            ),
            dim=1,
        ),
        torch.cat((img_v, txt_v), dim=1),
    )


def test_registry_advertises_npu_for_hunyuan_qkv_rope_pack():
    import sglang.kernels.ops.diffusion as diff_ops
    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    spec = registry.get_backend("diffusion.hunyuan_qkv_rope_pack", KernelBackend.TRITON)
    assert spec is not None
    assert CapabilityRequirement.NPU in spec.capabilities
    assert CapabilityRequirement.CUDA in spec.capabilities
    assert diff_ops.hunyuan_qkv_rope_pack is hunyuan_qkv_rope_pack
    assert diff_ops.hunyuan_qkv_rope_pack_npu is hunyuan_qkv_rope_pack_npu
    assert diff_ops.try_hunyuan_qkv_rope_pack_npu is try_hunyuan_qkv_rope_pack_npu


def test_cpu_tensors_rejected():
    q = torch.randn(1, 8, 4, 64, dtype=torch.bfloat16)
    t = torch.randn(1, 4, 4, 64, dtype=torch.bfloat16)
    c = torch.randn(8, 32, dtype=torch.float32)
    assert not can_use_hunyuan_qkv_rope_pack_npu(q, q, q, t, t, t, c, c)
    assert try_hunyuan_qkv_rope_pack_npu(q, q, q, t, t, t, c, c) is None
    with pytest.raises(ValueError):
        hunyuan_qkv_rope_pack_npu(q, q, q, t, t, t, c, c)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cos_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["qkv_unbind", "contiguous", "expanded"])
@pytest.mark.parametrize(
    "B,S_img,S_txt,H,D",
    [
        (1, 17, 5, 1, 64),
        (1, 19, 7, 2, 64),
        (2, 33, 11, 12, 96),
        (1, 64, 16, 16, 128),
        (2, 65, 19, 24, 128),
        (1, 32, 8, 40, 128),
    ],
)
def test_hunyuan_qkv_rope_pack_npu_bit_exact(
    B: int,
    S_img: int,
    S_txt: int,
    H: int,
    D: int,
    layout: str,
    cos_dtype: torch.dtype,
    dtype: torch.dtype,
):
    dev = torch.device("npu:0")
    torch.manual_seed(42)

    if layout == "qkv_unbind":
        iqkv = torch.randn(B, S_img, 3, H, D, device=dev, dtype=dtype)
        img_q, img_k, img_v = iqkv.unbind(dim=2)
        tqkv = torch.randn(B, S_txt, 3, H, D, device=dev, dtype=dtype)
        txt_q, txt_k, txt_v = tqkv.unbind(dim=2)
    elif layout == "expanded":
        img_q = torch.randn(1, 1, H, D, device=dev, dtype=dtype).expand(B, S_img, H, D)
        img_k = torch.randn(1, S_img, 1, D, device=dev, dtype=dtype).expand(
            B, S_img, H, D
        )
        img_v = torch.randn(B, 1, H, D, device=dev, dtype=dtype).expand(B, S_img, H, D)
        txt_q = torch.randn(1, 1, H, D, device=dev, dtype=dtype).expand(B, S_txt, H, D)
        txt_k = torch.randn(1, S_txt, 1, D, device=dev, dtype=dtype).expand(
            B, S_txt, H, D
        )
        txt_v = torch.randn(B, 1, H, D, device=dev, dtype=dtype).expand(B, S_txt, H, D)
    else:
        img_q = torch.randn(B, S_img, H, D, device=dev, dtype=dtype)
        img_k = torch.randn(B, S_img, H, D, device=dev, dtype=dtype)
        img_v = torch.randn(B, S_img, H, D, device=dev, dtype=dtype)
        txt_q = torch.randn(B, S_txt, H, D, device=dev, dtype=dtype)
        txt_k = torch.randn(B, S_txt, H, D, device=dev, dtype=dtype)
        txt_v = torch.randn(B, S_txt, H, D, device=dev, dtype=dtype)

    # Extra rows in cos/sin verify >= img_tokens support.
    cos = torch.randn(S_img + 3, D // 2, device=dev, dtype=cos_dtype)
    sin = torch.randn(S_img + 3, D // 2, device=dev, dtype=cos_dtype)

    ref = _reference_pack_qkv(img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin)
    got = hunyuan_qkv_rope_pack_npu(img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin)
    for g, r in zip(got, ref):
        assert torch.equal(g, r)

    # Unified public op routes NPU directly without touching CUDA Triton.
    pub = hunyuan_qkv_rope_pack(img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin)
    for g, r in zip(pub, ref):
        assert torch.equal(g, r)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_hunyuan_pack_qkv_model_gate_and_compile_bypass():
    import sglang.multimodal_gen.runtime.models.dits.hunyuanvideo as hy_mod

    dev = torch.device("npu:0")
    torch.manual_seed(42)
    B, S_img, S_txt, H, D = 1, 64, 16, 24, 128
    iqkv = torch.randn(B, S_img, 3, H, D, device=dev, dtype=torch.bfloat16)
    img_q, img_k, img_v = iqkv.unbind(dim=2)
    tqkv = torch.randn(B, S_txt, 3, H, D, device=dev, dtype=torch.bfloat16)
    txt_q, txt_k, txt_v = tqkv.unbind(dim=2)
    cos = torch.randn(S_img, D // 2, device=dev, dtype=torch.float32)
    sin = torch.randn(S_img, D // 2, device=dev, dtype=torch.float32)

    ref = _reference_pack_qkv(img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin)

    # Reset gate state locally and restore after test.
    saved_disabled = hy_mod._HUNYUAN_QKV_PACK.disabled
    saved_sigs = set(hy_mod._HUNYUAN_QKV_PACK_SIGS)
    hy_mod._HUNYUAN_QKV_PACK.disabled = False
    hy_mod._HUNYUAN_QKV_PACK_SIGS.clear()
    try:
        with (
            mock.patch.object(
                npu_mod,
                "_launch_hunyuan_qkv_rope_pack_npu",
                wraps=npu_mod._launch_hunyuan_qkv_rope_pack_npu,
            ) as spy_launch,
            mock.patch.object(
                hy_mod,
                "_hunyuan_pack_qkv_reference",
                wraps=hy_mod._hunyuan_pack_qkv_reference,
            ) as spy_ref,
            mock.patch.object(
                torch.cuda,
                "is_current_stream_capturing",
                side_effect=AssertionError(
                    "CUDA stream capture check must not run on NPU"
                ),
            ),
        ):
            # First sight verifies against reference and caches signature.
            out1 = hy_mod._hunyuan_pack_qkv(
                img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
            )
            assert not hy_mod._HUNYUAN_QKV_PACK.disabled
            assert spy_launch.call_count == 1
            assert spy_ref.call_count == 1
            for g, r in zip(out1, ref):
                assert torch.equal(g, r)

            # Second call with same signature skips reference verification.
            out2 = hy_mod._hunyuan_pack_qkv(
                img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
            )
            assert spy_launch.call_count == 2
            assert spy_ref.call_count == 1
            for g, r in zip(out2, ref):
                assert torch.equal(g, r)

        # Under torch.compiler.is_compiling(), bypass NPU Triton cleanly.
        with (
            mock.patch.object(torch.compiler, "is_compiling", return_value=True),
            mock.patch.object(
                npu_mod,
                "_launch_hunyuan_qkv_rope_pack_npu",
                side_effect=AssertionError("NPU kernel must not run under compile"),
            ),
        ):
            out_c = hy_mod._hunyuan_pack_qkv(
                img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
            )
            for g, r in zip(out_c, ref):
                assert torch.equal(g, r)
    finally:
        hy_mod._HUNYUAN_QKV_PACK.disabled = saved_disabled
        hy_mod._HUNYUAN_QKV_PACK_SIGS.clear()
        hy_mod._HUNYUAN_QKV_PACK_SIGS.update(saved_sigs)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_guards_autograd_compile_dispatch_format_and_shapes():
    dev = torch.device("npu:0")
    img_q = torch.randn(1, 16, 8, 64, device=dev, dtype=torch.bfloat16)
    img_k = torch.randn(1, 16, 8, 64, device=dev, dtype=torch.bfloat16)
    img_v = torch.randn(1, 16, 8, 64, device=dev, dtype=torch.bfloat16)
    txt_q = torch.randn(1, 8, 8, 64, device=dev, dtype=torch.bfloat16)
    txt_k = torch.randn(1, 8, 8, 64, device=dev, dtype=torch.bfloat16)
    txt_v = torch.randn(1, 8, 8, 64, device=dev, dtype=torch.bfloat16)
    cos = torch.randn(16, 32, device=dev, dtype=torch.float32)
    sin = torch.randn(16, 32, device=dev, dtype=torch.float32)

    assert can_use_hunyuan_qkv_rope_pack_npu(
        img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
    )

    with torch.enable_grad():
        assert can_use_hunyuan_qkv_rope_pack_npu(
            img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
        )
        assert not can_use_hunyuan_qkv_rope_pack_npu(
            img_q.clone().requires_grad_(True),
            img_k,
            img_v,
            txt_q,
            txt_k,
            txt_v,
            cos,
            sin,
        )

    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        assert not can_use_hunyuan_qkv_rope_pack_npu(
            img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
        )
        with pytest.raises(ValueError):
            hunyuan_qkv_rope_pack(img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin)

    with mock.patch.object(
        npu_mod, "_get_current_dispatch_mode", return_value=object()
    ):
        assert not can_use_hunyuan_qkv_rope_pack_npu(
            img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
        )

    with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
        assert not can_use_hunyuan_qkv_rope_pack_npu(
            img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
        )

    # Unsupported dtypes, head_dim, last-dim stride, or empty sequences rejected.
    assert not can_use_hunyuan_qkv_rope_pack_npu(
        img_q.float(),
        img_k.float(),
        img_v.float(),
        txt_q.float(),
        txt_k.float(),
        txt_v.float(),
        cos,
        sin,
    )
    assert not can_use_hunyuan_qkv_rope_pack_npu(
        img_q.transpose(-1, -2),
        img_k.transpose(-1, -2),
        img_v.transpose(-1, -2),
        txt_q.transpose(-1, -2),
        txt_k.transpose(-1, -2),
        txt_v.transpose(-1, -2),
        cos,
        sin,
    )
    assert not can_use_hunyuan_qkv_rope_pack_npu(
        img_q[:, :0], img_k[:, :0], img_v[:, :0], txt_q, txt_k, txt_v, cos, sin
    )
    assert not can_use_hunyuan_qkv_rope_pack_npu(
        img_q, img_k, img_v, txt_q[:, :0], txt_k[:, :0], txt_v[:, :0], cos, sin
    )
    assert not can_use_hunyuan_qkv_rope_pack_npu(
        img_q, img_k, img_v, txt_q, txt_k, txt_v, cos[:8], sin[:8]
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
