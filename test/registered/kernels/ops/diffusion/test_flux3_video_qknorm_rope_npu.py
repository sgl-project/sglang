# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU parity and guard tests for FLUX.3 video VAE QK-norm + RoPE."""

from __future__ import annotations

import sys
import types
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

import sglang.kernels.ops.diffusion.rope.flux3_video_qknorm_rope_npu_triton as npu_mod
from sglang.kernels.ops.diffusion import (
    can_use_flux3_video_qknorm_rope,
    can_use_flux3_video_qknorm_rope_npu,
    flux3_video_qknorm_rope,
    flux3_video_qknorm_rope_npu,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _eager_flux3_qknorm_rope(
    qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = qkv.unbind(4)
    q = F.rms_norm(q, (64,), eps=eps)
    k = F.rms_norm(k, (64,), eps=eps)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        rot_half = torch.cat([-x2, x1], dim=-1)
        return x * cos + rot_half * sin

    return _rot(q), _rot(k), v.contiguous()


def test_registry_advertises_npu_for_flux3_video_qknorm_rope():
    import sglang.kernels.ops.diffusion as diff_ops
    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    spec = registry.get_backend(
        "diffusion.flux3_video_qknorm_rope", KernelBackend.TRITON
    )
    assert spec is not None
    assert CapabilityRequirement.NPU in spec.capabilities
    assert CapabilityRequirement.CUDA in spec.capabilities
    assert diff_ops.flux3_video_qknorm_rope_npu is flux3_video_qknorm_rope_npu
    assert (
        diff_ops.can_use_flux3_video_qknorm_rope_npu
        is can_use_flux3_video_qknorm_rope_npu
    )


def test_cpu_tensors_rejected():
    qkv = torch.randn(1, 2, 4, 4, 3, 4, 64, dtype=torch.bfloat16)
    cos = torch.randn(1, 2, 4, 4, 1, 64, dtype=torch.bfloat16)
    sin = torch.randn(1, 2, 4, 4, 1, 64, dtype=torch.bfloat16)
    assert not can_use_flux3_video_qknorm_rope_npu(qkv, cos, sin)
    assert not can_use_flux3_video_qknorm_rope(qkv, cos, sin)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "B,T,Hs,Ws,H,cos_batch",
    [
        (1, 1, 4, 4, 1, 1),
        (1, 2, 4, 4, 2, 1),
        (1, 3, 5, 7, 16, 1),
        (1, 4, 16, 16, 24, 1),
        (2, 2, 4, 4, 16, 1),
        (2, 2, 4, 4, 8, 2),
    ],
)
def test_flux3_video_qknorm_rope_npu_parity(dtype, B, T, Hs, Ws, H, cos_batch):
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    qkv = torch.randn(B, T, Hs, Ws, 3, H, 64, device=dev, dtype=dtype)
    cos = torch.randn(cos_batch, T, Hs, Ws, 1, 64, device=dev, dtype=dtype)
    sin = torch.randn(cos_batch, T, Hs, Ws, 1, 64, device=dev, dtype=dtype)

    ref_q, ref_k, ref_v = _eager_flux3_qknorm_rope(qkv, cos, sin, eps=1e-5)
    got_q, got_k, got_v = flux3_video_qknorm_rope_npu(qkv, cos, sin, eps=1e-5)

    assert torch.equal(got_v, ref_v)
    atol = 6.25e-2 if dtype == torch.bfloat16 else 1.5625e-2
    rtol = 1.6e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(got_q, ref_q, atol=atol, rtol=rtol)
    torch.testing.assert_close(got_k, ref_k, atol=atol, rtol=rtol)
    assert (
        F.cosine_similarity(got_q.float().flatten(), ref_q.float().flatten(), dim=0)
        > 0.9999
    )
    assert (
        F.cosine_similarity(got_k.float().flatten(), ref_k.float().flatten(), dim=0)
        > 0.9999
    )

    # Unified public op routes NPU directly when invoked via registry.
    pub_q, pub_k, pub_v = flux3_video_qknorm_rope(qkv, cos, sin, eps=1e-5)
    assert torch.equal(pub_q, got_q)
    assert torch.equal(pub_k, got_k)
    assert torch.equal(pub_v, got_v)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_natten3d_prepare_qkv_npu_lossless_gate_and_compile_bypass():
    import sglang.multimodal_gen.runtime.models.vaes.flux3_video_vae as vae_mod

    dev = torch.device("npu:0")
    torch.manual_seed(42)
    attn = (
        vae_mod.Natten3D(
            dim=256, window_size=[3, 3, 3], num_heads=4, causal=True, qk_norm=True
        )
        .to(device=dev, dtype=torch.bfloat16)
        .eval()
    )

    with torch.no_grad():
        for B, offset in [(1, 0), (1, torch.tensor(3, device=dev)), (2, 3)]:
            x = torch.randn(B, 2, 4, 4, 256, device=dev, dtype=torch.bfloat16)
            qkv_eager = attn.qkv(x).reshape(B, 2, 4, 4, 3, 4, 64)
            ref_q, ref_k, ref_v = attn._eager_qkv(qkv_eager, temporal_offset=offset)

            # Under lossless quality: NPU kernel dispatches.
            with (
                mock.patch.object(
                    vae_mod, "request_allows_lossless", return_value=True
                ),
                mock.patch.object(
                    npu_mod,
                    "_launch_flux3_video_qknorm_rope_npu",
                    wraps=npu_mod._launch_flux3_video_qknorm_rope_npu,
                ) as spy,
            ):
                got_q, got_k, got_v = attn._prepare_qkv(x, temporal_offset=offset)
                assert spy.call_count == 1
                assert torch.equal(got_v, ref_v)
                torch.testing.assert_close(got_q, ref_q, atol=6.25e-2, rtol=1.6e-2)
                torch.testing.assert_close(got_k, ref_k, atol=6.25e-2, rtol=1.6e-2)

            # Under exact quality: NPU kernel is skipped AND CUDA _VIDEO_QKV_GATE is never touched.
            with (
                mock.patch.object(
                    vae_mod, "request_allows_lossless", return_value=False
                ),
                mock.patch.object(
                    vae_mod.BitExactFusionGate,
                    "can_attempt_once",
                    side_effect=AssertionError("CUDA gate must not run on NPU"),
                ),
                mock.patch.object(
                    npu_mod,
                    "_launch_flux3_video_qknorm_rope_npu",
                    wraps=npu_mod._launch_flux3_video_qknorm_rope_npu,
                ) as spy,
            ):
                got_q, got_k, got_v = attn._prepare_qkv(x, temporal_offset=offset)
                assert spy.call_count == 0
                assert torch.equal(got_q, ref_q)
                assert torch.equal(got_k, ref_k)
                assert torch.equal(got_v, ref_v)

            # Under torch.compiler.is_compiling(): NPU import/launch bypassed cleanly.
            with (
                mock.patch.object(
                    vae_mod, "request_allows_lossless", return_value=True
                ),
                mock.patch.object(torch.compiler, "is_compiling", return_value=True),
                mock.patch.object(
                    npu_mod,
                    "try_flux3_video_qknorm_rope_npu",
                    side_effect=AssertionError,
                ),
            ):
                got_q, got_k, got_v = attn._prepare_qkv(x, temporal_offset=offset)
                assert torch.equal(got_q, ref_q)
                assert torch.equal(got_k, ref_k)
                assert torch.equal(got_v, ref_v)

        # Mismatched eps or affine RMSNorm must fall back to eager cleanly.
        x1 = torch.randn(1, 2, 4, 4, 256, device=dev, dtype=torch.bfloat16)
        attn_eps = vae_mod.Natten3D(
            dim=256, window_size=[3, 3, 3], num_heads=4, causal=True, qk_norm=True
        ).to(device=dev, dtype=torch.bfloat16)
        attn_eps.k_norm.eps = 1e-6
        with (
            mock.patch.object(vae_mod, "request_allows_lossless", return_value=True),
            mock.patch.object(
                npu_mod, "try_flux3_video_qknorm_rope_npu", side_effect=AssertionError
            ),
        ):
            qkv_e = attn_eps.qkv(x1).reshape(1, 2, 4, 4, 3, 4, 64)
            rq, rk, rv = attn_eps._eager_qkv(qkv_e, temporal_offset=0)
            gq, gk, gv = attn_eps._prepare_qkv(x1)
            assert torch.equal(gq, rq) and torch.equal(gk, rk) and torch.equal(gv, rv)

        attn_aff = vae_mod.Natten3D(
            dim=256, window_size=[3, 3, 3], num_heads=4, causal=True, qk_norm=True
        ).to(device=dev, dtype=torch.bfloat16)
        attn_aff.q_norm = torch.nn.RMSNorm(64, eps=1e-5, elementwise_affine=True).to(
            device=dev, dtype=torch.bfloat16
        )
        with (
            mock.patch.object(vae_mod, "request_allows_lossless", return_value=True),
            mock.patch.object(
                npu_mod, "try_flux3_video_qknorm_rope_npu", side_effect=AssertionError
            ),
        ):
            qkv_e = attn_aff.qkv(x1).reshape(1, 2, 4, 4, 3, 4, 64)
            rq, rk, rv = attn_aff._eager_qkv(qkv_e, temporal_offset=0)
            gq, gk, gv = attn_aff._prepare_qkv(x1)
            assert torch.equal(gq, rq) and torch.equal(gk, rk) and torch.equal(gv, rv)

    # With requires_grad=True under enable_grad(): falls back to eager with valid backward.
    with (
        torch.enable_grad(),
        mock.patch.object(vae_mod, "request_allows_lossless", return_value=True),
        mock.patch.object(
            npu_mod,
            "_launch_flux3_video_qknorm_rope_npu",
            wraps=npu_mod._launch_flux3_video_qknorm_rope_npu,
        ) as spy,
    ):
        xg = torch.randn(
            1, 2, 4, 4, 256, device=dev, dtype=torch.bfloat16, requires_grad=True
        )
        gq, gk, gv = attn._prepare_qkv(xg)
        assert spy.call_count == 0
        (gq.float().sum() + gk.float().sum() + gv.float().sum()).backward()
        assert xg.grad is not None


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_guards_autograd_compile_dispatch_format_and_shapes():
    dev = torch.device("npu:0")
    qkv = torch.randn(1, 2, 4, 4, 3, 4, 64, device=dev, dtype=torch.bfloat16)
    cos = torch.randn(1, 2, 4, 4, 1, 64, device=dev, dtype=torch.bfloat16)
    sin = torch.randn(1, 2, 4, 4, 1, 64, device=dev, dtype=torch.bfloat16)

    # CUDA predicate stays False on NPU so BitExactFusionGate is never tripped.
    assert not can_use_flux3_video_qknorm_rope(qkv, cos, sin)
    assert can_use_flux3_video_qknorm_rope_npu(qkv, cos, sin)

    # Inference tensors inside enable_grad() still dispatch; requires_grad=True falls back.
    with torch.enable_grad():
        assert can_use_flux3_video_qknorm_rope_npu(qkv, cos, sin)
        qkv_grad = qkv.clone().requires_grad_(True)
        assert not can_use_flux3_video_qknorm_rope_npu(qkv_grad, cos, sin)

    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        assert not can_use_flux3_video_qknorm_rope_npu(qkv, cos, sin)

    with mock.patch.object(
        npu_mod, "_get_current_dispatch_mode", return_value=object()
    ):
        assert not can_use_flux3_video_qknorm_rope_npu(qkv, cos, sin)

    with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
        assert not can_use_flux3_video_qknorm_rope_npu(qkv, cos, sin)

    # Unsupported head_dim, dtype, ndim, or non-contiguous tensors rejected.
    assert not can_use_flux3_video_qknorm_rope_npu(
        torch.randn(1, 2, 4, 4, 3, 4, 128, device=dev, dtype=torch.bfloat16),
        torch.randn(1, 2, 4, 4, 1, 128, device=dev, dtype=torch.bfloat16),
        torch.randn(1, 2, 4, 4, 1, 128, device=dev, dtype=torch.bfloat16),
    )
    assert not can_use_flux3_video_qknorm_rope_npu(
        qkv.float(), cos.float(), sin.float()
    )
    assert not can_use_flux3_video_qknorm_rope_npu(qkv.transpose(2, 3), cos, sin)
    assert not can_use_flux3_video_qknorm_rope_npu(qkv, cos[:, :1], sin[:, :1])
    with pytest.raises(ValueError):
        flux3_video_qknorm_rope(qkv.float(), cos.float(), sin.float())
    with torch.enable_grad():
        with pytest.raises(ValueError):
            flux3_video_qknorm_rope(qkv.clone().requires_grad_(True), cos, sin)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("use_cuda_graph", [False, True])
def test_flux3_observation_stage_propagates_request_quality_to_vae(
    use_cuda_graph: bool,
):
    import sglang.multimodal_gen.runtime.models.vaes.flux3_video_vae as vae_mod
    import sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.flux3_action as action_mod
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        request_allows_lossless,
    )
    from sglang.multimodal_gen.runtime.models.dits.flux3 import Flux3SegmentState

    dev = torch.device("npu:0")
    torch.manual_seed(42)
    attn = (
        vae_mod.Natten3D(
            dim=256, window_size=[3, 3, 3], num_heads=4, causal=True, qk_norm=True
        )
        .to(device=dev, dtype=torch.bfloat16)
        .eval()
    )
    x = torch.randn(1, 2, 4, 4, 256, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        qkv_eager = attn.qkv(x).reshape(1, 2, 4, 4, 3, 4, 64)
        ref_q, ref_k, ref_v = attn._eager_qkv(qkv_eager, temporal_offset=0)

    seen_lossless: list[bool] = []
    seen_qkv: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    class _StubVAE:
        def encode_frame(self, frame: torch.Tensor) -> torch.Tensor:
            seen_lossless.append(request_allows_lossless())
            with torch.no_grad():
                seen_qkv.append(attn._prepare_qkv(x, temporal_offset=0))
            return torch.zeros((1, 96, 1, 2, 2), device=frame.device, dtype=frame.dtype)

    class _StubTransformer:
        def encode_stream(self, *, name, x, ids, timesteps):
            z = torch.zeros((1, 1), device=x.device, dtype=x.dtype)
            return Flux3SegmentState(
                name=name, hidden=x, rope=ids, vec=timesteps, joint_mod=(z, z, z)
            )

    cfg = types.SimpleNamespace(
        latent_hw=(2, 2),
        fps=15.0,
        gripper_flip_dims=(),
        state_normalization=None,
        normalization_clip=6.0,
        action_scale=1.0,
        action_modality="action_prediction_droid",
        cuda_graph_max_entries=4,
    )
    stage = action_mod.Flux3ActionObservationEncodingStage(
        config=cfg,
        transformer=_StubTransformer(),
        vae=_StubVAE(),
        use_cuda_graph=use_cuda_graph,
    )
    obs = action_mod.Flux3ActionObservation(
        canvas=torch.zeros((3, 16, 16), dtype=torch.float32),
        state=torch.zeros((8,), dtype=torch.float32),
        prompt="pick",
    )

    for quality, expected_lossless, expected_launches in (
        ("exact", False, 0),
        ("lossless", True, 1),
    ):
        seen_lossless.clear()
        seen_qkv.clear()
        batch = types.SimpleNamespace(
            sampling_params=types.SimpleNamespace(quality=quality),
            extra={"vla": {"flux3_observation": obs}},
        )
        with (
            mock.patch.object(action_mod, "get_local_torch_device", return_value=dev),
            mock.patch.object(
                npu_mod,
                "_launch_flux3_video_qknorm_rope_npu",
                wraps=npu_mod._launch_flux3_video_qknorm_rope_npu,
            ) as spy,
        ):
            out_batch = stage.forward(batch, server_args=None)

        assert out_batch is batch
        assert seen_lossless == [expected_lossless]
        assert spy.call_count == expected_launches
        assert len(batch.extra["vla"]["flux3_conditioning"]) == 2
        got_q, got_k, got_v = seen_qkv[0]
        assert torch.equal(got_v, ref_v)
        if expected_lossless:
            torch.testing.assert_close(got_q, ref_q, atol=6.25e-2, rtol=1.6e-2)
            torch.testing.assert_close(got_k, ref_k, atol=6.25e-2, rtol=1.6e-2)
        else:
            assert torch.equal(got_q, ref_q)
            assert torch.equal(got_k, ref_k)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
