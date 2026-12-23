"""Parity tests for plain BF16 fused_dual_rmsnorm (single PDL launch for q_a + kv_a norm)."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops._cuda_arch_guard import is_cuda_sm_at_least
from sglang.kernels.ops.layernorm.norm import (
    can_use_dual_rmsnorm,
    fused_dual_rmsnorm,
    rmsnorm,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_requires_sm100 = pytest.mark.skipif(
    torch.version.cuda is None
    or getattr(torch.version, "hip", None) is not None
    or not torch.cuda.is_available()
    or not is_cuda_sm_at_least(10),
    reason="fused_dual_rmsnorm requires CUDA SM100+",
)


@_requires_sm100
@pytest.mark.parametrize("m", [1, 4, 8, 16, 64, 128])
def test_fused_dual_rmsnorm_bit_exact_strided(m: int):
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(9100 + m)
    # Match GLM-Loop fused_qkv_a_proj_with_mqa output [M, 2048 + 512 + 64 = 2624].
    latent = torch.randn((m, 2624), dtype=torch.bfloat16, device=device, generator=g)
    q_in = latent[:, :2048]
    k_in = latent[:, 2048:2560]
    q_w = torch.randn((2048,), dtype=torch.bfloat16, device=device, generator=g)
    k_w = torch.randn((512,), dtype=torch.bfloat16, device=device, generator=g)
    eps = 1e-5

    assert can_use_dual_rmsnorm(q_in, k_in, q_w, k_w)

    q_ref = torch.empty((m, 2048), dtype=torch.bfloat16, device=device)
    k_ref = torch.empty((m, 512), dtype=torch.bfloat16, device=device)
    rmsnorm(q_in, q_w, out=q_ref, eps=eps)
    rmsnorm(k_in, k_w, out=k_ref, eps=eps)

    q_got = torch.empty_like(q_ref)
    k_got = torch.empty_like(k_ref)
    fused_dual_rmsnorm(q_in, q_w, q_got, eps, k_in, k_w, k_got, eps)
    torch.cuda.synchronize()

    assert torch.equal(q_got, q_ref)
    assert torch.equal(k_got, k_ref)


def test_dual_rmsnorm_rejects_subwarp_short_rows_weights_and_arch_mismatch(monkeypatch):
    from types import SimpleNamespace

    from sglang.kernels.jit.utils import cache_once
    from sglang.kernels.jit.utils.arch import CompileArch
    from sglang.kernels.ops.layernorm import norm as norm_mod

    class _FakeCudaTensor:
        def __init__(
            self,
            shape,
            strides=None,
            *,
            dtype=torch.bfloat16,
            device=torch.device("cuda:0"),
            data_ptr=0,
        ):
            self.shape = shape
            if strides is None:
                strides = (shape[1], 1) if len(shape) == 2 else (1,)
            self._strides = strides
            self.dtype = dtype
            self.device = device
            self._data_ptr = data_ptr
            self.is_cuda = True
            self.ndim = len(shape)

        def stride(self, dim):
            return self._strides[dim]

        def data_ptr(self):
            return self._data_ptr

        def element_size(self):
            return 2 if self.dtype in (torch.bfloat16, torch.float16) else 4

    caps = {
        torch.device("cuda:0"): (10, 0),
        torch.device("cuda:1"): (10, 3),
        torch.device("cuda:2"): (9, 0),
    }

    def _cap(device=None):
        return caps[torch.device("cuda:0") if device is None else torch.device(device)]

    monkeypatch.setattr(torch.cuda, "get_device_capability", _cap)
    monkeypatch.setattr(
        norm_mod,
        "is_cuda_sm_at_least",
        lambda major, device=None: _cap(device)[0] >= major,
    )
    monkeypatch.setattr(norm_mod, "is_hip_runtime", lambda: False)
    monkeypatch.setattr(norm_mod, "is_musa_runtime", lambda: False)
    monkeypatch.setattr(
        norm_mod,
        "current_arch",
        lambda: SimpleNamespace(is_sm_at_least=lambda major: major <= 10),
    )
    monkeypatch.setattr(
        norm_mod,
        "_schedule_rmsnorm",
        cache_once(norm_mod._schedule_rmsnorm.__wrapped__),
    )
    monkeypatch.setattr(
        norm_mod,
        "resolve_compile_arch",
        lambda policy, name="": CompileArch(10, 0, "a"),
    )

    # On SM10x (vec_bytes=32, 16 bf16 elems/vec):
    # H=256 -> 16 vecs -> threads_per_row=16 (<32 subwarp -> reject)
    # H=272 -> 17 vecs -> threads_per_row=32 (whole warp -> accept)
    q_2048 = _FakeCudaTensor((1, 2048))
    k_512 = _FakeCudaTensor((1, 512))
    qw_2048 = _FakeCudaTensor((2048,))
    kw_512 = _FakeCudaTensor((512,))
    assert norm_mod.can_use_dual_rmsnorm(q_2048, k_512, qw_2048, kw_512)

    # Short K below warp boundary rejected; one step above warp boundary accepted.
    assert not norm_mod.can_use_dual_rmsnorm(q_2048, _FakeCudaTensor((1, 256)))
    assert norm_mod.can_use_dual_rmsnorm(q_2048, _FakeCudaTensor((1, 272)))

    # Short Q below warp boundary rejected; one step above warp boundary accepted.
    assert not norm_mod.can_use_dual_rmsnorm(_FakeCudaTensor((1, 256)), k_512)
    assert norm_mod.can_use_dual_rmsnorm(_FakeCudaTensor((1, 272)), k_512)

    # Non-SM100 device (SM90) rejected.
    q_sm90 = _FakeCudaTensor((1, 2048), device=torch.device("cuda:2"))
    k_sm90 = _FakeCudaTensor((1, 512), device=torch.device("cuda:2"))
    assert not norm_mod.can_use_dual_rmsnorm(q_sm90, k_sm90)

    # Compile-target device switch (SM100 compiled vs SM103 device, and reverse) rejected.
    q_sm103 = _FakeCudaTensor((1, 2048), device=torch.device("cuda:1"))
    k_sm103 = _FakeCudaTensor((1, 512), device=torch.device("cuda:1"))
    assert not norm_mod.can_use_dual_rmsnorm(q_sm103, k_sm103)
    monkeypatch.setattr(
        norm_mod,
        "resolve_compile_arch",
        lambda policy, name="": CompileArch(10, 3, "a"),
    )
    assert norm_mod.can_use_dual_rmsnorm(q_sm103, k_sm103)
    assert not norm_mod.can_use_dual_rmsnorm(q_2048, k_512)

    # Restore SM100 target for weight compatibility checks.
    monkeypatch.setattr(
        norm_mod,
        "resolve_compile_arch",
        lambda policy, name="": CompileArch(10, 0, "a"),
    )
    # Non-contiguous weight, unaligned weight, wrong dtype, wrong device all rejected.
    assert not norm_mod.can_use_dual_rmsnorm(
        q_2048, k_512, _FakeCudaTensor((2048,), strides=(2,)), kw_512
    )
    assert not norm_mod.can_use_dual_rmsnorm(
        q_2048, k_512, qw_2048, _FakeCudaTensor((512,), data_ptr=16)
    )
    assert not norm_mod.can_use_dual_rmsnorm(
        q_2048, k_512, _FakeCudaTensor((2048,), dtype=torch.float16), kw_512
    )
    assert not norm_mod.can_use_dual_rmsnorm(
        q_2048, k_512, qw_2048, _FakeCudaTensor((512,), device=torch.device("cuda:1"))
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
