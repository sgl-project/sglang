"""``diffusion.sites``: the two gate protocols and the mount lifecycle.

Nothing here is a kernel.  ``sites`` decides *whether* a fusion is allowed to
run for a given request and model:

- :class:`QualityGatedFusion` -- for fusions that are **not** bit-exact.  They
  mount onto marked ``nn.Module`` sites only for ``quality="high"``, at batch
  boundaries, all-or-nothing per transformer.
- :class:`BitExactFusionGate` -- for fusions that **are** bit-exact.  They run
  by default but verify themselves against the live eager chain on first
  sight and disable permanently on any mismatch.

The protocol tests are pure-CPU.  The mount-lifecycle tests below use
synthetic sites (a bare ``nn.Module`` with the marker attribute) so they test
the protocol rather than any one model; the real model wrappers live in
``test_model_fast_paths.py``.
"""

import sys
from unittest.mock import MagicMock

import pytest
import torch
import torch._dynamo.testing
import torch.nn as nn
import torch.nn.functional as F

import sglang.kernels.ops.diffusion.sites.fused_linear_gelu_site as linear_gelu
from sglang.kernels.ops.diffusion import (
    FUSED_LN_MODULATE,
    BitExactFusionGate,
    QualityGatedFusion,
    can_use_ln_modulate,
    fused_ln_modulate,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
register_cuda_ci(est_time=38, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cpu_ci(est_time=7, stage="nightly", runner_config="cpu-intel-ut")

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


# ---------------------------------------------------------------------------
# QualityGatedFusion protocol (CPU)
# ---------------------------------------------------------------------------


def test_quality_gate_mounts_and_unmounts_all_sites():
    fusion = QualityGatedFusion(
        name="test fusion",
        marker_attr="_test_fusion_site",
        enabled_attr="_test_fusion_enabled",
    )
    root = nn.ModuleList([nn.Module(), nn.Module()])
    for index, site in enumerate(root):
        fusion.mark(site, index)

    assert [fusion.metadata(site) for site in root] == [0, 1]
    assert fusion.mount(root)
    assert all(fusion.is_enabled(site) for site in root)
    fusion.unmount(root)
    assert not any(fusion.is_enabled(site) for site in root)


def test_quality_gate_rejection_is_all_or_nothing():
    fusion = QualityGatedFusion(
        name="test fusion",
        marker_attr="_test_fusion_site",
        enabled_attr="_test_fusion_enabled",
        reject_reason=lambda site: "rejected" if fusion.metadata(site) else None,
    )
    root = nn.ModuleList([nn.Module(), nn.Module()])
    for index, site in enumerate(root):
        fusion.mark(site, index)

    assert not fusion.mount(root)
    assert not any(fusion.is_enabled(site) for site in root)
    assert not fusion.mount(nn.Module())


# -------------------------------------------------------------------------
# BitExactFusionGate protocol (CPU)
# -------------------------------------------------------------------------


def test_bitexact_gate_once_mode_verifies_then_reuses():
    gate = BitExactFusionGate("once")
    calls = {"fused": 0, "ref": 0}

    def fused():
        calls["fused"] += 1
        return torch.tensor([1.0])

    def ref():
        calls["ref"] += 1
        return torch.tensor([1.0])

    assert torch.equal(gate.accept_or_fallback(fused(), ref()), torch.tensor([1.0]))
    assert gate.verified and not gate.disabled and calls == {"fused": 1, "ref": 1}
    assert torch.equal(fused(), torch.tensor([1.0]))
    assert calls == {"fused": 2, "ref": 1}


def test_bitexact_gate_mismatch_disables_permanently():
    gate = BitExactFusionGate("mismatch")

    out = gate.accept_or_fallback(
        torch.tensor([1.0]),
        torch.tensor([2.0]),
    )
    assert torch.equal(out, torch.tensor([2.0]))
    assert gate.disabled and not gate.verified


def test_bitexact_gate_per_signature_tracks_each_sig():
    gate = BitExactFusionGate("sig", per_signature=True)
    a = torch.tensor([1.0])
    assert torch.equal(gate.accept_or_fallback(a, a, sig=("a",)), a)
    assert gate.is_verified(("a",))
    assert not gate.is_verified(("b",))
    assert torch.equal(gate.accept_or_fallback(a, a, sig=("b",)), a)
    assert gate.verified_sigs == {("a",), ("b",)}


def test_bitexact_gate_skips_first_sight_during_graph_capture(monkeypatch):
    # Negative-branch contract: an unverified gate must not attempt first-sight
    # verification inside CUDA graph capture — the eager-reference host sync
    # would abort the capture (and BCG would permanently block the signature).
    gate = BitExactFusionGate("capture")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not gate.can_attempt_once()
    # A verified gate replays the fused kernel alone, which is capture-safe.
    gate.mark_verified()
    assert gate.can_attempt_once()


def test_bitexact_gate_run_verifies_each_signature_outside_capture(monkeypatch):
    # A new signature must not verify (eager reference + host sync) inside
    # capture, while a verified one replays the fused kernel alone there.
    gate = BitExactFusionGate("run", per_signature=True)
    calls = []

    def fused():
        calls.append("fused")
        return torch.tensor([1.0])

    def ref():
        calls.append("ref")
        return torch.tensor([1.0])

    def capturing(active):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: active)
        calls.clear()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    capturing(True)
    gate.run(fused, ref, sig="a")
    assert calls == ["ref"] and not gate.is_verified("a")
    capturing(False)
    gate.run(fused, ref, sig="a")
    assert calls == ["fused", "ref"] and gate.is_verified("a")
    capturing(True)
    gate.run(fused, ref, sig="a")
    assert calls == ["fused"]
    gate.run(fused, ref, sig="b")
    assert calls == ["fused", "ref"] and not gate.is_verified("b")

    def invalid():
        raise ValueError("bad operands")

    with pytest.raises(ValueError):
        gate.run(invalid, ref, sig="a", reraise=(ValueError,))
    assert not gate.disabled


class TestBitExactFallbackDiagnostics(CustomTestCase):
    def test_diagnostic_failure_cannot_break_the_eager_fallback(self):
        logger = MagicMock()

        def broken_diagnostic():
            raise RuntimeError("diagnostics unavailable")

        gate = BitExactFusionGate("diagnostic")
        fallback = gate.accept_or_fallback(
            torch.tensor([1.0]),
            torch.tensor([2.0]),
            logger=logger,
            diagnostic_hint=broken_diagnostic,
        )

        self.assertTrue(torch.equal(fallback, torch.tensor([2.0])))
        self.assertTrue(gate.disabled)
        self.assertIn("Correctness is preserved", logger.warning_once.call_args.args[0])


# ---------------------------------------------------------------------------
# Mount lifecycle on synthetic sites (CUDA)
# ---------------------------------------------------------------------------

LN_DIM = 3072  # FLUX.1 hidden size


@requires_cuda
@pytest.mark.parametrize("seq_len", [4096, 512])
def test_fused_ln_modulate_matches_reference(seq_len):
    torch.cuda.manual_seed(0)
    x = torch.randn((1, seq_len, LN_DIM), device="cuda", dtype=torch.bfloat16)
    scale = torch.randn((1, LN_DIM), device="cuda", dtype=torch.bfloat16)
    shift = torch.randn_like(scale)
    assert can_use_ln_modulate(x, scale, shift)

    norm = nn.LayerNorm(LN_DIM, eps=1e-6, elementwise_affine=False).cuda()
    ref = norm(x) * (1 + scale[:, None]) + shift[:, None]
    # Contract: bf16 rounding-order-level difference only, not bit-exact --
    # which is exactly why this fusion is quality-gated.
    torch.testing.assert_close(
        fused_ln_modulate(x, scale, shift, eps=1e-6), ref, atol=0.0625, rtol=0.05
    )


@requires_cuda
def test_fused_ln_modulate_guards_and_mount_protocol():
    x = torch.randn((2, 64, LN_DIM), device="cuda", dtype=torch.bfloat16)
    row = torch.randn((2, LN_DIM), device="cuda", dtype=torch.bfloat16)
    assert not can_use_ln_modulate(x, row, row)  # folded affine needs B == 1

    root = nn.Module()
    root.child = nn.Module()
    FUSED_LN_MODULATE.mark(root.child)
    assert not FUSED_LN_MODULATE.is_enabled(root.child)
    assert FUSED_LN_MODULATE.mount(root)
    assert FUSED_LN_MODULATE.is_enabled(root.child)
    FUSED_LN_MODULATE.unmount(root)
    assert not FUSED_LN_MODULATE.is_enabled(root.child)
    assert not FUSED_LN_MODULATE.mount(nn.Module())  # no marked sites


GATE_RMSNORM_DIM, GATE_RMSNORM_EPS = 4608, 1e-5  # Ideogram 4 hidden / norm_eps


class _GeluSite(nn.Module):
    def __init__(self, dtype=torch.bfloat16, bias=True):
        super().__init__()
        self.proj = nn.Linear(64, 256, bias=bias, device="cuda", dtype=dtype)
        linear_gelu.FUSED_LINEAR_GELU.mark(self, "proj")

    def forward(self, x):
        if linear_gelu.FUSED_LINEAR_GELU.is_enabled(
            self
        ) and linear_gelu.can_use_linear_gelu(self.proj, x):
            return linear_gelu.fused_linear_gelu_tanh(
                x, self.proj.weight, self.proj.bias
            )
        return F.gelu(self.proj(x), approximate="tanh")


@pytest.mark.parametrize(
    "gcn_arch, epilogue_is_slow",
    [("gfx1250:sramecc+", True), ("gfx950:sramecc+:xnack-", False), ("gfx942", False)],
)
def test_linear_gelu_arch_gate_covers_hip_gfx12(gcn_arch, epilogue_is_slow):
    """gfx12xx must stay off the epilogue; the other HIP arches must stay on it.

    ``is_sm_at_least`` is NVIDIA-only -- it answers False on every HIP device --
    so an arch gate written through it alone silently puts gfx1250 back on the
    slow hipBLASLt GELU epilogue.
    """
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.kernels.arch._hip import HipArch

    arch = HipArch()
    arch.__dict__["props"] = SimpleNamespace(gcnArchName=gcn_arch)
    with patch.object(linear_gelu, "current_arch", lambda: arch):
        assert linear_gelu._vendor_gelu_epilogue_is_slow() is epilogue_is_slow


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fused_linear_gelu_matches_reference(dtype):
    torch.manual_seed(0)
    site = _GeluSite(dtype)
    x = torch.randn(512, 64, device="cuda", dtype=dtype)
    ref = site(x)  # unmounted: the reference chain
    assert linear_gelu.FUSED_LINEAR_GELU.mount(site)
    atol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    torch.testing.assert_close(site(x), ref, atol=atol, rtol=2e-2)


@requires_cuda
def test_fused_linear_gelu_guards_and_lossless_path():
    torch.manual_seed(0)
    good, bad = _GeluSite(), _GeluSite(torch.float32)
    assert not linear_gelu.FUSED_LINEAR_GELU.mount(nn.ModuleList([good, bad]))
    assert not linear_gelu.FUSED_LINEAR_GELU.is_enabled(good)

    x = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)
    ref = good(x)
    assert linear_gelu.FUSED_LINEAR_GELU.mount(good)
    linear_gelu.FUSED_LINEAR_GELU.unmount(good)
    # Unmounting must restore the reference path bit-for-bit.
    assert torch.equal(good(x), ref)

    no_bias = nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.bfloat16)
    assert not linear_gelu.can_use_linear_gelu_static(no_bias)
    assert not linear_gelu.can_use_linear_gelu(good.proj, x.float())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
