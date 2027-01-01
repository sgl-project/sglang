"""The opt-in selector must not require Gluon when its route is disabled."""

import builtins
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_topk_backend
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_KERNEL_MODULE = "sglang.kernels.ops.attention.dsa.triton_topk_transform"


def _rocm(monkeypatch, *, cdna: bool):
    monkeypatch.setattr(dsa_topk_backend, "_is_hip", True)
    monkeypatch.setattr(dsa_topk_backend, "is_gfx942_supported", lambda: False)
    monkeypatch.setattr(dsa_topk_backend, "is_gfx95_supported", lambda: cdna)


def _fake_kernel(monkeypatch, result=None):
    fake = types.ModuleType("triton_topk_transform")
    fake.MAX_ROWS = 128
    fake.topk_transform_paged_triton = lambda *args: result
    monkeypatch.setitem(sys.modules, _KERNEL_MODULE, fake)


def _forbid_kernel_import(monkeypatch):
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name == _KERNEL_MODULE:
            raise AssertionError("Disabled top-k route imported the optional kernel")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)


@pytest.mark.parametrize(
    "is_hip,cdna,enabled",
    [
        (False, True, True),
        (True, True, False),
        (False, True, False),
        (True, False, True),
    ],
)
def test_disabled_route_does_not_import_optional_kernel(
    monkeypatch, is_hip, cdna, enabled
):
    """Off by flag, off ROCm, or on a ROCm GPU that is not CDNA3/CDNA4 (the
    collector hard-codes wave64 layouts and CDNA buffer ops)."""
    _rocm(monkeypatch, cdna=cdna)
    monkeypatch.setattr(dsa_topk_backend, "_is_hip", is_hip)
    _forbid_kernel_import(monkeypatch)
    with envs.SGLANG_DSA_TOPK_TRITON.override(enabled):
        # An inactive route must not inspect tensor metadata either.
        assert dsa_topk_backend._use_triton_topk(None, 2048) is False


def test_enabled_route_does_not_need_topk_v2(monkeypatch):
    """ROCm turns top-k v2 off for DSA by default; the opt-in selector must
    still serve decode PAGED rows instead of silently staying on legacy top-k."""
    _rocm(monkeypatch, cdna=True)
    sentinel = torch.empty(0)
    _fake_kernel(monkeypatch, result=sentinel)
    with (
        envs.SGLANG_DSA_TOPK_TRITON.override(True),
        envs.SGLANG_OPT_USE_TOPK_V2.override(False),
    ):
        out = DSATopKBackend.SGL_KERNEL.topk_transform(
            logits=torch.zeros(2, 4096),
            lengths=torch.full((2,), 4096, dtype=torch.int32),
            topk=2048,
            topk_transform_method=TopkTransformMethod.PAGED,
            attn_metadata=SimpleNamespace(
                real_page_table=torch.zeros(2, 64, dtype=torch.int32),
                page_size=64,
                page_table_1=None,
            ),
        )
    assert out is sentinel


def test_ragged_call_does_not_import_optional_kernel(monkeypatch):
    """With the flag on, prefill (RAGGED) top-k never takes this route, so it must
    not import the Gluon module, which some images lack."""
    _rocm(monkeypatch, cdna=True)
    _forbid_kernel_import(monkeypatch)
    sentinel = torch.empty(0)
    monkeypatch.setattr(DSATopKBackend, "should_use_topk_v2", lambda self: True)
    monkeypatch.setattr(
        dsa_topk_backend, "_topk_transform_v2_ragged", lambda *args: sentinel
    )
    with envs.SGLANG_DSA_TOPK_TRITON.override(True):
        out = DSATopKBackend.SGL_KERNEL.topk_transform(
            logits=torch.zeros(2, 4096),
            lengths=torch.full((2,), 4096, dtype=torch.int32),
            topk=2048,
            topk_transform_method=TopkTransformMethod.RAGGED,
            attn_metadata=SimpleNamespace(),
            topk_indices_offset=torch.zeros(2, dtype=torch.int32),
        )
    assert out is sentinel


def test_row_width_not_multiple_of_4_is_declined(monkeypatch):
    """The collector loads 16-byte vectors up to the row's tail; an L-wide row with
    L % 4 != 0 (eager page-size-1 decode) would read past the tensor."""
    _rocm(monkeypatch, cdna=True)
    _fake_kernel(monkeypatch)
    with envs.SGLANG_DSA_TOPK_TRITON.override(True):
        assert dsa_topk_backend._use_triton_topk(torch.zeros(2, 4096), 2048) is True
        assert dsa_topk_backend._use_triton_topk(torch.zeros(2, 4097), 2048) is False


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
