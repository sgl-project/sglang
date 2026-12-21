"""Dispatch gate of the opt-in upcast EP all-reduce (SGLANG_OPT_INKLING2_MOE_UPCAST_ALL_REDUCE) in Inkling2's AITER MoE
module: when the FP32 EP all-reduce of bf16 rows runs as AITER's upcast custom all-reduce and when it keeps the cast
plus the group's FP32 all-reduce. Gate logic only (no kernels run); the bitwise comparison needs eight ranks on a ROCm
GPU."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

moe = pytest.importorskip("sglang.srt.models.inkling_common.inkling2_moe_aiter")

UPCAST = [("upcast", torch.float32)]
FP32 = [("group", torch.float32)]


class _CustomAllReduce:
    def __init__(self, calls, upcast=True):
        self.calls, self.disabled = calls, False
        if upcast:
            self.custom_all_reduce_upcast = self._upcast

    def _upcast(self, x):
        self.calls.append(("upcast", torch.float32))
        return x.float()


class _Group:
    def __init__(self, upcast=True, custom=True, pymscclpp=None, flashinfer=None):
        self.calls = []
        self.ca_comm = _CustomAllReduce(self.calls, upcast) if custom else None
        self.pymscclpp_comm, self._fi_workspace_hint = pymscclpp, flashinfer

    def all_reduce(self, x):
        self.calls.append(("group", x.dtype))
        return x


def _reduce(monkeypatch, group, rows, combine=True, out_dtype=torch.bfloat16):
    monkeypatch.setattr(
        moe, "get_parallel", lambda: SimpleNamespace(moe_ep_group=group)
    )
    monkeypatch.setattr(moe, "is_gfx95_supported", lambda: True)
    out = torch.ones(rows, 8, dtype=out_dtype)
    return moe._reduce(SimpleNamespace(ep_size=8), out, rows, combine, torch.bfloat16)


@pytest.fixture
def flag_on():
    with envs.SGLANG_OPT_INKLING2_MOE_UPCAST_ALL_REDUCE.override(True):
        yield


def test_flag_is_off_by_default():
    assert envs.SGLANG_OPT_INKLING2_MOE_UPCAST_ALL_REDUCE.default is False


@pytest.mark.parametrize("rows", [1, 33, 512])
def test_flag_off_keeps_the_cast(monkeypatch, rows):
    group = _Group()
    _reduce(monkeypatch, group, rows)
    assert group.calls == FP32


@pytest.mark.parametrize("rows", [1, 33, 512])
def test_flag_on_runs_the_upcast_all_reduce(flag_on, monkeypatch, rows):
    group = _Group()
    out = _reduce(monkeypatch, group, rows)
    assert group.calls == UPCAST
    assert out.dtype == torch.bfloat16


def test_rows_for_the_conv_epilogue_keep_fp32_sums(flag_on, monkeypatch):
    group = _Group()
    out = _reduce(monkeypatch, group, 64, combine=False)
    assert group.calls == UPCAST
    assert out.rows.dtype == torch.float32


@pytest.mark.parametrize(
    "make_group",
    [
        lambda: _Group(upcast=False),
        lambda: _Group(custom=False),
        lambda: _Group(pymscclpp=object()),
        lambda: _Group(flashinfer="attn_tp"),
    ],
)
def test_without_the_upcast_path_the_cast_runs(flag_on, monkeypatch, make_group):
    group = make_group()
    _reduce(monkeypatch, group, 64)
    assert group.calls == FP32


def test_other_dtypes_keep_the_cast(flag_on, monkeypatch):
    group = _Group()
    _reduce(monkeypatch, group, 64, out_dtype=torch.float16)
    assert group.calls == FP32


def test_above_512_rows_is_untouched(flag_on, monkeypatch):
    group = _Group()
    _reduce(monkeypatch, group, 513)
    assert group.calls == [("group", torch.bfloat16)]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
