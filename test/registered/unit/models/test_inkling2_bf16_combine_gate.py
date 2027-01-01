"""Dispatch gate of the opt-in BF16 expert-parallel combine (SGLANG_OPT_USE_INKLING2_BF16_EP_COMBINE) in Inkling2's
AITER MoE module: the rows it covers, and the fallback, logged once, where the EP group's custom all-reduce does not
take them. Gate logic only (no kernels run); the bitwise comparison with the FP32 all-reduce needs eight ranks on a
ROCm GPU."""

import logging
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

moe = pytest.importorskip("sglang.srt.models.inkling_common.inkling2_moe_aiter")

FLAG = "SGLANG_OPT_USE_INKLING2_BF16_EP_COMBINE"
BF16 = [("custom", torch.bfloat16)]  # the custom all-reduce's bf16 kernel, nothing else
FP32 = [("group", torch.float32)]  # the cast, then the group's FP32 all-reduce
GROUP_BF16 = [("group", torch.bfloat16)]  # above 512 rows the combine is bf16 already


class _CustomAllReduce:
    """A custom all-reduce that takes the rows, or declines them (returns None); records its calls."""

    def __init__(self, calls, takes=True):
        self.calls, self.takes, self.disabled = calls, takes, False

    def custom_all_reduce(self, x):
        self.calls.append(("custom", x.dtype))
        return x.clone() if self.takes else None


class _Group:
    """A stand-in EP group; calls lists the all-reduces that ran and the dtype each ran on."""

    def __init__(self, custom="takes", pymscclpp=None, flashinfer=None):
        self.calls = []
        self.ca_comm = (
            None if custom is None else _CustomAllReduce(self.calls, custom == "takes")
        )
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
    with envs.SGLANG_OPT_USE_INKLING2_BF16_EP_COMBINE.override(True):
        yield


@pytest.fixture(autouse=True)
def _log_afresh():
    moe.print_warning_once.cache_clear()


@pytest.mark.parametrize(
    "rows,calls",
    [(1, FP32), (32, FP32), (33, BF16), (64, BF16), (512, BF16), (513, GROUP_BF16)],
)
def test_bf16_combine_covers_33_to_512_rows(flag_on, monkeypatch, caplog, rows, calls):
    group = _Group()
    # the call that runs is all the path needs: no upcast method on the communicator
    assert not hasattr(group.ca_comm, "custom_all_reduce_upcast")
    with caplog.at_level(logging.WARNING):
        out = _reduce(monkeypatch, group, rows)
    assert group.calls == calls
    assert out.dtype == torch.bfloat16 and out.shape == (rows, 8)
    assert not [r for r in caplog.records if FLAG in r.getMessage()]


@pytest.mark.parametrize("rows", [1, 32, 33, 512, 513])
def test_flag_off_keeps_every_batch_as_it_was(monkeypatch, rows):
    group = _Group()
    with envs.SGLANG_OPT_USE_INKLING2_BF16_EP_COMBINE.override(False):
        _reduce(monkeypatch, group, rows)
    assert group.calls == (GROUP_BF16 if rows > 512 else FP32)


def test_flag_is_off_by_default():
    assert envs.SGLANG_OPT_USE_INKLING2_BF16_EP_COMBINE.default is False


def test_rows_for_the_conv_epilogue_keep_the_fp32_sums(flag_on, monkeypatch):
    """combine=False hands the FP32 sums to the routed epilogue, which rounds them itself."""
    group = _Group()
    out = _reduce(monkeypatch, group, 64, combine=False)
    assert group.calls == FP32
    assert out.rows.dtype == torch.float32


def test_other_dtypes_keep_the_fp32_all_reduce(flag_on, monkeypatch):
    group = _Group()
    _reduce(monkeypatch, group, 64, out_dtype=torch.float16)
    assert group.calls == FP32


@pytest.mark.parametrize(
    "make_group,reason",
    [
        (lambda: _Group(custom=None), "no custom all-reduce"),
        (lambda: _Group(custom="declines"), "declines the rows"),
        (lambda: _Group(pymscclpp=object()), "another backend"),
        (lambda: _Group(flashinfer="attn_tp"), "another backend"),
    ],
)
def test_flag_without_a_path_keeps_fp32_and_logs_once(
    flag_on, monkeypatch, caplog, make_group, reason
):
    group = make_group()
    with caplog.at_level(logging.WARNING):
        for rows in (33, 64, 512):
            group.calls.clear()
            _reduce(monkeypatch, group, rows)
            # the FP32 all-reduce ran, after the declined call if there was one
            assert group.calls[-1] == FP32[0]
    messages = [r.getMessage() for r in caplog.records if FLAG in r.getMessage()]
    assert len(messages) == 1 and reason in messages[0], messages


def test_disabled_custom_all_reduce_is_not_called(flag_on, monkeypatch, caplog):
    group = _Group()
    group.ca_comm.disabled = True
    with caplog.at_level(logging.WARNING):
        _reduce(monkeypatch, group, 64)
    assert group.calls == FP32
    assert any("no custom all-reduce" in r.getMessage() for r in caplog.records)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
