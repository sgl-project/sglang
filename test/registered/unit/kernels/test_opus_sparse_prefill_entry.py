"""Which aiter entry a sink-free OPUS sparse prefill uses, and how it is called,
on faked aiter builds (no GPU)."""

from types import ModuleType
from unittest.mock import patch

import pytest
import torch
from packaging.version import Version

from sglang.kernels.ops.attention.dsv4 import opus_sparse_prefill_hip as opus
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

MLA_MODULE = "aiter.ops.mla_sparse_prefill"
PA_MODULE = "aiter.ops.pa_sparse_prefill_opus"
HEADS, DIM = 4, 8


def _pa_unsplit(q, unified_kv, ind_p, ptr_p, kv, ind_e, ptr_e, sink, scale, out=None):
    """aiter 0.1.24's pa_sparse_prefill_opus."""
    _pa_unsplit.calls.append(dict(sink=sink))
    return q


def _pa_split(
    q,
    unified_kv,
    ind_p,
    ptr_p,
    kv,
    ind_e,
    ptr_e,
    sink,
    scale,
    out=None,
    num_kv_splits=None,
):
    """aiter 0.1.25 to 0.1.27's pa_sparse_prefill_opus."""
    _pa_split.calls.append(dict(sink=sink, num_kv_splits=num_kv_splits))
    return q


def _mla(
    q,
    unified_kv,
    ind_p,
    ptr_p,
    kv,
    ind_e,
    ptr_e,
    sink,
    scale,
    out=None,
    num_kv_splits=None,
    backend=None,
):
    """aiter >= 0.1.28's mla_sparse_prefill."""
    _mla.calls.append(dict(sink=sink, num_kv_splits=num_kv_splits, extend=ind_e))
    return q


def _pa_hidden(*args, **kwargs):
    """pa_sparse_prefill_opus behind a torch_compile_guard that hides its
    signature, as in aiter 285579b62."""
    _pa_hidden.calls.append(dict(sink=args[7], num_kv_splits=kwargs["num_kv_splits"]))
    return args[0]


def _module(name, **entries):
    module = ModuleType(name)
    for attr, fn in entries.items():
        fn.calls = []
        setattr(module, attr, fn)
    return module


BUILDS = {
    # no bf16 mla_sparse_prefill yet; the module holds only FP8 ASM entries
    "legacy unsplit": {
        MLA_MODULE: _module(MLA_MODULE),
        PA_MODULE: _module(PA_MODULE, pa_sparse_prefill_opus=_pa_unsplit),
    },
    "legacy split-capable": {
        MLA_MODULE: _module(MLA_MODULE),
        PA_MODULE: _module(PA_MODULE, pa_sparse_prefill_opus=_pa_split),
    },
    "hidden signature": {
        MLA_MODULE: _module(MLA_MODULE),
        PA_MODULE: _module(PA_MODULE, pa_sparse_prefill_opus=_pa_hidden),
    },
    "sink-optional": {
        MLA_MODULE: _module(MLA_MODULE, mla_sparse_prefill=_mla),
        PA_MODULE: _module(PA_MODULE, pa_sparse_prefill_opus=_pa_split),
    },
}


@pytest.fixture
def aiter_build(request):
    build = BUILDS[request.param]
    for module in build.values():
        for fn in vars(module).values():
            if callable(fn):
                fn.calls.clear()
    opus._sink_free_entry.cache_clear()
    with patch.dict("sys.modules", build):
        yield request.param
    opus._sink_free_entry.cache_clear()


def _call(attn_sink=None):
    q = torch.zeros(3, HEADS, DIM, dtype=torch.bfloat16)
    kv = torch.zeros(5, DIM, dtype=torch.bfloat16)
    indices = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    indptr = torch.tensor([0, 2, 4, 4], dtype=torch.int32)
    return opus.opus_sparse_prefill(q, kv, (indices, indptr), attn_sink, 0.1)


@pytest.mark.parametrize("aiter_build", ["legacy unsplit"], indirect=True)
def test_an_aiter_without_num_kv_splits_is_not_admitted(aiter_build):
    assert not opus.opus_sparse_prefill_without_sink_available()
    with pytest.raises(RuntimeError, match="without a sink"):
        _call()
    assert _pa_unsplit.calls == []


@pytest.mark.parametrize("aiter_build", ["legacy unsplit"], indirect=True)
def test_a_call_with_a_sink_never_passes_num_kv_splits(aiter_build):
    """The DeepSeek-V4 caller passes a sink and runs on every build."""
    sink = torch.zeros(HEADS)
    _call(attn_sink=sink)
    assert len(_pa_unsplit.calls) == 1
    assert _pa_unsplit.calls[0]["sink"] is sink


@pytest.mark.parametrize("aiter_build", ["legacy split-capable"], indirect=True)
def test_a_legacy_split_capable_aiter_gets_one_split_and_a_null_sink(aiter_build):
    assert opus.opus_sparse_prefill_without_sink_available()
    _call()
    (call,) = _pa_split.calls
    assert call["num_kv_splits"] == 1
    assert call["sink"].shape == (HEADS,)
    assert bool((call["sink"] == -1e30).all())


@pytest.mark.parametrize("aiter_build", ["hidden signature"], indirect=True)
@pytest.mark.parametrize(
    "version, admitted",
    [
        ("0.1.26.dev144+g285579b62.d20261205", True),
        ("0.1.25", True),
        ("0.1.25.dev3", False),
        ("0.1.24", False),
        (None, False),
    ],
)
def test_a_hidden_signature_is_admitted_by_the_aiter_release(
    aiter_build, version, admitted
):
    found = None if version is None else Version(version)
    with patch.object(opus, "_aiter_version", return_value=found):
        assert opus.opus_sparse_prefill_without_sink_available() is admitted
        if not admitted:
            return
        _call()
    (call,) = _pa_hidden.calls
    assert call["num_kv_splits"] == 1
    assert bool((call["sink"] == -1e30).all())


@pytest.mark.parametrize("aiter_build", ["legacy split-capable"], indirect=True)
@pytest.mark.parametrize("error", [TypeError, ValueError])
@pytest.mark.parametrize("version, admitted", [("0.1.25", True), ("0.1.24", False)])
def test_an_unreadable_signature_is_admitted_by_the_aiter_release(
    aiter_build, error, version, admitted
):
    """The check runs at backend start-up, which must not fail on it."""
    with (
        patch.object(opus.inspect, "signature", side_effect=error),
        patch.object(opus, "_aiter_version", return_value=Version(version)),
    ):
        assert opus.opus_sparse_prefill_without_sink_available() is admitted


@pytest.mark.parametrize("aiter_build", ["sink-optional"], indirect=True)
def test_a_sink_optional_aiter_gets_one_split_and_no_sink(aiter_build):
    assert opus.opus_sparse_prefill_without_sink_available()
    _call()
    (call,) = _mla.calls
    assert call["num_kv_splits"] == 1
    assert call["sink"] is None
    assert call["extend"].numel() == 0
    assert _pa_split.calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
