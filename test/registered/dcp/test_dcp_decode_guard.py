"""CPU unit tests for the DCP-decode capability guard (ISSUE-046 / P-046).

Pins the single source of truth
(``configs.attention_execution.backend_supports_dcp_decode``) and the two
refusal points that read it:

* the arg-resolution guard
  ``arg_groups.attention_hook._check_dcp_decode_capability`` -- fires before the
  KV pool is widened or weights are loaded; and
* the instantiated-backend check
  ``model_runner_components.attention_backend_setup._require_dcp_decode`` --
  catches a non-DCP backend substituted under a DCP-capable string (Qwen
  compressed-QSA always runs ``QwenSparseAttnBackend``, even under
  ``--attention-backend triton``).

The ``guard_hit``-before-pool/weight ordering is an end-to-end property verified
on GPU (``results/reverify/r2_dcp_guard``: ``kv_alloc_lines=0
weight_load_lines=0``); these CPU tests pin the capability logic that drives it.
No GPU is required for the assertions below.

Usage:
    python -m pytest test/registered/dcp/test_dcp_decode_guard.py -q
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.configs.attention_execution import (
    attention_dcp_size,
    backend_supports_dcp_decode,
)
from sglang.srt.configs.model_config import AttentionArch
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _model_config(arch):
    # attention_dcp_size reads attention_arch; the MLA branch with
    # is_draft_worker=False returns dcp_size without touching hf_config.
    return SimpleNamespace(attention_arch=arch, hf_config=SimpleNamespace())


def _fake_server_args(attention_backend, dcp_size, prefill=None, decode=None):
    # ResolvedView reads these fields off the record; _resolved_overrides=None
    # means no declaration overlay, so the raw fields are the resolved values.
    return SimpleNamespace(
        attention_backend=attention_backend,
        prefill_attention_backend=prefill,
        decode_attention_backend=decode,
        dcp_size=dcp_size,
        _resolved_overrides=None,
    )


# Backends that do NOT implement non-MLA (GQA/MHA) DCP decode on CUDA. QSA is
# the observed silently-wrong case (ISSUE-046); the rest share the same
# execution-width-1 fate while the KV pool would still be widened to dcp_size.
NON_DCP_NON_MLA_BACKENDS = [
    "flashinfer",
    "fa3",
    "fa4",
    "trtllm_mha",
    "qsa",
    "torch_native",
    "flex_attention",
]


# --- single source of truth: the capability predicate -----------------------


@pytest.mark.parametrize("backend", NON_DCP_NON_MLA_BACKENDS)
@pytest.mark.parametrize("dcp_size", [2, 4])
def test_non_mla_non_triton_backend_has_no_dcp_decode(backend, dcp_size):
    mc = _model_config(AttentionArch.MHA)
    assert (
        attention_dcp_size(
            backend=backend,
            model_config=mc,
            dcp_size=dcp_size,
            is_draft_worker=False,
            is_dspark=False,
            is_hip=False,
        )
        == 1
    )
    assert not backend_supports_dcp_decode(backend, mc, dcp_size=dcp_size)


@pytest.mark.parametrize("dcp_size", [2, 4])
def test_triton_non_mla_supports_dcp_decode(dcp_size):
    mc = _model_config(AttentionArch.MHA)
    assert backend_supports_dcp_decode("triton", mc, dcp_size=dcp_size)


@pytest.mark.parametrize("backend", ["flashinfer", "trtllm_mla", "cutedsl_mla"])
@pytest.mark.parametrize("dcp_size", [2, 4])
def test_mla_supports_dcp_decode(backend, dcp_size):
    mc = _model_config(AttentionArch.MLA)
    assert backend_supports_dcp_decode(backend, mc, dcp_size=dcp_size)


# --- arg-resolution guard (fires before pool widening / weight load) ---------


@pytest.mark.parametrize("backend", NON_DCP_NON_MLA_BACKENDS)
def test_guard_refuses_non_mla_non_triton(backend):
    from sglang.srt.arg_groups import attention_hook

    sa = _fake_server_args(backend, dcp_size=2)
    mc = _model_config(AttentionArch.MHA)
    with patch.object(attention_hook, "get_platform") as gp:
        gp.return_value = SimpleNamespace(is_cuda=True)
        with pytest.raises(ValueError, match="dcp-size"):
            attention_hook._check_dcp_decode_capability(sa, mc)


@pytest.mark.parametrize(
    "backend,arch",
    [
        ("triton", AttentionArch.MHA),
        ("flashinfer", AttentionArch.MLA),
        ("trtllm_mla", AttentionArch.MLA),
        ("cutedsl_mla", AttentionArch.MLA),
    ],
)
def test_guard_allows_dcp_capable(backend, arch):
    from sglang.srt.arg_groups import attention_hook

    sa = _fake_server_args(backend, dcp_size=2)
    mc = _model_config(arch)
    with patch.object(attention_hook, "get_platform") as gp:
        gp.return_value = SimpleNamespace(is_cuda=True)
        attention_hook._check_dcp_decode_capability(sa, mc)  # must not raise


def test_guard_skips_dcp_size_one():
    from sglang.srt.arg_groups import attention_hook

    sa = _fake_server_args("flashinfer", dcp_size=1)
    mc = _model_config(AttentionArch.MHA)
    with patch.object(attention_hook, "get_platform") as gp:
        gp.return_value = SimpleNamespace(is_cuda=True)
        attention_hook._check_dcp_decode_capability(sa, mc)  # width 1, no DCP


def test_guard_skips_non_cuda_platform():
    # XPU/NPU/ROCm have their own DCP contract; this guard is CUDA-scoped.
    from sglang.srt.arg_groups import attention_hook

    sa = _fake_server_args("flashinfer", dcp_size=2)
    mc = _model_config(AttentionArch.MHA)
    with patch.object(attention_hook, "get_platform") as gp:
        gp.return_value = SimpleNamespace(is_cuda=False)
        attention_hook._check_dcp_decode_capability(sa, mc)  # must not raise


# --- capability attribute on the backend classes ----------------------------


def test_capability_attribute_defaults():
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    assert AttentionBackend.supports_dcp_decode is False
    assert TritonAttnBackend.supports_dcp_decode is True


def test_qsa_backend_does_not_declare_dcp_decode():
    qsa = pytest.importorskip("sglang.srt.layers.attention.qwen_sparse_attn_backend")
    assert qsa.QwenSparseAttnBackend.supports_dcp_decode is False


# --- instantiated-backend check (catches string substitution) ---------------


@pytest.mark.parametrize("supports", [False, True])
def test_require_dcp_decode_reads_instantiated_capability(supports):
    from sglang.srt.model_executor.model_runner_components import (
        attention_backend_setup as setup,
    )

    decode_backend = SimpleNamespace(supports_dcp_decode=supports)
    attn_backend = SimpleNamespace(resolve=lambda mode: decode_backend)
    model_runner = SimpleNamespace(
        is_draft_worker=False,
        model_config=SimpleNamespace(attention_arch=AttentionArch.MHA),
    )
    with (
        patch.object(setup, "get_parallel") as parallel,
        patch.object(setup, "get_platform") as platform,
    ):
        parallel.return_value = SimpleNamespace(dcp_enabled=True)
        platform.return_value = SimpleNamespace(is_cuda=True)
        if supports:
            setup._require_dcp_decode(model_runner, attn_backend)  # no raise
        else:
            with pytest.raises(ValueError, match="dcp-size"):
                setup._require_dcp_decode(model_runner, attn_backend)


def test_require_dcp_decode_skips_mla():
    from sglang.srt.model_executor.model_runner_components import (
        attention_backend_setup as setup,
    )

    # MLA carries DCP through the arch path; a non-DCP-decode flag must not
    # refuse it (the attribute only gates non-MLA backends).
    decode_backend = SimpleNamespace(supports_dcp_decode=False)
    attn_backend = SimpleNamespace(resolve=lambda mode: decode_backend)
    model_runner = SimpleNamespace(
        is_draft_worker=False,
        model_config=SimpleNamespace(attention_arch=AttentionArch.MLA),
    )
    with (
        patch.object(setup, "get_parallel") as parallel,
        patch.object(setup, "get_platform") as platform,
    ):
        parallel.return_value = SimpleNamespace(dcp_enabled=True)
        platform.return_value = SimpleNamespace(is_cuda=True)
        setup._require_dcp_decode(model_runner, attn_backend)  # no raise
