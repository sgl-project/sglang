"""Correctness tests for the FlashKDA prefill backend.

The bounded-gate cases accept either the legacy MoonshotAI package or the
stable vllm-project ABI. Fused Kimi softplus cases require the stable ABI with
``float? lower_bound`` and int32 offsets, and run only on SM90. Legacy-ABI
fallback coverage mocks schema detection and checks the real Triton result.

The optional package is not in the public runner image, so these tests remain
available for explicit GPU correctness runs.
"""

from unittest.mock import patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

# SM90+ single-GPU kernel-unit suite. Disabled in CI: flash_kda is not in the
# public runner image, and the module-level pytest.skip aborts non-zero under
# `python3 file.py`. Drop `disabled=` once flash_kda ships in the runner image;
# still runs locally / on internal CI where it is installed.
register_cuda_ci(
    est_time=20,
    stage="base-b",
    runner_config="1-gpu-large",
    disabled="flash_kda not in public CI runner image (only on Ant-internal PyPI)",
)

if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9):
    pytest.skip(
        "FlashKDA requires CUDA SM90+ (Hopper or newer).",
        allow_module_level=True,
    )
try:
    import flash_kda  # noqa: F401
except ImportError:
    pytest.skip(
        "flash_kda not installed (install MoonshotAI/FlashKDA for bounded gate "
        "or vllm-project/FlashKDA@8ce7af171c8f9b7703146d98949012e7a56e14d4 "
        "for Kimi softplus).",
        allow_module_level=True,
    )

from sglang.kernels.ops.attention.fla.index import (  # noqa: E402
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from sglang.kernels.ops.attention.fla.kda import chunk_kda  # noqa: E402
from sglang.srt.layers.attention.linear.kernels import kda_flashkda  # noqa: E402
from sglang.srt.layers.attention.linear.kernels.kda_flashkda import (  # noqa: E402
    FlashKDAKernel,
)

LOWER_BOUND = -5.0
H, K, V = 16, 128, 128  # FlashKDA requires K == V == 128, HV == H


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0
    ).item()


def _make_inputs(seq_lens, beta_is_raw=False, cache_slot=None):
    n = len(seq_lens)
    cu = torch.zeros(n + 1, device="cuda", dtype=torch.int32)
    cu[1:] = torch.tensor(seq_lens, device="cuda").cumsum(0)
    total = int(cu[-1].item())
    idx = torch.arange(n, device="cuda", dtype=torch.int32)
    if cache_slot is not None:
        assert n == 1
        idx = torch.tensor([cache_slot], device="cuda", dtype=torch.int32)
        pool_storage = torch.randn(6, H, V, K * 2, device="cuda", dtype=torch.float32)
        pool = pool_storage[..., ::2]
        pool.mul_(0.1)
    else:
        pool = torch.randn(n, H, V, K, device="cuda", dtype=torch.float32) * 0.1
    if beta_is_raw:
        beta = torch.randn(1, total, H, device="cuda", dtype=torch.bfloat16)
    else:
        beta = (torch.rand(1, total, H, device="cuda") * 0.8 + 0.1).to(torch.bfloat16)
    return dict(
        cu=cu,
        idx=idx,
        # RAW q/k (FlashKDA L2-norms internally; chunk_kda via use_qk_l2norm).
        q=torch.randn(1, total, H, K, device="cuda", dtype=torch.bfloat16) * 0.5,
        k=torch.randn(1, total, H, K, device="cuda", dtype=torch.bfloat16) * 0.5,
        v=torch.randn(1, total, H, V, device="cuda", dtype=torch.bfloat16) * 0.5,
        g=torch.randn(1, total, H, K, device="cuda", dtype=torch.bfloat16) * 0.5,
        # Raw beta exercises the production Kimi path; bounded legacy tests
        # retain post-sigmoid beta and let the adapter invert it.
        beta=beta,
        beta_is_raw=beta_is_raw,
        A_log=torch.randn(1, 1, H, 1, device="cuda", dtype=torch.float32) * 0.5,
        dt_bias=torch.randn(H * K, device="cuda", dtype=torch.float32) * 0.1,
        pool=pool,
    )


def _chunk_kda_ref(d, lower_bound):
    """Triton chunk_kda reference. chunk_kda mutates g/v and the state in place,
    so feed clones; returns (output, updated_state_slots)."""
    st = d["pool"][d["idx"]].contiguous()
    ref_indices = torch.arange(
        d["idx"].numel(), device=d["idx"].device, dtype=torch.int32
    )
    out = chunk_kda(
        q=d["q"].clone(),
        k=d["k"].clone(),
        v=d["v"].clone(),
        g=d["g"].clone(),
        beta=d["beta"].clone(),
        initial_state=st,
        initial_state_indices=ref_indices,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=d["cu"],
        A_log=d["A_log"],
        dt_bias=d["dt_bias"],
        lower_bound=lower_bound,
        beta_is_raw=d["beta_is_raw"],
    )
    return out, st


def _clone_strided_pool(pool):
    clone = torch.empty_strided(
        pool.shape, pool.stride(), dtype=pool.dtype, device=pool.device
    )
    clone.copy_(pool)
    return clone


def _run_flashkda(d, state_pool, seq_lens, lower_bound, token_slice=None, **kwargs):
    token_slice = slice(None) if token_slice is None else token_slice
    if token_slice == slice(None):
        cu = d["cu"]
    else:
        length = d["q"][:, token_slice].shape[1]
        cu = torch.tensor([0, length], device="cuda", dtype=torch.int32)
    return FlashKDAKernel().extend(
        d["q"][:, token_slice].clone(),
        d["k"][:, token_slice].clone(),
        d["v"][:, token_slice].clone(),
        d["g"][:, token_slice].clone(),
        d["beta"][:, token_slice].clone(),
        ssm_states=state_pool,
        cache_indices=d["idx"],
        query_start_loc=cu,
        A_log=d["A_log"],
        dt_bias=d["dt_bias"],
        lower_bound=lower_bound,
        beta_is_raw=d["beta_is_raw"],
        extend_seq_lens_cpu=seq_lens,
        **kwargs,
    )


def _assert_softplus_matches(ref_out, ref_state, out, state_pool, idx):
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert torch.isfinite(state_pool[idx]).all()
    torch.testing.assert_close(out, ref_out, atol=0.03, rtol=0.03)
    torch.testing.assert_close(state_pool[idx], ref_state, atol=0.03, rtol=0.03)


def _require_sm90():
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Kimi softplus FlashKDA is enabled only on SM90")


def _require_stable_softplus_abi():
    _require_sm90()
    if not kda_flashkda._supports_softplus_schema():
        pytest.skip("Fused softplus requires the stable FlashKDA ABI")


@pytest.mark.parametrize("length", [64, 192, 2048, 4096, 8192])
def test_flashkda_softplus_matches_triton_with_raw_beta_and_strided_state(length):
    _require_stable_softplus_abi()
    torch.manual_seed(length)
    d = _make_inputs([length], beta_is_raw=True, cache_slot=4)
    assert not d["pool"].is_contiguous()
    ref_out, ref_state = _chunk_kda_ref(d, None)
    state_pool = _clone_strided_pool(d["pool"])
    assert not state_pool.is_contiguous()
    original = state_pool.clone()

    with patch.object(flash_kda, "fwd", wraps=flash_kda.fwd) as fused:
        out = _run_flashkda(d, state_pool, [length], None)

    fused.assert_called_once()
    _assert_softplus_matches(ref_out, ref_state, out, state_pool, d["idx"])
    untouched = torch.tensor([0, 1, 2, 3, 5], device="cuda")
    torch.testing.assert_close(
        state_pool[untouched], original[untouched], atol=0, rtol=0
    )


def test_flashkda_softplus_legacy_abi_falls_back_to_triton():
    _require_sm90()
    torch.manual_seed(101)
    d = _make_inputs([128], beta_is_raw=True, cache_slot=4)
    ref_out, ref_state = _chunk_kda_ref(d, None)
    state_pool = d["pool"].contiguous()

    with (
        patch.object(kda_flashkda, "_supports_softplus_schema", return_value=False),
        patch.object(flash_kda, "fwd", side_effect=AssertionError("fused path")),
    ):
        out = _run_flashkda(d, state_pool, [128], None)

    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref_out, atol=0, rtol=0)
    torch.testing.assert_close(state_pool[d["idx"]], ref_state, atol=0, rtol=0)


@pytest.mark.parametrize(
    "total,split,expected_fused_calls",
    [(516, 257, 0), (8191, 4096, 1), (8192, 4096, 2)],
)
def test_flashkda_softplus_state_handoff_matches_full_triton(
    total, split, expected_fused_calls
):
    _require_stable_softplus_abi()
    torch.manual_seed(total)
    d = _make_inputs([total], beta_is_raw=True, cache_slot=2)
    ref_out, ref_state = _chunk_kda_ref(d, None)
    state_pool = d["pool"].contiguous()
    outputs = []

    with patch.object(flash_kda, "fwd", wraps=flash_kda.fwd) as fused:
        for start, end in ((0, split), (split, total)):
            outputs.append(
                _run_flashkda(
                    d,
                    state_pool,
                    [end - start],
                    None,
                    token_slice=slice(start, end),
                )
            )

    assert fused.call_count == expected_fused_calls
    out = torch.cat(outputs, dim=1)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref_out, atol=0.03, rtol=0.03)
    torch.testing.assert_close(state_pool[d["idx"]], ref_state, atol=0.03, rtol=0.03)


@pytest.mark.parametrize(
    "mode", ["tracked", "speculative", "batch", "no_cpu_lengths", "non_aligned_tail"]
)
def test_flashkda_softplus_ineligible_paths_use_triton(mode):
    _require_sm90()
    torch.manual_seed(1000 + len(mode))
    if mode == "batch":
        seq_lens = [128, 255]
    elif mode == "non_aligned_tail":
        seq_lens = [255]
    else:
        seq_lens = [128]
    d = _make_inputs(seq_lens, beta_is_raw=True)
    ref_out, ref_state = _chunk_kda_ref(d, None)
    state_pool = d["pool"].contiguous()
    kwargs = {}
    extend_lens = seq_lens
    if mode == "tracked":
        kwargs["return_intermediate_states"] = True
    elif mode == "speculative":
        kwargs["is_spec_decode"] = True
    elif mode == "no_cpu_lengths":
        extend_lens = None

    with patch.object(flash_kda, "fwd", side_effect=AssertionError("fused path")):
        result = _run_flashkda(d, state_pool, extend_lens, None, **kwargs)
    out, intermediate = result if mode == "tracked" else (result, None)
    if mode == "tracked":
        assert intermediate is not None

    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref_out, atol=0, rtol=0)
    torch.testing.assert_close(state_pool[d["idx"]], ref_state, atol=0, rtol=0)


def test_flashkda_softplus_capture_replays_triton_with_changed_inputs():
    _require_sm90()
    torch.manual_seed(91)
    d = _make_inputs([128], beta_is_raw=True)
    state_pool = d["pool"].contiguous()
    kernel = FlashKDAKernel()
    chunk_indices = prepare_chunk_indices(d["cu"], 64)
    chunk_offsets = prepare_chunk_offsets(d["cu"], 64)

    _run_flashkda(
        d,
        d["pool"].contiguous(),
        None,
        None,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    graph = torch.cuda.CUDAGraph()
    with patch.object(flash_kda, "fwd", side_effect=AssertionError("fused path")):
        with torch.cuda.graph(graph):
            graph_out = kernel.extend(
                d["q"],
                d["k"],
                d["v"],
                d["g"],
                d["beta"],
                ssm_states=state_pool,
                cache_indices=d["idx"],
                query_start_loc=d["cu"],
                A_log=d["A_log"],
                dt_bias=d["dt_bias"],
                lower_bound=None,
                beta_is_raw=True,
                extend_seq_lens_cpu=[128],
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
            )
        with torch.no_grad():
            for name in ("q", "k", "v", "g", "beta"):
                d[name].normal_()
            state_pool.copy_(torch.randn_like(state_pool))
        ref_out, ref_state = _chunk_kda_ref(d | {"pool": state_pool.clone()}, None)
        graph.replay()

    torch.cuda.synchronize()
    torch.testing.assert_close(graph_out, ref_out, atol=0, rtol=0)
    torch.testing.assert_close(state_pool[d["idx"]], ref_state, atol=0, rtol=0)


@pytest.mark.parametrize("seq_lens", [[128], [128, 384, 512], [96] * 4])
def test_flashkda_matches_triton_safe_gate(seq_lens):
    torch.manual_seed(len(seq_lens))
    d = _make_inputs(seq_lens)

    ref_out, ref_state = _chunk_kda_ref(d, LOWER_BOUND)

    st_fk = d["pool"].clone()
    out = FlashKDAKernel().extend(
        d["q"].clone(),
        d["k"].clone(),
        d["v"].clone(),
        d["g"].clone(),
        d["beta"].clone(),
        ssm_states=st_fk,
        cache_indices=d["idx"],
        query_start_loc=d["cu"],
        A_log=d["A_log"],
        dt_bias=d["dt_bias"],
        lower_bound=LOWER_BOUND,
        extend_seq_lens_cpu=seq_lens,
    )
    torch.cuda.synchronize()

    assert isinstance(out, torch.Tensor)
    assert torch.isfinite(out).all(), "FlashKDA output has non-finite values"
    assert torch.isfinite(st_fk).all(), "FlashKDA final state has non-finite values"
    # bf16 cross-implementation noise (chunk=16 CUTLASS vs chunk=64 Triton);
    # measured cos ~0.985 output / ~0.9999 state on H20-3e and B200.
    assert _cos(ref_out, out) > 0.95, f"output cos too low: {_cos(ref_out, out):.4f}"
    assert _cos(ref_state, st_fk[d["idx"]]) > 0.99, (
        f"state cos too low: {_cos(ref_state, st_fk[d['idx']]):.4f}"
    )


def test_flashkda_falls_back_for_post_sigmoid_softplus_beta():
    """Softplus with post-sigmoid beta stays on Triton; Kimi passes raw beta."""
    torch.manual_seed(0)
    d = _make_inputs([256])

    ref_out, _ = _chunk_kda_ref(d, None)

    st_fk = d["pool"].clone()
    out = FlashKDAKernel().extend(
        d["q"].clone(),
        d["k"].clone(),
        d["v"].clone(),
        d["g"].clone(),
        d["beta"].clone(),
        ssm_states=st_fk,
        cache_indices=d["idx"],
        query_start_loc=d["cu"],
        A_log=d["A_log"],
        dt_bias=d["dt_bias"],
        lower_bound=None,
        extend_seq_lens_cpu=[256],
    )
    torch.cuda.synchronize()

    assert isinstance(out, torch.Tensor)
    assert torch.isfinite(out).all()
    # Same Triton code path as the reference -> matches closely.
    assert _cos(ref_out, out) > 0.999, f"fallback cos too low: {_cos(ref_out, out):.4f}"


def test_flashkda_spec_verify_falls_back():
    """Speculative verify / draft-extend (is_spec_decode=True) must route to the
    Triton fallback even with a safe gate and in-range seqs -- FlashKDA commits
    the recurrent state in place, which would break draft rollback."""
    torch.manual_seed(0)
    d = _make_inputs([256])
    ref_out, _ = _chunk_kda_ref(d, LOWER_BOUND)

    st_fk = d["pool"].clone()
    out = FlashKDAKernel().extend(
        d["q"].clone(),
        d["k"].clone(),
        d["v"].clone(),
        d["g"].clone(),
        d["beta"].clone(),
        ssm_states=st_fk,
        cache_indices=d["idx"],
        query_start_loc=d["cu"],
        A_log=d["A_log"],
        dt_bias=d["dt_bias"],
        lower_bound=LOWER_BOUND,
        extend_seq_lens_cpu=[256],
        is_spec_decode=True,
    )
    torch.cuda.synchronize()

    assert isinstance(out, torch.Tensor)
    assert torch.isfinite(out).all()
    # Took the Triton fallback (not FlashKDA) -> matches chunk_kda closely. If
    # FlashKDA had run, the cross-impl cos would be ~0.985 and this would fail.
    assert _cos(ref_out, out) > 0.999, (
        f"spec-decode did not fall back: {_cos(ref_out, out):.4f}"
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
