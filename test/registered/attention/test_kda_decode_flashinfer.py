"""Correctness tests for the FlashInfer SM100 KDA decode + MTP backend.

Compares ``FlashInferKDAKernel`` with the Triton KDA reference for decode output,
state updates, and topk=1 target_verify checkpoints. ``recurrent_kda`` is
SM100-only and requires a FlashInfer build that exposes it.
"""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

# SM100 suite, same slot as the CuteDSL KDA prefill test.
# Disabled in public CI until the B200 runner image ships recurrent_kda.
register_cuda_ci(
    est_time=60,
    stage="base-b",
    runner_config="4-gpu-b200",
    disabled="recurrent_kda (SM100 KDA decode) not guaranteed in public CI FlashInfer build",
)

if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10):
    pytest.skip(
        "FlashInfer KDA (recurrent_kda) requires CUDA SM10x (Blackwell).",
        allow_module_level=True,
    )

from sglang.srt.layers.attention.linear.kernels.kda_flashinfer import (  # noqa: E402
    FlashInferKDAKernel,
    _get_flashinfer_kda_kernel,
    build_fused_accept_indices,
)
from sglang.srt.layers.attention.linear.kernels.kda_triton import (  # noqa: E402
    TritonKDAKernel,
)

_available, _ = _get_flashinfer_kda_kernel()
if not _available:
    pytest.skip(
        "FlashInfer build does not expose recurrent_kda (KDA decode).",
        allow_module_level=True,
    )

# KDA: head_k_dim == head_v_dim == 128; single q/v head group (HV == H) here.
H, HV, K, V = 16, 16, 128, 128


# ---------------------------------------------------------------------------
# Inputs (matched to the sglang KDA decode/verify contract: raw per-K gate `a`,
# beta logit `b`, SSM pool [N, HV, V, K], decode cu_seqlens = query_start_loc).
# ---------------------------------------------------------------------------
def _make_decode_inputs(batch_size, device="cuda", dtype=torch.bfloat16):
    B, pool = batch_size, batch_size + 16
    return dict(
        B=B,
        q=(torch.randn(1, B, H, K, device=device, dtype=dtype) * 0.5).contiguous(),
        k=(torch.randn(1, B, H, K, device=device, dtype=dtype) * 0.5).contiguous(),
        v=(torch.randn(1, B, HV, V, device=device, dtype=dtype) * 0.5).contiguous(),
        a=(torch.randn(B, HV * K, device=device, dtype=dtype) * 0.5 - 1.0).contiguous(),
        b=(torch.randn(B, HV, device=device, dtype=dtype) * 0.5).contiguous(),
        A_log=torch.randn(HV, device=device, dtype=torch.float32) * 0.2,
        dt_bias=torch.randn(HV * K, device=device, dtype=torch.float32) * 0.1,
        ssm=(
            torch.randn(pool, HV, V, K, device=device, dtype=dtype) * 0.01
        ).contiguous(),
        cache_indices=torch.arange(B, device=device, dtype=torch.int32),
        qsl=torch.arange(B + 1, device=device, dtype=torch.int32),
    )


def _make_verify_inputs(
    batch_size,
    cache_steps,
    allocated_steps=None,
    device="cuda",
    dtype=torch.bfloat16,
):
    B, T = batch_size, cache_steps
    S = allocated_steps or T
    assert S >= T
    seq, pool = B * T, B + 16
    return dict(
        B=B,
        T=T,
        allocated_steps=S,
        seq=seq,
        q=(torch.randn(1, seq, H, K, device=device, dtype=dtype) * 0.5).contiguous(),
        k=(torch.randn(1, seq, H, K, device=device, dtype=dtype) * 0.5).contiguous(),
        v=(torch.randn(1, seq, HV, V, device=device, dtype=dtype) * 0.5).contiguous(),
        a=(
            torch.randn(seq, HV * K, device=device, dtype=dtype) * 0.5 - 1.0
        ).contiguous(),
        b=(torch.randn(seq, HV, device=device, dtype=dtype) * 0.5).contiguous(),
        A_log=torch.randn(HV, device=device, dtype=torch.float32) * 0.2,
        dt_bias=torch.randn(HV * K, device=device, dtype=torch.float32) * 0.1,
        ssm=(
            torch.randn(pool, HV, V, K, device=device, dtype=dtype) * 0.01
        ).contiguous(),
        cache_indices=torch.arange(B, device=device, dtype=torch.int32),
        qsl=torch.arange(0, seq + 1, T, device=device, dtype=torch.int32),
        intermediate_states=torch.zeros(
            B, S, HV, V, K, device=device, dtype=dtype
        ).contiguous(),
        intermediate_indices=torch.arange(B, device=device, dtype=torch.int32),
    )


def _decode(kern, d, ssm):
    # `ssm` is updated in place (committed-pool decode step); pass a fresh clone.
    return kern.decode(
        d["q"],
        d["k"],
        d["v"],
        d["a"],
        d["b"],
        A_log=d["A_log"],
        dt_bias=d["dt_bias"],
        ssm_states=ssm,
        cache_indices=d["cache_indices"],
        query_start_loc=d["qsl"],
    ).reshape(d["B"], HV, V)


def _verify(kern, d, ssm, intermediate_states):
    return kern.target_verify(
        A_log=d["A_log"],
        dt_bias=d["dt_bias"],
        q=d["q"],
        k=d["k"],
        v=d["v"],
        a=d["a"],
        b=d["b"],
        ssm_states=ssm,
        cache_indices=d["cache_indices"],
        query_start_loc=d["qsl"],
        intermediate_states_buffer=intermediate_states,
        intermediate_state_indices=d["intermediate_indices"],
        cache_steps=d["T"],
        retrieve_parent_token=None,
    ).reshape(d["seq"], HV, V)


def _sequential_decode_states(kern, d):
    """Ground truth for verify checkpoints: single-token decode over each step."""
    B, T = d["B"], d["T"]
    st = d["ssm"].clone()  # committed pool [pool, HV, V, K], updated in place by decode
    ci = d["cache_indices"].long()
    qsl_dec = torch.arange(B + 1, device=st.device, dtype=torch.int32)
    ref = torch.zeros(B, T, HV, V, K, device=st.device, dtype=st.dtype)
    for t in range(T):
        pos = torch.arange(B, device=st.device) * T + t  # token t of each request
        kern.decode(
            d["q"][:, pos].contiguous(),
            d["k"][:, pos].contiguous(),
            d["v"][:, pos].contiguous(),
            d["a"][pos].contiguous(),
            d["b"][pos].contiguous(),
            A_log=d["A_log"],
            dt_bias=d["dt_bias"],
            ssm_states=st,
            cache_indices=d["cache_indices"],
            query_start_loc=qsl_dec,
        )
        ref[:, t] = st[ci]  # post-token-t state for each request
    return ref


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("batch_size", [1, 8, 64, 128])
def test_kda_decode_flashinfer_matches_triton(batch_size):
    """FlashInfer decode output + committed-pool state update match the Triton
    KDA decode reference."""
    torch.manual_seed(batch_size)
    d = _make_decode_inputs(batch_size)
    fi, tri = FlashInferKDAKernel(), TritonKDAKernel()

    st_ref = d["ssm"].clone()
    ref_out = _decode(tri, d, st_ref).float()
    st_fi = d["ssm"].clone()
    out = _decode(fi, d, st_fi).float()
    torch.cuda.synchronize()

    assert torch.isfinite(out).all(), "FlashInfer decode output has non-finite values"
    assert torch.isfinite(st_fi).all(), "FlashInfer decode state has non-finite values"

    o_err = (out - ref_out).abs()
    # bf16 recurrent step; B200 kernel-unit measured out max-abs-diff ~1e-4.
    assert o_err.max().item() < 1e-2, f"decode out max diff {o_err.max().item():.2e}"
    assert o_err.mean().item() < 1e-3, f"decode out mean diff {o_err.mean().item():.2e}"

    # Updated committed-pool slots (SSM state [HV, V, K]) must match too.
    idx = d["cache_indices"].long()
    s_err = (st_fi[idx].float() - st_ref[idx].float()).abs()
    assert s_err.max().item() < 1e-1, f"decode state max diff {s_err.max().item():.2e}"
    assert s_err.mean().item() < 1e-2, (
        f"decode state mean diff {s_err.mean().item():.2e}"
    )


@pytest.mark.parametrize("batch_size,num_spec", [(1, 7), (8, 7), (32, 3)])
def test_kda_target_verify_flashinfer_matches_triton(batch_size, num_spec):
    """FlashInfer MTP / target_verify (topk=1) per-draft-token output matches the
    Triton KDA verify reference over T = 1 + num_spec draft tokens per sequence."""
    torch.manual_seed(batch_size + num_spec)
    d = _make_verify_inputs(batch_size, 1 + num_spec)
    fi, tri = FlashInferKDAKernel(), TritonKDAKernel()

    ref_out = _verify(
        tri, d, d["ssm"].clone(), d["intermediate_states"].clone()
    ).float()
    out = _verify(fi, d, d["ssm"].clone(), d["intermediate_states"].clone()).float()
    torch.cuda.synchronize()

    assert torch.isfinite(out).all(), "FlashInfer verify output has non-finite values"
    o_err = (out - ref_out).abs()
    # B200 kernel-unit measured verify out max-abs-diff ~2e-4.
    assert o_err.max().item() < 1e-2, f"verify out max diff {o_err.max().item():.2e}"
    assert o_err.mean().item() < 1e-3, f"verify out mean diff {o_err.mean().item():.2e}"


@pytest.mark.parametrize("batch_size,num_spec", [(1, 7), (8, 3)])
def test_kda_target_verify_flashinfer_strided_qkv(batch_size, num_spec):
    """Strided q/k/v views of a packed qkv projection must verify exactly like
    contiguous q/k/v."""
    torch.manual_seed(2000 + batch_size + num_spec)
    d = _make_verify_inputs(batch_size, 1 + num_spec)
    qk, vd = H * K, HV * V
    qkv = torch.cat(
        [
            d["q"].reshape(1, d["seq"], qk),
            d["k"].reshape(1, d["seq"], qk),
            d["v"].reshape(1, d["seq"], vd),
        ],
        dim=-1,
    )
    strided = dict(
        d,
        q=qkv[..., :qk].view(1, d["seq"], H, K),
        k=qkv[..., qk : 2 * qk].view(1, d["seq"], H, K),
        v=qkv[..., 2 * qk :].view(1, d["seq"], HV, V),
    )
    assert not strided["q"].is_contiguous()
    fi = FlashInferKDAKernel()

    ref_states = d["intermediate_states"].clone()
    ref_out = _verify(fi, d, d["ssm"].clone(), ref_states).float()
    got_states = d["intermediate_states"].clone()
    out = _verify(fi, strided, d["ssm"].clone(), got_states).float()
    torch.cuda.synchronize()

    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
    torch.testing.assert_close(got_states, ref_states, rtol=0, atol=0)


@pytest.mark.parametrize(
    "batch_size,num_spec,extra_steps",
    [(1, 7, 0), (8, 7, 0), (32, 3, 2)],
)
def test_kda_target_verify_flashinfer_checkpoint_states(
    batch_size, num_spec, extra_steps
):
    """Checkpoint states must match true sequential decode states."""
    torch.manual_seed(1000 + batch_size + num_spec)
    cache_steps = 1 + num_spec
    d = _make_verify_inputs(
        batch_size,
        cache_steps,
        allocated_steps=cache_steps + extra_steps,
    )
    fi = FlashInferKDAKernel()

    ref_states = _sequential_decode_states(fi, d).float()

    intermediate_states = d["intermediate_states"].clone()
    _verify(
        fi, d, d["ssm"].clone(), intermediate_states
    )  # fills intermediate_states[n, t] in place
    torch.cuda.synchronize()

    got = intermediate_states[:, : d["T"]].float()  # [B, T, HV, V, K] checkpoint states
    assert torch.isfinite(got).all(), "verify checkpoint states have non-finite values"
    s_err = (got - ref_states).abs()
    # bf16 recurrent state; same tolerance as the decode committed-state check.
    assert s_err.max().item() < 1e-1, (
        f"checkpoint state max diff {s_err.max().item():.2e}"
    )
    assert s_err.mean().item() < 1e-2, (
        f"checkpoint state mean diff {s_err.mean().item():.2e}"
    )


def test_kda_target_verify_flashinfer_fused_accept_request_rows():
    """Fused-accept verify addresses scratch by request-table row, even when
    mamba slots exceed the scratch rows, and an eager padded entry (row 0,
    slot 0) neither reads nor writes row 0."""
    torch.manual_seed(2024)
    T = 4
    d = _make_verify_inputs(3, T)  # two requests + one padded entry
    fi = FlashInferKDAKernel()

    # Reference: the non-fused verify seeded from the committed pool.
    seeds = d["ssm"][:3].clone()
    ref_scratch = d["intermediate_states"].clone()
    ref_out = _verify(fi, d, d["ssm"].clone(), ref_scratch).float()

    request_rows = torch.tensor([1, 2, 0], device="cuda", dtype=torch.int64)
    slots = torch.tensor([9, 11, 0], device="cuda", dtype=torch.int32)
    nat = [2, 1]
    scratch = torch.randn(3, T, HV, V, K, device="cuda", dtype=torch.bfloat16)
    scratch[0] = float("nan")
    for n in range(2):
        scratch[n + 1, nat[n] - 1] = seeds[n]
    accept_count = torch.tensor(
        [99, *(n - 1 for n in nat)], device="cuda", dtype=torch.int32
    )
    indices, num_accepted = build_fused_accept_indices(
        scratch_rows=request_rows,
        slots=slots,
        scratch_pitch=T,
        draft_token_num=T,
        accept_count=accept_count,
    )
    out = fi.target_verify(
        A_log=d["A_log"],
        dt_bias=d["dt_bias"],
        q=d["q"],
        k=d["k"],
        v=d["v"],
        a=d["a"],
        b=d["b"],
        ssm_states=d["ssm"].clone(),
        cache_indices=slots,
        query_start_loc=d["qsl"],
        intermediate_states_buffer=scratch,
        intermediate_state_indices=d["intermediate_indices"],
        cache_steps=T,
        retrieve_parent_token=None,
        fused_accept_state_indices=indices,
        fused_accept_num_accepted=num_accepted,
    ).reshape(d["seq"], HV, V)
    torch.cuda.synchronize()

    assert torch.isnan(scratch[0]).all(), "the padded entry wrote row 0"
    real = slice(0, 2 * T)
    out = out[real].float()
    assert torch.isfinite(out).all(), "fused verify output has non-finite values"
    o_err = (out - ref_out[real]).abs()
    assert o_err.max().item() < 1e-2, f"fused out max diff {o_err.max().item():.2e}"
    s_err = (scratch[1:3].float() - ref_scratch[:2].float()).abs()
    assert s_err.max().item() < 1e-1, (
        f"fused checkpoint max diff {s_err.max().item():.2e}"
    )


def _entry_pitched_scratch(rows, steps, pitch_steps, fill=float("nan")):
    """``[rows, steps, HV, V, K]`` scratch whose rows sit ``pitch_steps`` steps
    apart in one buffer, as request entries hold them on unified storage. The
    buffer ends at the last row's steps, so nothing past them is addressable."""
    step_elems = HV * V * K
    flat = torch.full(
        ((rows - 1) * pitch_steps + steps, HV, V, K),
        fill,
        device="cuda",
        dtype=torch.bfloat16,
    )
    view = flat.as_strided(
        (rows, steps, HV, V, K),
        (pitch_steps * step_elems, step_elems, V * K, K, 1),
    )
    return flat, view


@pytest.mark.parametrize("fused", [False, True])
def test_kda_target_verify_flashinfer_entry_pitched_scratch_rows(fused):
    """Verify writes and (fused) seeds each request at its own scratch row of
    an entry-pitched scratch, rows != batch positions; padding and untouched
    rows stay untouched, and the checkpoints match a contiguous verify."""
    torch.manual_seed(77 + fused)
    T, pitch = 4, 7
    d = _make_verify_inputs(3, T)  # two requests + one padded entry
    fi = FlashInferKDAKernel()
    ref_scratch = d["intermediate_states"].clone()
    ref_out = _verify(fi, d, d["ssm"].clone(), ref_scratch).float()

    rows = torch.tensor([4, 2, 0], device="cuda", dtype=torch.int32)
    slots = torch.tensor([0, 1, -1 if fused else 2], device="cuda", dtype=torch.int32)
    flat, scratch = _entry_pitched_scratch(5, T, pitch)
    kwargs = {}
    if fused:
        nat = [3, 1]
        for n in range(2):
            scratch[rows[n], nat[n] - 1] = d["ssm"][n]
        accept_count = torch.zeros(5, device="cuda", dtype=torch.int32)
        accept_count[rows[:2].long()] = (
            torch.tensor(nat, device="cuda", dtype=torch.int32) - 1
        )
        indices, num_accepted = build_fused_accept_indices(
            scratch_rows=rows,
            slots=slots,
            scratch_pitch=pitch,
            draft_token_num=T,
            accept_count=accept_count,
        )
        kwargs = dict(
            fused_accept_state_indices=indices, fused_accept_num_accepted=num_accepted
        )
    out = fi.target_verify(
        A_log=d["A_log"],
        dt_bias=d["dt_bias"],
        q=d["q"],
        k=d["k"],
        v=d["v"],
        a=d["a"],
        b=d["b"],
        ssm_states=d["ssm"].clone(),
        cache_indices=slots,
        query_start_loc=d["qsl"],
        intermediate_states_buffer=scratch,
        intermediate_state_indices=rows,
        cache_steps=T,
        retrieve_parent_token=None,
        **kwargs,
    ).reshape(d["seq"], HV, V)
    torch.cuda.synchronize()

    real = slice(0, 2 * T)
    o_err = (out[real].float() - ref_out[real]).abs()
    assert o_err.max().item() < 1e-2, f"out max diff {o_err.max().item():.2e}"
    for n in range(2):
        s_err = (scratch[rows[n]].float() - ref_scratch[n].float()).abs()
        assert s_err.max().item() < 1e-1, f"row {n} checkpoint diff {s_err.max():.2e}"
    for untouched in (1, 3):
        assert torch.isnan(scratch[untouched]).all(), f"row {untouched} was written"
    gaps = torch.ones(flat.shape[0], dtype=torch.bool)
    for r in range(5):
        gaps[r * pitch : r * pitch + T] = False
    assert torch.isnan(flat[gaps.cuda()]).all(), "a write landed between rows"
    if fused:
        assert torch.isnan(scratch[0]).all(), "the padded entry wrote row 0"


def test_kda_target_verify_flashinfer_rejects_tree_spec():
    """Tree speculation (retrieve_parent_token != None) is unsupported (topk=1
    linear chain only) and must raise, not silently miscompute."""
    d = _make_verify_inputs(2, 4)
    parent = torch.zeros(d["seq"], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="topk=1"):
        FlashInferKDAKernel().target_verify(
            A_log=d["A_log"],
            dt_bias=d["dt_bias"],
            q=d["q"],
            k=d["k"],
            v=d["v"],
            a=d["a"],
            b=d["b"],
            ssm_states=d["ssm"].clone(),
            cache_indices=d["cache_indices"],
            query_start_loc=d["qsl"],
            intermediate_states_buffer=d["intermediate_states"].clone(),
            intermediate_state_indices=d["intermediate_indices"],
            cache_steps=d["T"],
            retrieve_parent_token=parent,
        )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
