from __future__ import annotations

import sys
from typing import Tuple

import pytest
import torch
import triton

from sglang.kernels.ops.attention.dsv4 import (
    CompressorDecodePlan,
    CompressorPrefillPlan,
)
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.deepseek_v4.common import (
    make_paged_context,
    make_state_pool,
    run_compress_prefill,
    to_seq_extend,
)
from sglang.test.kernels.deepseek_v4.compress import CompressChecks

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

# c4 input row layout: | kv_overlap | kv | score_overlap | score |
HEAD_DIM = 512
RATIO = 4
WINDOW = 8  # = 2 * RATIO (overlap + current)
ATOL = 5e-3
RTOL = 5e-3


# -----------------------------------------------------------------------------
# fp64 ground truth (single compress event over a 8-token window).
# -----------------------------------------------------------------------------


def _gt_compress(
    kv_score_input_cpu: torch.Tensor,  # [num_q, head_dim*4]
    ape_cpu: torch.Tensor,  # [8, head_dim]
    P: int,
    head_dim: int,
) -> torch.Tensor:
    """fp64 reference for compress event at ragged position ``P``.

    Tokens at positions [P-7..P-4] contribute their *overlap* halves, tokens
    at [P-3..P] contribute their *fresh* halves. Bias[0..3] for overlap,
    bias[4..7] for fresh. When P < 7, the overlap is masked (kv=0, score=-inf)
    so the softmax sees only the 4 fresh tokens.
    """
    if P < 7:
        kv_ov = torch.zeros(4, head_dim, dtype=torch.float64)
        sc_ov = torch.full((4, head_dim), float("-inf"), dtype=torch.float64)
    else:
        kv_ov = kv_score_input_cpu[P - 7 : P - 3, :head_dim].double()
        sc_ov = kv_score_input_cpu[P - 7 : P - 3, 2 * head_dim : 3 * head_dim].double()
    kv_fr = kv_score_input_cpu[P - 3 : P + 1, head_dim : 2 * head_dim].double()
    sc_fr = kv_score_input_cpu[P - 3 : P + 1, 3 * head_dim :].double()
    kv = torch.cat([kv_ov, kv_fr], dim=0)
    sc = torch.cat([sc_ov, sc_fr], dim=0) + ape_cpu.double()
    return ((kv * sc.softmax(dim=0)).sum(dim=0)).float()


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------


def _make_inputs(
    num_q: int, head_dim: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    kv_score_input_cpu = torch.randn(
        num_q, head_dim * 4, generator=g, dtype=torch.float32
    )
    ape_cpu = torch.randn(WINDOW, head_dim, generator=g, dtype=torch.float32)
    return kv_score_input_cpu, ape_cpu


_CHECKS = CompressChecks(
    ratio=RATIO,
    head_dim=HEAD_DIM,
    make_inputs=_make_inputs,
    reference=_gt_compress,
    atol=ATOL,
    rtol=RTOL,
)


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("ring_size", [8, 16])
@pytest.mark.parametrize(
    ("gpu_inputs", "use_cuda_graph"),
    [(False, False), (True, False), (True, True)],
)
def test_unified_request_ring_plans_ignore_full_to_state(
    ring_size: int, gpu_inputs: bool, use_cuda_graph: bool
) -> None:
    """C4 plans must address state by request slot, not the full-cache map."""
    device = torch.device(get_device())
    req_pool_indices = torch.tensor([2, 5], dtype=torch.int64, device=device)
    req_to_token = torch.zeros((6, 16), dtype=torch.int32, device=device)
    full_to_state = torch.zeros(1, dtype=torch.int64, device=device)
    seq_lens = torch.tensor([8, 12], dtype=torch.int64)
    extend_lens = torch.tensor([4, 4], dtype=torch.int64)
    if gpu_inputs:
        seq_lens = seq_lens.to(device)
        extend_lens = extend_lens.to(device)

    prefill = CompressorPrefillPlan.generate(
        compress_ratio=RATIO,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        extend_lens=extend_lens,
        req_to_token=req_to_token,
        full_to_state=full_to_state,
        swa_page_size=256,
        ring_size=ring_size,
        num_q_tokens=8,
        use_cuda_graph=use_cuda_graph,
        use_req_ring=True,
    )
    plan_c = prefill.plan_c.view(torch.int32).reshape(-1, 4).cpu()
    plan_w = prefill.plan_w.view(torch.int32).reshape(-1, 2).cpu()

    valid_c = plan_c[plan_c[:, 2] >= 0]
    got_reads = {
        int(row[1].item()) & 0xFFFF: (int(row[2].item()), int(row[3].item()))
        for row in valid_c
    }
    expected_reads = {
        3: (
            (2 * ring_size + 3 % ring_size) // RATIO,
            (2 * ring_size + 7 % ring_size) // RATIO,
        ),
        7: (
            (5 * ring_size + 7 % ring_size) // RATIO,
            (5 * ring_size + 11 % ring_size) // RATIO,
        ),
    }
    assert got_reads == expected_reads

    valid_w = plan_w[plan_w[:, 1] >= 0]
    got_writes = {int(row[0].item()): int(row[1].item()) for row in valid_w}
    expected_writes = {
        **{j: 2 * ring_size + (4 + j) % ring_size for j in range(4)},
        **{4 + j: 5 * ring_size + (8 + j) % ring_size for j in range(4)},
    }
    assert got_writes == expected_writes
    assert {got_writes[j] for j in range(4)}.isdisjoint(
        {got_writes[j] for j in range(4, 8)}
    )

    decode = CompressorDecodePlan.generate(
        compress_ratio=RATIO,
        req_pool_indices=req_pool_indices,
        req_to_token=req_to_token,
        full_to_state=full_to_state,
        seq_lens=torch.tensor([8, 12], dtype=torch.int64, device=device),
        swa_page_size=256,
        ring_size=ring_size,
        use_req_ring=True,
    )
    got_decode = decode.plan_d.view(torch.int32).reshape(-1, 4).cpu()
    expected_decode = torch.tensor(
        [
            [8, 2 * ring_size + 7 % ring_size, *expected_reads[3]],
            [12, 5 * ring_size + 11 % ring_size, *expected_reads[7]],
        ],
        dtype=torch.int32,
    )
    assert torch.equal(got_decode, expected_decode)
    assert got_decode[0, 1] != got_decode[1, 1]


@pytest.mark.parametrize("mode", ["legacy", "paged"])
@pytest.mark.parametrize("seq_len", [4, 8, 32, 256, 1024])
def test_prefill_no_context(mode: str, seq_len: int) -> None:
    """Prefill once, no prefix. Every compress event must match fp64 GT."""
    kv_in_cpu, ape_cpu, out = _CHECKS.prefill(mode, [(seq_len, seq_len)], seed=seq_len)
    for plan_id, P in enumerate(range(RATIO - 1, seq_len, RATIO)):
        gt = _gt_compress(kv_in_cpu, ape_cpu, P=P, head_dim=HEAD_DIM)
        triton.testing.assert_close(
            out[plan_id].cpu(),
            gt,
            atol=ATOL,
            rtol=RTOL,
            err_msg=f"{plan_id=}, {P=} failed",
        )


@pytest.mark.parametrize("mode", ["legacy", "paged"])
@pytest.mark.parametrize("prefix_len", [4, 256])
def test_prefill_then_decode(mode: str, prefix_len: int) -> None:
    """Prefill once, then decode 4 more tokens through one compress boundary."""
    final_out, gt = _CHECKS.decode(mode, prefix_len)
    assert final_out is not None
    triton.testing.assert_close(final_out[0].cpu(), gt, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("mode", ["legacy", "paged"])
@pytest.mark.parametrize("prefix_len", [256, 512, 768])
@pytest.mark.parametrize("extend_len", [4, 32])
def test_prefill_then_extend(mode: str, prefix_len: int, extend_len: int) -> None:
    """Prefill once, then prefill an extend that crosses one or more compress events.

    The first prefill ends at a swa_page boundary (only relevant for paged),
    so the second prefill's overlap must be read out of the buffer. With
    extend_len > window_size the extend spans several compress events whose
    buffer_len decreases per event (window_size - min(j+1, window_size)), so
    every event is checked, not just the first.
    """
    _CHECKS.check_extend(mode, prefix_len, extend_len)


def test_paged_buffer_intermediate() -> None:
    """Paged-only: after a multi-page prefill, verify the trailing 4 tokens of
    every swa_page sit in the correct state-pool slots.

    These slots are what radix-cache resume reads when prefix-matching from a
    swa_page boundary, so they MUST match the original token data.
    """
    ctx = make_paged_context(
        bs=1,
        compress_ratio=RATIO,
        head_dim=HEAD_DIM,
        swa_page_size=256,
        ring_size=8,
        num_swa_pages_per_req=8,
    )
    seq_len = 1024  # 4 swa_pages
    seq_lens_cpu, extend_lens_cpu, num_q = to_seq_extend([(seq_len, seq_len)])
    kv_in_cpu, ape_cpu = _make_inputs(num_q, ctx.head_dim, seed=42)

    pool = make_state_pool(ctx.num_pages, RATIO, ctx.head_dim)
    run_compress_prefill(
        ctx,
        pool,
        kv_in_cpu.to(get_device()),
        ape_cpu.to(get_device()),
        seq_lens_cpu,
        extend_lens_cpu,
    )

    pool_cpu = pool.cpu()
    # For each swa_page boundary, the trailing `RATIO` tokens must have been
    # written. The state slot for token at position p is
    # `state_loc(0, p) = (p // swa_page_size) * ring_size + p % ring_size`.
    for swa_page_end in range(ctx.swa_page_size, seq_len + 1, ctx.swa_page_size):
        for offset in range(RATIO):
            p = swa_page_end - RATIO + offset
            sl = ctx.state_loc(0, p)
            page_idx = sl // RATIO
            slot_idx = sl % RATIO
            actual = pool_cpu[page_idx, slot_idx]
            # Token-row layout: the c4 prefill write copies the full
            # head_dim*4 row from kv_input verbatim into the state pool.
            expected = kv_in_cpu[p]
            triton.testing.assert_close(
                actual,
                expected,
                atol=ATOL,
                rtol=RTOL,
            )


@pytest.mark.parametrize("mode", ["legacy", "paged"])
def test_prefill_multibatch(mode: str) -> None:
    """Multi-batch prefill, both modes."""
    seq_extend = [(8, 8), (256, 256), (260, 260), (1023, 1023)]
    _CHECKS.check_multibatch(mode, seq_extend)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
