# SPDX-License-Identifier: Apache-2.0
"""Config-driven MoE warmup shape selection must cover every up/down Triton
specialization across 1..max_tokens and honor prompt-cap and QSA gating."""

from __future__ import annotations

import sys

import pytest

from sglang.srt.entrypoints.warmups.qwen4_moe import (
    _aligned_em,
    _batches,
    _resolve_token_caps,
    minimal_moe_warmup_lengths,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _cfg(bm: int, bn: int, group: int, warps: int, stages: int, *, tma: bool):
    return {
        "BLOCK_SIZE_M": bm,
        "BLOCK_SIZE_N": bn,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": group,
        "num_warps": warps,
        "num_stages": stages,
        "USE_TMA": tma,
    }


def _sample_tables():
    up = {
        1: _cfg(16, 64, 1, 4, 2, tma=False),
        64: _cfg(32, 128, 8, 4, 3, tma=False),
        512: _cfg(64, 128, 8, 8, 4, tma=True),
    }
    down = {
        1: _cfg(16, 64, 1, 4, 2, tma=True),
        64: _cfg(32, 128, 8, 4, 3, tma=True),
        512: _cfg(64, 128, 8, 8, 4, tma=True),
    }
    return up, down


def _variant_pair(up, down, m: int, *, pdl_threshold: int | None, tma_supported: bool):
    uc = up[min(up, key=lambda k: abs(k - m))]
    dc = down[min(down, key=lambda k: abs(k - m))]
    bm = uc["BLOCK_SIZE_M"]
    nv = m * 8
    em_div16 = (_aligned_em(m, 8, 256, bm) % 16) == 0
    nv_div16 = (nv % 16) == 0
    up_tma = tma_supported and uc["USE_TMA"]
    down_tma = tma_supported and dc["USE_TMA"]
    down_rows = nv + min(nv, 257) * (bm - 1) if down_tma else nv
    return (
        (
            "up",
            bm,
            uc["BLOCK_SIZE_N"],
            uc["GROUP_SIZE_M"],
            uc["num_stages"],
            up_tma,
            pdl_threshold is not None and m <= pdl_threshold,
            em_div16,
            nv_div16,
        ),
        (
            "down",
            bm,
            dc["BLOCK_SIZE_N"],
            dc["GROUP_SIZE_M"],
            dc["num_stages"],
            down_tma,
            pdl_threshold is not None and down_rows <= pdl_threshold,
            em_div16,
            nv_div16,
        ),
    )


def test_minimal_cover_hits_all_up_down_tma_pdl_and_em_variants():
    up, down = _sample_tables()
    lengths = minimal_moe_warmup_lengths(
        up,
        down,
        num_experts=256,
        top_k=8,
        max_tokens=1024,
        pdl_threshold=512,
        tma_supported=True,
    )
    # Down TMA crosses PDL 512 at M=4->5; EM % 16 flips at M=33 (nv=264 >= 257).
    assert {5, 33, 513}.issubset(lengths)

    covered = {
        k
        for m in lengths
        for k in _variant_pair(up, down, m, pdl_threshold=512, tma_supported=True)
    }
    for m in range(1, 1025):
        u_key, d_key = _variant_pair(up, down, m, pdl_threshold=512, tma_supported=True)
        assert u_key in covered and d_key in covered, f"missed variant at M={m}"


def test_non_pdl_and_non_tma_cover_omits_pdl_boundaries():
    up, down = _sample_tables()
    lengths = minimal_moe_warmup_lengths(
        up,
        down,
        num_experts=256,
        top_k=8,
        max_tokens=1024,
        pdl_threshold=None,
        tma_supported=False,
    )
    assert lengths and 5 not in lengths and 513 not in lengths


def test_batches_and_caps_honor_context_limit_and_qsa_gate():
    assert _resolve_token_caps(context_len=128, chunked_prefill_size=8192) == (126, 126)
    assert _resolve_token_caps(context_len=4096, chunked_prefill_size=2048) == (
        2048,
        4094,
    )
    assert _batches([1, 64, 512], max_tokens=128, include_qsa_ragged=False) == [
        ((1,), 1),
        ((64,), 1),
    ]
    qsa_capped = _batches([1, 64], max_tokens=128, include_qsa_ragged=True)
    assert all(max(batch) <= 128 for batch, _ in qsa_capped)
    assert any(len(batch) == 5 for batch, _ in qsa_capped)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
