"""Minimal SM100 PR smoke for CuteDslNvFp4W4A16Provider (full matrix is nightly)."""

from __future__ import annotations

import pytest
import torch

from sglang.srt.lora.moe.base_gemm_provider import select_provider_cls
from sglang.srt.lora.moe.quant_info import MoeLoraNvFp4A16QuantInfo
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.moe_lora import rel_l2
from sglang.test.quant_ref_utils import quantize_nvfp4_static_ref

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

_E = 4
_H = 512
_I = 256
_TOPK = 2
_STAGE_TOL = 3e-3


def _skip_unless_sm100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the W4A16 CuTe DSL grouped GEMM needs SM100")


def _rand(gen: torch.Generator, *shape: int, scale: float = 0.05) -> torch.Tensor:
    return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16).cuda()


def test_w4a16_provider_stage_smoke():
    _skip_unless_sm100()
    gen = torch.Generator(device="cpu").manual_seed(19)
    w13 = _rand(gen, _E, 2 * _I, _H)
    w2 = _rand(gen, _E, _H, _I)
    gs13 = (w13.float().abs().amax(dim=(1, 2)) / (448.0 * 6.0)).clamp(min=1e-12)
    gs2 = (w2.float().abs().amax(dim=(1, 2)) / (448.0 * 6.0)).clamp(min=1e-12)
    q13, s13, w13_eff = quantize_nvfp4_static_ref(w13, gs13)
    q2, s2, w2_eff = quantize_nvfp4_static_ref(w2, gs2)

    quant_info = MoeLoraNvFp4A16QuantInfo(
        w13_weight=q13,
        w13_scale=s13,
        w2_weight=q2,
        w2_scale=s2,
        elements_per_byte=2,
        num_local_experts=_E,
        num_experts=_E,
        intermediate_size=_I,
        hidden_size=_H,
        w13_global_scale=gs13,
        w2_global_scale=gs2,
        top_k=_TOPK,
    )
    with get_context().override_server_args():
        provider = select_provider_cls("route_major", "nvfp4", "cutedsl_w4a16")(
            quant_info
        )

    # One 1-CTA decode size (3 tokens -> 16-row tile) and one 2-CTA prefill size (120 -> 128-row).
    for tokens in (3, 120):
        hidden = _rand(gen, tokens, _H, scale=0.5)
        ids = torch.stack(
            [torch.randperm(_E, generator=gen)[:_TOPK] for _ in range(tokens)]
        ).to(torch.int32)
        ids[0, 1] = -1  # dropped pair (e.g. remote EP expert)
        topk_ids = ids.cuda()

        state = provider.prepare(hidden, topk_ids, _TOPK)
        flat_ids = topk_ids.flatten()
        live = torch.nonzero(flat_ids >= 0, as_tuple=True)[0]
        rows = state.pair_to_row[live].long()
        assert torch.equal(state.pair_to_row < 0, flat_ids < 0)
        experts, pair_tokens = flat_ids[live].long(), (live // _TOPK).long()
        padding = torch.ones(state.rows, dtype=torch.bool, device="cuda")
        padding[rows] = False
        row_tile = state.tactic[0][1]
        # FlashInfer 0.7.8 (flashinfer#10108) writes live-tile padding with
        # whole-tile TMA stores for N >= 64; N < 64 still uses predicated stores.
        untouched = (
            padding
            if row_tile < 64
            else torch.arange(state.rows, device="cuda")
            >= int(state.num_tiles.item()) * row_tile
        )
        assert untouched.any()

        gateup = torch.full(
            provider.gateup_out_shape(state), float("nan"), dtype=torch.bfloat16
        ).cuda()
        provider.gateup(state, gateup)
        gateup_ref = torch.einsum(
            "ph,pnh->pn", hidden[pair_tokens].float(), w13_eff[experts]
        )
        assert rel_l2(gateup[rows].float(), gateup_ref) < _STAGE_TOL, tokens
        assert torch.isnan(gateup[untouched].float()).all()

        act = _rand(gen, *provider.act_out_shape(state), scale=0.3)
        act[padding] = float("nan")
        # Distinct finite sentinel so an erroneous write of act[padding] (NaN) fails.
        down = torch.full(
            provider.down_out_shape(state), 123.0, dtype=torch.bfloat16
        ).cuda()
        provider.down(state, act, down)
        down_ref = torch.einsum("pi,phi->ph", act[rows].float(), w2_eff[experts])
        assert rel_l2(down[rows].float(), down_ref) < _STAGE_TOL, tokens
        assert (down[untouched] == 123.0).all()
        assert torch.isfinite(down[rows].float()).all()

    empty = provider.prepare(hidden[:0], topk_ids[:0], _TOPK)
    provider.gateup(empty, gateup[:0])
    provider.down(empty, act[:0], down[:0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
