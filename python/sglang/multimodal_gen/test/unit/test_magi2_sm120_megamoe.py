# SPDX-License-Identifier: Apache-2.0
"""Unit and end-to-end tests for SM120 FlashInfer MegaMoE integration on MAGI-2 Base."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.common.platform import is_cuda_cap
from sglang.multimodal_gen.configs.models.dits.magi2 import Magi2BaseArchConfig
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows,
    set_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits import magi2_base as base_mod
from sglang.multimodal_gen.runtime.models.dits import magi2_moe as moe_mod
from sglang.multimodal_gen.runtime.models.dits.magi2_base import (
    resolve_magi2_base_tier,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_moe import Magi2MultiHeadMoE


def _has_sm120_flashinfer_megamoe() -> bool:
    if not torch.cuda.is_available() or torch.version.hip or not is_cuda_cap(12, 0):
        return False
    return (
        moe_mod._fi_megamoe is not None
        and "sm120_bf16_l2" in moe_mod._fi_megamoe.api.BACKENDS
    )


def _req(quality: str) -> SimpleNamespace:
    return SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))


def _make_ep8_base_moe(device: torch.device) -> Magi2MultiHeadMoE:
    torch.manual_seed(0)
    moe = (
        Magi2MultiHeadMoE(
            num_heads=2,
            num_experts=256,
            hidden_size=1024,
            intermediate_size=2048,
            top_k=8,
            route_scale=5.16,
            ep_group=None,
            fp32_combine=True,
        )
        .to(device=device)
        .eval()
    )
    moe.experts.bfloat16()
    with torch.no_grad():
        moe.router.gate.data.normal_(0.0, 0.08)
        moe.router.expert_bias.data.normal_(0.0, 0.02)
        moe.experts.w13_weight.data.normal_(0.0, 0.03)
        moe.experts.w2.data.normal_(0.0, 0.03)
    return moe


@pytest.mark.parametrize(
    "tier_name,expected_fmt",
    [
        ("sm120_megamoe_bf16", "sm120_megamoe_bf16"),
        ("sm120_megamoe_fp8", "sm120_megamoe_fp8"),
        ("sm120_megamoe_nvfp4", "sm120_megamoe_nvfp4"),
    ],
)
def test_sm120_megamoe_tier_resolution(tier_name: str, expected_fmt: str):
    tier = resolve_magi2_base_tier(tier_name)
    assert tier is not None
    assert tier.name == tier_name
    assert tier.expert_fmt == expected_fmt


@pytest.mark.skipif(
    not _has_sm120_flashinfer_megamoe(),
    reason="Requires NVIDIA SM120 GPU with FlashInfer SM120 MegaMoE backends",
)
@pytest.mark.parametrize(
    "precision,expected_backend,min_cos",
    [
        ("bf16", "sm120_bf16_l2", 0.9999),
        ("fp8", "sm120_fp8", 0.998),
        ("nvfp4", "sm120_nvfp4", 0.98),
    ],
)
def test_sm120_megamoe_single_layer_parity_and_quality_gate(
    monkeypatch, precision: str, expected_backend: str, min_cos: float
):
    device = torch.device("cuda")
    moe = _make_ep8_base_moe(device)
    x = torch.randn((1024, 2, 512), dtype=torch.bfloat16, device=device) * 0.25

    with torch.inference_mode(), set_forward_context(0, None, _req("exact")):
        ref = moe._run_local_experts(x)

    moe.quantize_experts_sm120_megamoe(precision=precision, release_bf16=False)
    assert moe._sm120_megamoe_weights is not None
    assert moe._sm120_megamoe_weights.backend == expected_backend

    calls = {"fi": 0}
    orig_fi = moe_mod._fi_megamoe.multi_head_latent_moe

    def _spy(*args, **kwargs):
        calls["fi"] += 1
        return orig_fi(*args, **kwargs)

    monkeypatch.setattr(moe_mod._fi_megamoe, "multi_head_latent_moe", _spy)

    # Exact requests stay bit-exact on BF16 reference when BF16 weights are retained.
    with torch.inference_mode(), set_forward_context(0, None, _req("exact")):
        assert not request_allows("high")
        out_exact = moe._run_local_experts(x)
    assert calls["fi"] == 0
    assert torch.equal(out_exact, ref)

    # High requests dispatch through FlashInfer SM120 MegaMoE.
    with torch.inference_mode(), set_forward_context(0, None, _req("high")):
        assert request_allows("high")
        out_high = moe._run_local_experts(x)
    assert calls["fi"] == 1
    assert torch.isfinite(out_high).all()
    cos = F.cosine_similarity(
        ref.float().reshape(-1), out_high.float().reshape(-1), dim=0
    ).item()
    assert cos > min_cos, f"precision={precision} cos={cos:.6f} < {min_cos}"

    # After releasing BF16 weights, exact requests fail explicitly instead of silently falling back.
    moe.quantize_experts_sm120_megamoe(precision=precision, release_bf16=True)
    with (
        pytest.raises(ValueError, match="quality='high'"),
        torch.inference_mode(),
        set_forward_context(0, None, _req("exact")),
    ):
        moe._run_local_experts(x)


@pytest.mark.skipif(
    not _has_sm120_flashinfer_megamoe(),
    reason="Requires NVIDIA SM120 GPU with FlashInfer SM120 MegaMoE backends",
)
@pytest.mark.parametrize(
    "precision,expected_backend,min_cos",
    [
        ("bf16", "sm120_bf16_l2", 0.999),
        ("fp8", "sm120_fp8", 0.998),
        ("nvfp4", "sm120_nvfp4", 0.995),
    ],
)
def test_sm120_megamoe_end_to_end_moe_block_stack(
    monkeypatch, precision: str, expected_backend: str, min_cos: float
):
    """End-to-end multi-block residual stack through real Magi2Base._MoE."""
    device = torch.device("cuda")
    torch.manual_seed(42)
    monkeypatch.setattr(base_mod, "_tp_group", lambda: None)

    cfg = Magi2BaseArchConfig(
        hidden_size=1024,
        split_merge_intermediate_size=1024,
        moe_num_heads=2,
        moe_num_experts=256,
        moe_top_k=8,
        moe_route_scale=5.16,
        moe_expert_intermediate_size=2048,
        moe_shared_expert_intermediate_size=2048,
        moe_modality_expert_intermediate_size=2048,
    )
    blocks = torch.nn.ModuleList(
        [base_mod._MoE(cfg, group=None).to(device=device).eval() for _ in range(4)]
    )
    with torch.no_grad():
        for blk in blocks:
            blk.pre_norm.weight.data.normal_(1.0, 0.05)
            for name, p in blk.named_parameters():
                if "pre_norm" in name or "router" in name:
                    continue
                p.data = p.data.to(dtype=torch.bfloat16)
                p.data.normal_(0.0, 0.025)
            blk.moe_mlp.router.gate.data.normal_(0.0, 0.08)
            blk.moe_mlp.router.expert_bias.data.normal_(0.0, 0.02)

    x0 = torch.randn((1024, 1024), dtype=torch.bfloat16, device=device) * 0.5
    ids = torch.cat(
        [
            torch.zeros(896, dtype=torch.long, device=device),
            torch.ones(64, dtype=torch.long, device=device),
            torch.full((64,), 2, dtype=torch.long, device=device),
        ]
    )

    with torch.inference_mode(), set_forward_context(0, None, _req("exact")):
        ref = x0.clone()
        for blk in blocks:
            ref = ref + 0.1 * blk(ref, ids)

    for blk in blocks:
        blk.moe_mlp.quantize_experts_sm120_megamoe(
            precision=precision, release_bf16=True
        )
        assert blk.moe_mlp._sm120_megamoe_weights.backend == expected_backend

    with torch.inference_mode(), set_forward_context(0, None, _req("high")):
        cand = x0.clone()
        for blk in blocks:
            cand = cand + 0.1 * blk(cand, ids)

    assert torch.isfinite(cand).all()
    cos = F.cosine_similarity(
        ref.float().reshape(-1), cand.float().reshape(-1), dim=0
    ).item()
    assert cos > min_cos, f"4-block E2E precision={precision} cos={cos:.6f} < {min_cos}"
