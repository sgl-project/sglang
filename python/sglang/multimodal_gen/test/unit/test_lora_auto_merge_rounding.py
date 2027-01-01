"""merge_mode "auto" keeps a LoRA unmerged when merging would round its update away.

Distilled adapters (MiniMax-H3 Turbo) carry updates below a BF16 ulp of the base
weights, so a merge into BF16 drops most of them. These check the estimate against
an actual merge on CPU, and the decision the pipeline takes from it.
"""

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp
from torch import nn

from sglang.multimodal_gen.runtime.distributed import group_coordinator, parallel_state
from sglang.multimodal_gen.runtime.layers.lora.linear import LinearWithLoRA
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
    AUTO_MERGE_MAX_ROUNDING_LOSS,
    LoRAPipeline,
    merge_rounding_loss,
)
from sglang.multimodal_gen.runtime.platforms.cpu import CpuPlatform


def _layer(base: torch.Tensor, a: torch.Tensor, b: torch.Tensor, strength: float):
    linear = nn.Linear(base.shape[1], base.shape[0], bias=False, dtype=base.dtype)
    with torch.no_grad():
        linear.weight.copy_(base)
    layer = LinearWithLoRA(linear, lora_rank=a.shape[0], lora_alpha=a.shape[0])
    layer.set_lora_weights(
        a, b, strength=strength, clear_existing=True, merge_weights=False
    )
    return layer


def _inputs(update_scale: float, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(96, 64, generator=g).to(torch.bfloat16)
    a = torch.randn(8, 64, generator=g)
    b = update_scale * torch.randn(96, 8, generator=g)
    return base, a, b


def test_estimate_matches_the_rounding_of_an_actual_merge() -> None:
    base, a, b = _inputs(1e-3)
    layer = _layer(base, a, b, strength=0.5)
    lost_sq, delta_sq = layer.merge_rounding_norms(max_rows=10**6)
    exact = base.float() + 0.5 * (b @ a)
    layer.merge_lora_weights()
    merged = layer.base_layer.weight.detach().float()
    torch.testing.assert_close(
        torch.tensor(lost_sq), (merged - exact).square().sum(), rtol=1e-3, atol=0
    )
    torch.testing.assert_close(
        torch.tensor(delta_sq), (0.5 * (b @ a)).square().sum(), rtol=1e-4, atol=0
    )


def test_update_below_a_bf16_ulp_is_mostly_rounded_away() -> None:
    base, a, b = _inputs(1e-5)
    loss = merge_rounding_loss({"l": _layer(base, a, b, strength=1.0)})
    assert loss is not None and loss > 0.9


def test_update_above_a_bf16_ulp_survives() -> None:
    base, a, b = _inputs(0.1)
    loss = merge_rounding_loss({"l": _layer(base, a, b, strength=1.0)})
    assert loss is not None and loss < 0.05


def test_fp32_base_has_nothing_to_round() -> None:
    base, a, b = _inputs(1e-5)
    layer = _layer(base.float(), a, b, strength=1.0)
    assert layer.merge_rounding_norms() is None
    assert merge_rounding_loss({"l": layer}) is None


def test_auto_decision_measures_once_and_follows_the_threshold() -> None:
    calls = []
    norms = {"lossy": (0.81, 1.0), "fine": (1e-4, 1.0)}

    def run(kind: str) -> bool:
        layers = {"l": SimpleNamespace(merge_rounding_norms=lambda: norms[kind])}
        stub = SimpleNamespace(
            auto_merge_rounding_loss={},
            loaded_adapter_alphas={},
            _apply_lora_to_layers=lambda *args, **kwargs: calls.append(kwargs),
        )
        first = LoRAPipeline._auto_merge_rounds_away(
            stub, "transformer", layers, ["a"], [kind], 0, [1.0]
        )
        second = LoRAPipeline._auto_merge_rounds_away(
            stub, "transformer", layers, ["a"], [kind], 0, [1.0]
        )
        assert first == second
        return first

    assert run("lossy") is True  # 90% of the update's norm lost
    assert run("fine") is False
    # measured once per configuration, attached unmerged to measure
    assert len(calls) == 2 and all(c["merge_weights"] is False for c in calls)
    assert AUTO_MERGE_MAX_ROUNDING_LOSS == 0.5


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("norms", [(0.81, 1.0), (1e-4, 1.0), None])
def test_auto_decision_logs_only_new_lossy_configurations(rank, norms, caplog):
    layers = {"l": SimpleNamespace(merge_rounding_norms=lambda: norms)}
    stub = SimpleNamespace(
        auto_merge_rounding_loss={},
        loaded_adapter_alphas={},
        _apply_lora_to_layers=lambda *args, **kwargs: None,
    )
    with caplog.at_level(logging.INFO):
        for strength in (1.0, 1.0, 0.5, 1.0, 0.5):
            LoRAPipeline._auto_merge_rounds_away(
                stub, "transformer", layers, ["a"], ["adapter"], rank, [strength]
            )

    messages = [r.message for r in caplog.records if "stays unmerged" in r.message]
    expected = 2 if rank == 0 and norms == (0.81, 1.0) else 0
    assert len(messages) == expected


def test_a_chain_of_adapters_is_measured_together() -> None:
    """auto measures every adapter attached to a layer, so a chain of updates
    below a BF16 ulp (Turbo plus a light style LoRA) stays unmerged."""
    base, a, b = _inputs(1e-5)
    layer = _layer(base, a, b, strength=1.0)
    _, a2, b2 = _inputs(1e-5, seed=1)
    layer.set_lora_weights(a2, b2, strength=0.7, merge_weights=False)
    assert len(layer.lora_weights_list) == 2
    lost_sq, delta_sq = layer.merge_rounding_norms(max_rows=10**6)
    exact = base.float() + b @ a + 0.7 * (b2 @ a2)
    torch.testing.assert_close(
        torch.tensor(delta_sq), (exact - base.float()).square().sum(), rtol=1e-4, atol=0
    )
    assert merge_rounding_loss({"l": layer}) > AUTO_MERGE_MAX_ROUNDING_LOSS

    calls = []
    stub = SimpleNamespace(
        auto_merge_rounding_loss={},
        loaded_adapter_alphas={},
        _apply_lora_to_layers=lambda *args, **kwargs: calls.append(args),
    )
    assert LoRAPipeline._auto_merge_rounds_away(
        stub, "transformer", {"l": layer}, ["turbo", "style"], ["t", "s"], 0, [1.0, 0.7]
    )
    assert calls and calls[0][1] == ["turbo", "style"]


def _auto_merge_tp_agreement_worker(rank, init_method, rank_norms, expected_unmerged):
    from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
    from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
        Magi2ModalityLinear,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_denoising import (
        Magi2BaseDenoisingStage,
    )

    with patch.object(group_coordinator, "current_platform", CpuPlatform()):
        parallel_state.init_distributed_environment(
            world_size=2,
            rank=rank,
            local_rank=rank,
            distributed_init_method=init_method,
            backend="gloo",
            timeout=30,
        )
    try:
        local_norms = rank_norms[rank]
        layer = wrap_with_lora_layer(
            Magi2ModalityLinear(16, 16, num_modality=1), lora_rank=2, lora_alpha=2
        )
        layer.merge_rounding_norms = lambda max_rows=1024: local_norms
        a = torch.ones((2, 16), dtype=torch.bfloat16) * 0.1
        b = torch.ones((16, 2), dtype=torch.bfloat16) * 0.1

        stub = SimpleNamespace(
            auto_merge_rounding_loss={},
            loaded_adapter_alphas={},
            _apply_lora_to_layers=lambda layers, *args, merge_weights=True, **kw: (
                layers["qkv"].set_lora_weights(
                    a, b, clear_existing=True, merge_weights=merge_weights
                )
            ),
        )
        rounds_away = LoRAPipeline._auto_merge_rounds_away(
            stub, "transformer", {"qkv": layer}, ["a"], ["/a"], rank, [1.0]
        )
        assert rounds_away is expected_unmerged
        layer.set_lora_weights(a, b, clear_existing=True, merge_weights=not rounds_away)
        can_bcg = Magi2BaseDenoisingStage._can_use_bcg(
            layer,
            step_plan=object(),
            enable_breakable_cuda_graph=True,
            rollout=False,
            quality="lossless",
            cache_dit_enabled=False,
            device=torch.device("cpu"),
        )
        assert can_bcg is (not expected_unmerged)
    finally:
        parallel_state.destroy_distributed_environment()


@pytest.mark.parametrize(
    ("rank_norms", "expected_unmerged"),
    [
        # Rank 0 alone is 20% (<=50%), rank 1 alone is 80% (>50%); global is ~58.3% -> both stay dynamic.
        ([(0.04, 1.0), (0.64, 1.0)], True),
        # Rank 0 alone is 10% (<=50%), rank 1 alone is 60% (>50%); global is ~43.0% -> both merge.
        ([(0.01, 1.0), (0.36, 1.0)], False),
    ],
)
def test_auto_merge_rounding_agrees_across_tp_ranks(
    tmp_path, rank_norms, expected_unmerged
) -> None:
    """TP ranks with asymmetric shard rounding must agree on merge vs dynamic so BCG does not diverge."""
    mp.spawn(
        _auto_merge_tp_agreement_worker,
        args=(
            f"file://{tmp_path / 'rendezvous'}",
            rank_norms,
            expected_unmerged,
        ),
        nprocs=2,
        join=True,
    )
