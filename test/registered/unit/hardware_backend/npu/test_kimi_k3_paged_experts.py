"""Exercise the target-only Kimi K3 EP checkpoint path without an NPU."""

import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from sglang.srt import runtime_context
from sglang.srt.eplb import expert_location
from sglang.srt.hardware_backend.npu import utils as npu_utils
from sglang.srt.hardware_backend.npu.moe.paged_experts import configure_paged_deepep
from sglang.srt.hardware_backend.npu.moe.paged_loader import local_expert_filter
from sglang.srt.model_loader import loader
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def expert_key(layer, expert):
    return f"language_model.model.layers.{layer}.block_sparse_moe.experts.{expert}.w1.weight"


@pytest.mark.parametrize("size", [16, 32])
def test_k3_static_ownership(size):
    # A reordered EP map can give the same logical expert a different rank
    # on every layer. The shared expert must still be read by every rank.
    count = 896
    mapping = torch.stack([torch.arange(count), torch.arange(count).flip(0)])
    for rank in range(size):
        keep = local_expert_filter(count, size, rank, mapping)
        assert keep(
            "language_model.model.layers.0.block_sparse_moe.shared_experts.w1.weight"
        )
        for layer in range(2):
            owned = {i for i in range(count) if keep(expert_key(layer, i))}
            assert owned == set(mapping[layer].chunk(size)[rank].tolist())


@pytest.mark.parametrize("paged,draft", [(True, False), (False, False), (True, True)])
def test_target_only_shard_loading(tmp_path, monkeypatch, paged, draft):
    weights = {expert_key(0, i): torch.tensor([i]) for i in range(4)}
    weights["model.norm.weight"] = torch.tensor([42])
    path = tmp_path / "shard.safetensors"
    save_file(weights, path)
    monkeypatch.setattr(loader, "_is_npu", True)
    monkeypatch.setattr(loader, "_checkpoint_files", {})
    monkeypatch.setattr(
        loader,
        "get_exec",
        lambda: SimpleNamespace(moe=SimpleNamespace(enable_paged_experts=paged)),
    )
    monkeypatch.setattr(
        loader,
        "get_model",
        lambda: SimpleNamespace(
            weight_loader_disable_mmap=False,
            weight_loader_prefetch_checkpoints=False,
            weight_loader_prefetch_num_threads=1,
            weight_loader_drop_cache_after_load=False,
        ),
    )
    monkeypatch.setattr(
        runtime_context,
        "get_parallel",
        lambda: SimpleNamespace(moe_ep_size=2, moe_ep_rank=1),
    )
    monkeypatch.setattr(
        expert_location, "get_global_expert_location_metadata", lambda: None
    )
    config = SimpleNamespace(
        is_draft_model=draft,
        hf_config=SimpleNamespace(architectures=["KimiK3ForConditionalGeneration"]),
        hf_text_config=SimpleNamespace(num_experts=4),
    )
    model_loader = loader.DefaultModelLoader(
        SimpleNamespace(
            model_loader_extra_config={"enable_multithread_load": False},
            load_format=loader.LoadFormat.SAFETENSORS,
            draft_model_idx=None,
        )
    )
    source = model_loader.Source(str(tmp_path), None, model_config=config)
    resolved = model_loader.ResolvedSource(source, str(tmp_path), (str(path),), True)
    result = dict(model_loader._get_weights_iterator(source, resolved_source=resolved))
    expected = set(weights)
    if paged and not draft:
        expected -= {expert_key(0, 0), expert_key(0, 1)}
    assert set(result) == expected
    for key, tensor in result.items():
        torch.testing.assert_close(tensor, weights[key])


def test_paged_deepep_strategy(monkeypatch):
    # B062 shares one algorithm selector between dispatch and combine.
    strategy = SimpleNamespace(get_name=lambda: "ops", comm_alg="hierarchy")
    buffer = SimpleNamespace(low_latency_strategy=strategy)
    monkeypatch.setattr(npu_utils, "is_npu_arch22", lambda: False)
    configure_paged_deepep(buffer)
    assert strategy.comm_alg == "hierarchy"
    monkeypatch.setattr(npu_utils, "is_npu_arch22", lambda: True)
    configure_paged_deepep(buffer)
    assert strategy.comm_alg == ""
    with pytest.raises(ValueError, match="DEEP_USE_MODE=ops"):
        configure_paged_deepep(SimpleNamespace())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
