import gc

import pytest
import torch

from sglang.multimodal_gen.runtime.managers.memory_managers.budget import (
    host as host_memory_budget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
    pinned_host_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
    ResidencyState,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
    LayerwiseOffloadManager,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
    ComponentOffloadStrategy,
)

requires_xpu = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()), reason="requires XPU"
)


def test_pinned_host_bytes_matches_the_xpu_pool_rounding(monkeypatch):
    sizes = (0, 1, 76, 128, 129, 3 << 30)
    monkeypatch.setattr(host_memory_budget.current_platform, "is_xpu", lambda: True)
    assert [pinned_host_bytes(n) for n in sizes] == [0, 1, 128, 128, 256, 4 << 30]
    monkeypatch.setattr(host_memory_budget.current_platform, "is_xpu", lambda: False)
    assert [pinned_host_bytes(n) for n in sizes] == list(sizes)


@requires_xpu
def test_xpu_layer_store_books_and_returns_the_pool_size():
    budget = HostPinBudget(
        available_bytes=host_memory_budget.MIN_HOST_RESERVE_BYTES + 128
    )
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Linear(3, 3)])
    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=1,
        enabled=True,
        pin_cpu_memory=True,
        pin_budget=budget,
    )
    assert manager._layer_hosting[0] == "pinned"
    assert budget.committed_bytes == 128
    assert manager.layer_host_store_bytes() == {0: 76}
    assert manager.layer_pin_cost_bytes() == {0: 128}
    assert manager.pinned_host_weight_bytes() == budget.committed_bytes
    manager.remove_forward_hooks()
    manager.load_all_layers()
    torch.xpu.synchronize()
    manager.enabled = False
    manager.release_host_stores()
    del manager, model
    gc.collect()
    assert budget.committed_bytes == 0


@requires_xpu
def test_xpu_layer_that_misses_the_pool_size_is_not_pinned():
    budget = HostPinBudget(
        available_bytes=host_memory_budget.MIN_HOST_RESERVE_BYTES + 100
    )
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Linear(3, 3)])
    manager = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=1,
        enabled=True,
        pin_cpu_memory=True,
        pin_budget=budget,
    )
    assert manager._layer_hosting[0] == "pageable"
    assert budget.committed_bytes == 0
    manager.remove_forward_hooks()


@requires_xpu
def test_xpu_component_offload_returns_weights_to_pageable_memory():
    module = torch.nn.Linear(256, 256).to("xpu")
    expected = module.weight.detach().cpu()
    ComponentOffloadStrategy().finish_use(
        module, ComponentUse("encode", "text_encoder"), ResidencyState()
    )
    assert all(
        p.device.type == "cpu" and not p.is_pinned() for p in module.parameters()
    )
    torch.testing.assert_close(module.weight.detach(), expected, rtol=0, atol=0)
