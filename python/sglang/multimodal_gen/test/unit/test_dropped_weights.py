# SPDX-License-Identifier: Apache-2.0
"""Release with ``drop_weights``: the DiT's parameters are freed, not copied to the host.

release(drop)  --> parameters hold no storage anywhere; buffers and other modules move to the host
resume         --> same shape, dtype, device and memory layout; values undefined
updates        --> generation stays refused until every dropped parameter was written, a fused one in all its parts
release()      --> as before: every module comes back with its values
"""

from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.linear import MergedReplicatedLinear
from sglang.multimodal_gen.runtime.managers.memory_managers.memory_occupation_controller import (
    MemoryOccupationController,
)
from sglang.multimodal_gen.runtime.post_training.weights_updater import WeightsUpdater

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="moves modules between the GPU and the host"
)


class Dit(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(64, 32)
        self.conv = torch.nn.Conv2d(4, 8, 3).to(memory_format=torch.channels_last)
        self.register_buffer("bias_table", torch.arange(16.0))


@pytest.fixture
def pipeline():
    with torch.inference_mode():
        modules = {"transformer": Dit().cuda(), "vae": torch.nn.Linear(8, 8).cuda()}
    return SimpleNamespace(modules=modules, get_module=modules.get)


def values(module):
    return {name: tensor.clone() for name, tensor in module.state_dict().items()}


def update(pipeline, tensors):
    return WeightsUpdater(pipeline).update_weights_from_tensor(
        named_tensors=list(tensors.items()), target_modules=["transformer"]
    )


def test_dropped_parameters_come_back_through_updates(pipeline):
    dit, vae = pipeline.modules["transformer"], pipeline.modules["vae"]
    before, vae_before = values(dit), values(vae)
    strides = {name: p.stride() for name, p in dit.named_parameters()}
    controller = MemoryOccupationController(pipeline, 0, False)

    assert controller.release_memory_occupation(["transformer"])["success"]
    assert all(p.numel() == 0 for p in dit.parameters())
    assert dit.bias_table.device.type == vae.weight.device.type == "cpu"

    assert controller.resume_memory_occupation()["success"]
    assert {name: p.stride() for name, p in dit.named_parameters()} == strides
    assert all(p.is_cuda and p.dtype == torch.float32 for p in dit.parameters())
    assert torch.equal(dit.bias_table, before["bias_table"])
    assert all(torch.equal(v, vae_before[k]) for k, v in vae.state_dict().items())

    names = [name for name, _ in dit.named_parameters()]
    assert controller.unwritten_weights() == sorted(f"transformer.{n}" for n in names)
    success, message = update(pipeline, {n: before[n] for n in names[:-1]})
    assert success, message
    assert controller.unwritten_weights() == [f"transformer.{names[-1]}"]
    # A failed update may have left any of its parameters unwritten.
    assert not update(pipeline, {names[-1]: before[names[-1]].flatten()[1:]})[0]
    assert controller.unwritten_weights() == [f"transformer.{names[-1]}"]
    assert update(pipeline, {names[-1]: before[names[-1]]})[0]
    assert controller.unwritten_weights() == []
    assert all(torch.equal(v, before[k]) for k, v in dit.state_dict().items())


class FusedDit(torch.nn.Module):
    """Updates send to_q, to_k and to_v; the module holds them as one parameter."""

    param_names_mapping = {
        rf"^to_{part}\.weight$": ("to_qkv.weight", index, 3)
        for index, part in enumerate("qkv")
    }

    def __init__(self):
        super().__init__()
        self.to_qkv = MergedReplicatedLinear(8, [8, 8, 8], bias=False)


def test_a_fused_parameter_needs_all_its_parts():
    with torch.inference_mode():
        dit = FusedDit().cuda()
    modules = {"transformer": dit}
    pipeline = SimpleNamespace(modules=modules, get_module=modules.get)
    controller = MemoryOccupationController(pipeline, 0, False)
    q, k, v = (torch.full((8, 8), float(i), device="cuda") for i in range(3))
    unwritten = ["transformer.to_qkv.weight"]

    for _ in range(2):  # the parts of one sleep do not count for the next
        controller.release_memory_occupation(["transformer"])
        controller.resume_memory_occupation()
        for _ in range(3):  # one part sent three times is still one part
            assert update(pipeline, {"to_q.weight": q})[0]
            assert controller.unwritten_weights() == unwritten
        # k is copied before v fails, but a failed update counts for nothing.
        assert not update(pipeline, {"to_k.weight": k, "to_v.weight": v[:, 1:]})[0]
        assert update(pipeline, {"to_v.weight": v})[0]
        assert controller.unwritten_weights() == unwritten
        assert update(pipeline, {"to_k.weight": k})[0]
        assert controller.unwritten_weights() == []
        assert torch.equal(dit.to_qkv.weight, torch.cat([q, k, v]))


def test_a_plain_release_keeps_the_values(pipeline):
    dit = pipeline.modules["transformer"]
    before = values(dit)
    controller = MemoryOccupationController(pipeline, 0, False)
    controller.release_memory_occupation()
    assert dit.proj.weight.shape == (32, 64) and not dit.proj.weight.is_cuda
    controller.resume_memory_occupation()
    assert controller.unwritten_weights() == []
    assert all(torch.equal(v, before[k]) for k, v in dit.state_dict().items())


def test_an_unknown_module_is_refused_before_anything_is_freed(pipeline):
    controller = MemoryOccupationController(pipeline, 0, False)
    with pytest.raises(ValueError, match="unknown modules"):
        controller.release_memory_occupation(["transformer", "dit"])
    assert not controller.is_sleeping()
    assert all(p.numel() for p in pipeline.modules["transformer"].parameters())
