"""Every CUDA-graph replay in this folder starts from poisoned LoRA stage slabs."""

import weakref

import pytest
import torch

from sglang.srt.lora.workspace import LoraWorkspace


@pytest.fixture(autouse=True)
def poisoned_stage_slabs(monkeypatch):
    """Stage buffers share bytes across stages, layers and graphs, so a replay must
    write every byte it reads. 0xFF bytes are NaN as BF16, FP32 and FP8."""
    workspaces = weakref.WeakSet()
    init = LoraWorkspace.__init__
    replay = torch.cuda.CUDAGraph.replay

    def tracked_init(self):
        init(self)
        workspaces.add(self)

    def poisoned_replay(graph):
        for workspace in list(workspaces):
            # Slabs are the only uint8 storage a workspace keeps or retires.
            for slab in (*workspace._slabs.values(), *workspace._retired):
                if slab.dtype == torch.uint8:
                    slab.fill_(0xFF)
        replay(graph)

    monkeypatch.setattr(LoraWorkspace, "__init__", tracked_init)
    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", poisoned_replay)
