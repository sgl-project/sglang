"""PCIe-IPC all-reduce on two GPUs without NVLink, inside CUDA graphs.

Run with ``python test_pcie_ipc_all_reduce.py --num-gpu 2``.
"""

import os

import pytest
import torch
from flashinfer.comm import PcieIpcAllReduceWorkspace

from sglang.srt.distributed import parallel_state as ps
from sglang.srt.distributed.device_communicators import (
    custom_all_reduce,
    custom_all_reduce_utils,
)
from sglang.srt.distributed.device_communicators.pcie_ipc_ar import PcieIpcCommunicator
from sglang.srt.runtime_context import reset_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=45, stage="extra-a", runner_config="2-gpu-large")

HIDDEN = 2560


@pytest.fixture(scope="module")
def group(tmp_path_factory):
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    patch = pytest.MonkeyPatch()
    patch.setenv("SGLANG_ENABLE_PCIE_IPC_ALLREDUCE", "1")
    patch.setenv("SGLANG_PCIE_IPC_MAX_NUMEL", str(8 * HIDDEN))
    # On a host with NVLink the custom all-reduce goes first.
    patch.setattr(custom_all_reduce_utils, "is_full_nvlink", lambda *_: False)
    torch.cuda.set_device(local_rank)
    ps.init_distributed_environment(
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        distributed_init_method="env://",
    )
    # FlashInfer wants the same path on every rank.
    tune_dir = [str(tmp_path_factory.mktemp("tune"))]
    torch.distributed.broadcast_object_list(tune_dir)
    patch.setenv("FLASHINFER_AUTOTUNE_DIR", tune_dir[0])
    publish_build_topology(tp_size=world_size, world_rank=rank)
    ps.initialize_model_parallel()
    yield ps.get_tp_group()
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()
    reset_context()
    patch.undo()


@pytest.mark.parametrize(
    "rows, expected_method",
    [
        (8, "pcie_ipc"),  # autotuned, never ran eagerly
        (3, "pcie_ipc"),  # not autotuned, ran eagerly
        (5, "ca"),  # not resolved before the capture
    ],
)
def test_backend_inside_capture(group, rows, expected_method):
    """PCIe-IPC goes before V1, but a shape FlashInfer has not resolved falls back."""

    def contribution(rows):
        value = group.rank_in_group + 1
        return torch.full((rows, HIDDEN), value, dtype=torch.bfloat16, device="cuda")

    expected = group.world_size * (group.world_size + 1) / 2
    input_ = contribution(rows)
    with group.graph_capture() as capture:
        # Resolves this shape, as the eager warm-up does.
        group.all_reduce(contribution(3))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture.stream):
            method = group._resolve_outplace_all_reduce_method(input_)
            output = group.all_reduce(input_)
    assert method == expected_method
    graph.replay()
    assert (output == expected).all()


def test_v1_first_eagerly_and_on_nvlink(group, monkeypatch):
    input_ = torch.ones((8, HIDDEN), dtype=torch.bfloat16, device="cuda")
    assert group._resolve_outplace_all_reduce_method(input_) == "ca"
    with group.graph_capture():
        assert group._resolve_outplace_all_reduce_method(input_) == "pcie_ipc"
        monkeypatch.setattr(group.ca_comm, "full_nvlink", True)
        assert group._resolve_outplace_all_reduce_method(input_) == "ca"


def test_v1_that_stopped_in_its_constructor(group, monkeypatch):
    """V1 does so with more than two GPUs without NVLink."""
    monkeypatch.setattr(
        custom_all_reduce, "can_use_custom_all_reduce_with_nvlink", lambda **_: None
    )
    v1 = custom_all_reduce.CustomAllreduce(group=group.cpu_group, device=group.device)
    monkeypatch.setattr(group, "ca_comm", v1)
    input_ = torch.ones((8, HIDDEN), dtype=torch.bfloat16, device="cuda")
    with group.graph_capture():
        assert group._resolve_outplace_all_reduce_method(input_) == "pcie_ipc"


@pytest.mark.parametrize("raises", [True, False])
def test_autotune_differs_on_one_rank(group, monkeypatch, raises):
    """All ranks leave the backend, or a capture mixes two of them."""
    tune = PcieIpcAllReduceWorkspace.tune
    calls = []

    def differ_on_last_rank(workspace, *args, **kwargs):
        tuned = tune(workspace, *args, **kwargs)
        calls.append(tuned)
        if group.rank_in_group == group.world_size - 1:
            if raises:
                raise RuntimeError("injected")
            return dict(list(tuned.items())[1:])
        return tuned

    monkeypatch.setattr(PcieIpcAllReduceWorkspace, "tune", differ_on_last_rank)
    comm = PcieIpcCommunicator(
        group=group.device_group, device=group.device, cpu_group=group.cpu_group
    )
    comm.prepare(hidden=HIDDEN)
    assert calls[0] and comm.disabled and comm._workspace is None


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2,))
