import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from sglang.srt.multimodal.vit_cuda_graph_runner import ViTCudaGraphRunner
from sglang.srt.runtime_context import get_parallel


class _Block:
    def forward(self, x):
        return x


def _runner(*, use_data_parallel: bool) -> ViTCudaGraphRunner:
    vit = SimpleNamespace(
        blocks=[_Block()],
        deepstack_visual_indexes=[],
        deepstack_merger_list=None,
        use_data_parallel=use_data_parallel,
    )
    return ViTCudaGraphRunner(vit)


def test_non_dp_vit_graph_capture_uses_tp_communication_capture():
    entered = []

    class Capture:
        def __enter__(self):
            entered.append(True)

        def __exit__(self, *args):
            return False

    group = SimpleNamespace(ca_comm=SimpleNamespace(capture=lambda: Capture()))
    runner = _runner(use_data_parallel=False)
    with get_parallel().override(tp_group=group):
        with runner._capture_context():
            pass
    assert entered == [True]


def test_vit_graph_keeps_rotary_workspace_address_after_growth():
    runner = _runner(use_data_parallel=True)
    runner.vit.device = torch.device("cpu")
    runner.vit.dtype = torch.float32

    small = runner._get_sin_cos_ws("small", seq_len=4, head_dim=2)
    small_address = small[0].data_ptr()
    runner._get_sin_cos_ws("large", seq_len=16, head_dim=2)

    assert runner._get_sin_cos_ws("small", seq_len=4, head_dim=2)[0].data_ptr() == (
        small_address
    )
    assert len(runner._retired_sin_cos_ws) == 1


def test_vit_graph_replay_output_survives_the_next_replay():
    """Callers cache a replay's result and may replay again before consuming it,
    so replay must not hand out the graph's static output buffer."""
    runner = _runner(use_data_parallel=True)
    runner.block_input["key"] = torch.empty(4, 1, 2)
    runner.block_output["key"] = torch.empty(4, 1, 2)
    runner.block_graphs["key"] = SimpleNamespace(
        replay=lambda: runner.block_output["key"].copy_(runner.block_input["key"] * 2)
    )

    first = runner.replay(graph_key="key", x_3d=torch.ones(4, 1, 2))
    runner.replay(graph_key="key", x_3d=torch.full((4, 1, 2), 3.0))

    assert torch.equal(first, torch.full((4, 1, 2), 2.0))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
