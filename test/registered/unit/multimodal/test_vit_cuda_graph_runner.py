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


def test_tp_vit_graph_admits_repeated_layouts_within_limits():
    runner = _runner(use_data_parallel=False)
    runner._attn_backend = "triton_attn"
    layout = ((0, 4, 8), None)
    other_layout = ((0, 2, 8), None)
    assert not runner.admit_tp_layout(8, layout)
    assert not runner.admit_tp_layout(8, other_layout)
    assert runner.admit_tp_layout(8, layout)
    runner.block_graphs[(8, layout)] = object()
    assert runner.admit_tp_layout(8, layout)

    big_layout = ((0, 8193), None)
    assert not runner.admit_tp_layout(8193, big_layout)
    assert not runner.admit_tp_layout(8193, big_layout)
    for seq_len in range(1, 8):
        runner.block_graphs[(seq_len, ((0, seq_len), None))] = object()
    assert not runner.admit_tp_layout(8, other_layout)
    assert runner.admit_tp_layout(8, layout)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
