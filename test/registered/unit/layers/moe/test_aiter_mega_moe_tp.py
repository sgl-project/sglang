"""AITER MegaMoE-TP: which forwards take the kernel and which keep the stock path, and
how a kernel timeout on one TP rank fails the forward on every rank.

Runs on CPU. ``maybe_forward`` decides per forward; the router, the kernel runner and the
CUDA graph capture flags are replaced, the decision itself is not. The timeout tests run
the real runner on two gloo ranks with a fake kernel. The kernel's numerics are covered
by the GPU test next to this file.
"""

import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

import sglang.srt.layers.moe.aiter_mega_moe_tp as mmtp
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils.log_utils import print_info_once
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import run_distributed_test

register_cpu_ci(est_time=50, suite="base-a-test-cpu")

MAX_TOKENS = 16
HIP_MODULE = "sglang.srt.models.deepseek_common.amd.deepseek_v2_hip_moe"


@pytest.mark.parametrize(
    ("num_tokens", "mode", "capturing", "compiled", "takes_kernel"),
    [
        (MAX_TOKENS, ForwardMode.EXTEND, False, False, True),
        (MAX_TOKENS + 1, ForwardMode.EXTEND, False, False, False),
        (4, ForwardMode.DECODE, False, False, False),
        (4, ForwardMode.EXTEND, True, False, False),
        (4, ForwardMode.DECODE, False, True, False),
    ],
    ids=["window-edge", "above-window", "decode", "graph-capture", "torch-compile"],
)
def test_only_an_eager_extend_forward_inside_the_window_takes_the_kernel(
    monkeypatch, caplog, num_tokens, mode, capturing, compiled, takes_kernel
):
    print_info_once.cache_clear()
    runner = SimpleNamespace(max_tokens=MAX_TOKENS, run=Mock(return_value="reduced"))
    topk_output = SimpleNamespace(topk_ids="ids", topk_weights="weights")
    moe = SimpleNamespace(
        layer_id=7,
        topk=Mock(return_value=topk_output),
        _mega_moe_tp=mmtp._Hosted(runner=runner, weights={"w1": "w"}),
    )
    gate = Mock(return_value=("logits", None))
    monkeypatch.setattr(f"{HIP_MODULE}.forward_gate", gate)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mmtp, "get_is_capture_mode", lambda: capturing)
    monkeypatch.setattr(mmtp, "is_in_tc_piecewise_cuda_graph", lambda: False)
    batch = SimpleNamespace(forward_mode=mode)
    hidden = torch.zeros(num_tokens, 4, dtype=torch.bfloat16)

    def took_kernel(hidden):
        return mmtp.maybe_forward(moe, hidden, batch, "allocator") is not None

    if compiled:
        # A logger call in maybe_forward would break this trace.
        took_kernel = torch.compile(took_kernel, backend="eager", fullgraph=True)
    with caplog.at_level(logging.INFO, logger="sglang.srt.utils.log_utils"):
        assert took_kernel(hidden) is takes_kernel

    # Routing and the kernel run only on the kernel path.
    assert gate.call_count == runner.run.call_count == int(takes_kernel)
    # A stock forward logs its reason once, except under torch.compile.
    logged = [m for m in caplog.messages if "stock MoE path" in m]
    assert len(logged) == (0 if takes_kernel or compiled else 1)


TP_SIZE = 2
HOSTED_LAYERS = (3, 4, 5)
BATCH_TOKENS = 4
HIDDEN, TOPK = 8, 2
EXTEND, DECODE = ForwardMode.EXTEND, ForwardMode.DECODE


class _FakeKernel:
    """MegaMoeTP's host surface. Launch number ``timeout_launch`` (from 1) sets the
    sticky watchdog bit, as a wait that gives up does; its output is returned anyway."""

    def __init__(self, timeout_launch):
        self.timeout_launch = timeout_launch
        self.launches = self.polls = 0
        self.error = torch.zeros(1, dtype=torch.int32)

    def set_weights(self, **weights):
        pass

    def __call__(self, x, topk_weights, topk_ids, out=None):
        self.launches += 1
        if self.launches == self.timeout_launch:
            self.error[0] |= 1
        return x.clone() if out is None else out.copy_(x)

    def error_flag(self):
        self.polls += 1
        return self.error

    def reset(self):
        self.error.zero_()


def _serve(kernel, schedule, released: list) -> None:
    """A scheduler loop over ``schedule`` (forward modes): every hosted layer's MoE, then
    the batch's token is released (its forward mode appended to ``released``)."""
    import sglang.srt.models.deepseek_common.amd.deepseek_v2_hip_moe as hip_moe

    hip_moe.forward_gate = lambda moe, hidden, allocator, *, fused_gate: (None, None)
    torch.cuda.is_current_stream_capturing = lambda: False
    rows = mmtp._ArRows(TP_SIZE, MAX_TOKENS, HIDDEN, TOPK, None, "cpu")
    runner = mmtp._Runner(kernel, rows, MAX_TOKENS, HOSTED_LAYERS, dist.group.WORLD)
    routing = SimpleNamespace(
        topk_ids=torch.zeros(BATCH_TOKENS, TOPK, dtype=torch.int32),
        topk_weights=torch.ones(BATCH_TOKENS, TOPK),
    )
    layers = [
        SimpleNamespace(
            layer_id=layer_id,
            topk=lambda *args, **kwargs: routing,
            _mega_moe_tp=mmtp._Hosted(runner=runner, weights={}),
        )
        for layer_id in HOSTED_LAYERS
    ]
    for mode in schedule:
        hidden = torch.zeros(BATCH_TOKENS, HIDDEN, dtype=torch.bfloat16)
        for layer in layers:
            mmtp.maybe_forward(layer, hidden, SimpleNamespace(forward_mode=mode))
        released.append(mode)


def _one_rank(rank, timeout_rank, timeout_launch, schedule, reset_period):
    mmtp._RESET_PERIOD = reset_period
    kernel = _FakeKernel(timeout_launch if rank == timeout_rank else None)
    released, error = [], None
    # Not pytest.raises: its failure is a BaseException, which run_distributed_test's
    # worker does not report, so the test would hang instead of failing.
    try:
        _serve(kernel, schedule, released)
    except RuntimeError as e:
        error = e
    if timeout_rank is None:
        assert error is None and released == list(schedule), f"{error!r} {released}"
        # One check per kernel forward, none on decode.
        assert kernel.polls == schedule.count(EXTEND)
        return
    assert error is not None and "kernel wait timed out" in str(error), repr(error)
    assert released == [], f"rank {rank} released {released}"
    # The timed-out forward is the last one that launched the kernel.
    assert kernel.launches == len(HOSTED_LAYERS)


@pytest.mark.parametrize(
    ("timeout_rank", "timeout_launch", "schedule", "reset_period"),
    [
        (None, None, (EXTEND, DECODE, EXTEND), 2**30),
        (1, len(HOSTED_LAYERS), (EXTEND, DECODE, DECODE), 2**30),
        (0, len(HOSTED_LAYERS), (EXTEND, EXTEND), 2**30),
        # A reset due mid-forward must not clear the first layer's bit before the check.
        (1, 1, (EXTEND, DECODE), 2),
    ],
    ids=[
        "no-timeout",
        "last-layer-then-decode",
        "last-layer-then-prefill",
        "first-layer-with-reset-due",
    ],
)
def test_a_timeout_on_one_rank_fails_the_forward_on_every_rank(
    timeout_rank, timeout_launch, schedule, reset_period
):
    # Each rank asserts its own outcome; a rank that released a token fails the test.
    run_distributed_test(
        _one_rank,
        world_size=TP_SIZE,
        backend="gloo",
        timeout_rank=timeout_rank,
        timeout_launch=timeout_launch,
        schedule=schedule,
        reset_period=reset_period,
    )


def test_startup_check_reads_only_existing_server_args():
    # The check reads every refusal condition up front, so a server-args field that no
    # longer exists fails here as an AttributeError rather than at a user's launch.
    from sglang.srt.arg_groups.mega_moe_hook import check_aiter_mega_moe_tp_compat
    from sglang.srt.runtime_context import override_platform
    from sglang.srt.server_args import ServerArgs

    def args(tp_size, **kwargs):
        return ServerArgs(
            model_path="dummy", tp_size=tp_size, enable_aiter_mega_moe_tp=True, **kwargs
        )

    with override_platform(is_hip=True):
        check_aiter_mega_moe_tp_compat(args(2))
        with pytest.raises(ValueError, match="--tp-size < 2"):
            check_aiter_mega_moe_tp_compat(args(1))
        with pytest.raises(ValueError, match="an MoE all-to-all backend"):
            check_aiter_mega_moe_tp_compat(args(2, moe_a2a_backend="deepep"))
        # GLM-5.3-Flash admits LayerNorm SP, whose extend passes give each rank its
        # own rows; the kernel's fused all-reduce sums the same rows across ranks.
        with pytest.raises(ValueError, match="LayerNorm sequence parallelism"):
            check_aiter_mega_moe_tp_compat(args(2, enable_layernorm_sp=True))
        with pytest.raises(ValueError, match="deterministic inference"):
            check_aiter_mega_moe_tp_compat(args(2, enable_deterministic_inference=True))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
