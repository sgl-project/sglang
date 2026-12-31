"""Reproduce cross-bucket corruption of a weakly held BCG break input.

Run from the repository root on one NVIDIA CUDA GPU. The default shared-pool
path (including unpatched main) is expected to fail its correctness assertions.
On PR #61610, the isolated-pool path is expected to pass:

    PYTHONPATH=python python3 \
      test/manual/repro_breakable_isolated_pools.py

    SGLANG_ENABLE_BREAKABLE_CUDA_GRAPH_ISOLATED_POOLS=1 PYTHONPATH=python \
      python3 test/manual/repro_breakable_isolated_pools.py

This uses the real BreakableCudaGraphBackend._capture_body path. Only runtime
services unrelated to the repro (parallel state, NCCL pool bookkeeping, and
process-wide pool scopes) are replaced with minimal fakes.
"""

import contextlib
import os
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import (
    breakable_cuda_graph_backend as backend_module,
)
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This repro requires one NVIDIA CUDA GPU")

    n = 64 * 2048
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device)
    runner = SimpleNamespace(
        model_runner=SimpleNamespace(),
        device_module=torch.cuda,
        cuda_graph_output_capacity_rows=lambda output: None,
        cuda_graph_output_rows=lambda output: None,
    )
    parallel = SimpleNamespace(tp_group=SimpleNamespace(barrier=mock.Mock()))
    precarve = SimpleNamespace(mint=mock.Mock())
    resources = SimpleNamespace(graph_pool_had_bcg_cleanup=False)

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(backend_module, "get_parallel", return_value=parallel)
        )
        stack.enter_context(
            mock.patch.object(
                backend_module, "GraphPoolPrecarve", return_value=precarve
            )
        )
        stack.enter_context(
            mock.patch.object(backend_module, "get_resources", return_value=resources)
        )
        stack.enter_context(
            mock.patch.object(backend_module, "set_graph_pool_id", lambda pool: None)
        )
        stack.enter_context(
            mock.patch.object(
                backend_module, "graph_pool_capture_scope", contextlib.nullcontext
            )
        )

        backend = BreakableCudaGraphBackend(runner)
        backend._pool = torch.cuda.graph_pool_handle()
        backend._capture_stream = stream

        x = torch.zeros(n, device=device)
        break_output = torch.empty_like(x)
        output_buffer = torch.empty_like(x)
        backend._shared_output_buffer = output_buffer
        break_input_ptrs = []

        @eager_on_graph
        def bridge(src, out):
            out.copy_(src * 2.0)

        def forward_a():
            break_input = x + 1.0
            break_input_ptrs.append(break_input.data_ptr())
            bridge(break_input, break_output)
            return break_output

        graph_a, _ = backend._capture_body(
            ShapeKey(size=n), forward_a, warmup_out=break_output
        )
        captured_break_input = graph_a._break_fns[0].args[0]
        assert captured_break_input.data_ptr() == break_input_ptrs[0]

        # Populate A's replay-read break input with a known value before B capture.
        x.fill_(6.0)
        graph_a.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output_buffer, torch.full_like(output_buffer, 14.0))
        torch.testing.assert_close(
            captured_break_input, torch.full_like(captured_break_input, 7.0)
        )

        later_bucket = []

        def forward_b():
            later_bucket.append(torch.zeros(n, device=device))
            return later_bucket[0]

        graph_b, _ = backend._capture_body(
            ShapeKey(size=n), forward_b, warmup_out=break_output
        )
        later_bucket_buffer = later_bucket[0]
        torch.cuda.synchronize()

        reused = later_bucket_buffer.data_ptr() == break_input_ptrs[0]
        # B is never replayed: an eager write is enough to corrupt A's weak ref.
        later_bucket_buffer.fill_(-999.0)
        torch.cuda.synchronize()
        break_input_after_b = captured_break_input[:4].tolist()

        # In the shared pool, A's replay also clobbers B's aliased allocation.
        x.fill_(10.0)
        graph_a.replay()
        torch.cuda.synchronize()
        later_bucket_after_a = later_bucket_buffer[:4].tolist()
        output_after_a = output_buffer[:4].tolist()

        isolated = getattr(backend, "_enable_isolated_pools", False)
        print(f"device: {torch.cuda.get_device_name(device)}")
        print(f"torch: {torch.__version__}")
        print(
            f"requested isolated pools: {os.getenv('SGLANG_ENABLE_BREAKABLE_CUDA_GRAPH_ISOLATED_POOLS', '0')}"
        )
        print(f"backend isolated pools: {isolated}")
        print(f"bucket A pool: {graph_a._last_pool}")
        print(f"bucket B pool: {graph_b._last_pool}")
        print(f"break_input address: {break_input_ptrs[0]:#x}")
        print(f"bucket B buffer address: {later_bucket_buffer.data_ptr():#x}")
        print(f"bucket B reused break_input: {reused}")
        print(
            f"break_input after B fill (expected [7, 7, 7, 7]): {break_input_after_b}"
        )
        print(
            f"bucket B after A replay (expected [-999, -999, -999, -999]): {later_bucket_after_a}"
        )
        print(f"bucket A output (expected [22, 22, 22, 22]): {output_after_a}")

        failures = []
        if reused:
            failures.append("later capture reused the break_input block")
        if break_input_after_b != [7.0] * 4:
            failures.append("bucket B corrupted the weakly held break_input")
        if later_bucket_after_a != [-999.0] * 4:
            failures.append("bucket A replay clobbered bucket B's buffer")
        if output_after_a != [22.0] * 4:
            failures.append("bucket A replay produced the wrong output")
        if failures:
            raise AssertionError("RESULT: REPRODUCED: " + "; ".join(failures))
        print("RESULT: PASS: isolated pools kept both buckets' storage disjoint")


if __name__ == "__main__":
    main()
