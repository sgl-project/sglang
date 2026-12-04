"""Decode BCG retains graph-owned logits, auxiliary tensors and metadata."""

from contextlib import nullcontext
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.runner_backend import (
    breakable_cuda_graph_backend as module,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-small")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_decode_logits_survive_multiple_graph_buckets():
    stream = torch.cuda.Stream()
    metadata = {"source": "capture"}
    backend = SimpleNamespace(
        _device_module=torch.cuda,
        _tp_group=SimpleNamespace(barrier=lambda: None),
        _precarve=SimpleNamespace(measure=nullcontext, mint=lambda: None),
        _hicache_graph_events=None,
        deduped_cuda_graph=None,
        _debug_eager=False,
        _shared_output_buffer=None,
        _pool=torch.cuda.graph_pool_handle(),
        _capture_stream=stream,
        _segment_capture=None,
        _graphs={},
        _outputs={},
        _capture_inputs={},
        _cuda_graph_runner=SimpleNamespace(cuda_graph_output_rows=lambda output: None),
    )
    backend._output_rows = MethodType(
        module.BreakableCudaGraphBackend._output_rows, backend
    )
    x = torch.ones((8, 4), device="cuda")

    @eager_on_graph(output_factory=lambda x: torch.empty_like(x), pass_output=True)
    def plus(x, out=None):
        if out is None:
            return x + 2
        return torch.add(x, 2, out=out)

    with patch.object(module, "graph_pool_capture_scope", nullcontext):
        for size in [8, 3]:
            key = type("Key", (), {"size": size})()

            def forward(size=size):
                value = plus(x[:size])
                return LogitsProcessorOutput(
                    value * 3, hidden_states=value + 7, customized_info=metadata
                )

            module.BreakableCudaGraphBackend.capture_one(backend, key, forward)
    for delta in [5, 11]:
        x.fill_(delta)
        for key, graph in backend._graphs.items():
            graph.replay()
            actual = backend._outputs[key]
            torch.testing.assert_close(
                actual.next_token_logits,
                torch.full(
                    (key.size, 4), (delta + 2) * 3, device="cuda", dtype=torch.float32
                ),
            )
            torch.testing.assert_close(
                actual.hidden_states,
                torch.full(
                    (key.size, 4), delta + 9, device="cuda", dtype=torch.float32
                ),
            )
            assert actual.customized_info is metadata
