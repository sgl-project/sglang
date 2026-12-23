"""Unit tests for ViTNpuGraphRunner graph capture."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.graph_runner.vit_npu_graph_runner import (
    ViTNpuGraphRunner,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=25, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=25, suite="nightly-test-1-npu-a3", nightly=True)

_KEY = "shape-key"
_TOKENS = 4
_HIDDEN = 8


class _ShiftBlock:
    """Stand-in for a ViT block: elementwise shift, accepts the graph kwargs."""

    def __init__(self, delta):
        self.delta = delta

    def __call__(
        self,
        x,
        *,
        cu_seqlens,
        rotary_pos_emb_cos,
        rotary_pos_emb_sin,
        output_ws,
    ):
        return x + self.delta


def _new_runner(*, num_blocks=1, deepstack_indexes=(), deepstack_mergers=None):
    runner = object.__new__(ViTNpuGraphRunner)
    runner.vit = SimpleNamespace(
        blocks=[_ShiftBlock(1.0) for _ in range(num_blocks)],
        merger=lambda y: y * 2.0,
    )
    runner._attn_backend = "ascend_attn"
    runner.cu_seq_lens = {_KEY: torch.zeros(1, dtype=torch.int32)}
    runner.block_input = {
        _KEY: torch.ones(_TOKENS, 1, _HIDDEN, device="npu", dtype=torch.float32)
    }
    runner.block_output = {}
    runner.block_ws = {
        _KEY: torch.empty(_TOKENS, 2, 4, device="npu", dtype=torch.float32)
    }
    runner.sin_cos_ws = {
        _KEY: (
            torch.zeros(1, 2, 4, device="npu"),
            torch.zeros(1, 2, 4, device="npu"),
        )
    }
    runner.block_graphs = {}
    runner._deepstack_visual_indexes = tuple(deepstack_indexes)
    runner._deepstack_merger_list = deepstack_mergers
    return runner


class TestCreateGraph(CustomTestCase):
    def test_captures_blocks_and_merger(self):
        runner = _new_runner()
        runner._create_graph(graph_key=_KEY)

        self.assertIn(_KEY, runner.block_graphs)
        out = runner.block_output[_KEY]
        self.assertEqual(tuple(out.shape), (_TOKENS, 1, _HIDDEN))

        # Capture leaves the buffer uncomputed; replay writes the values.
        runner.block_graphs[_KEY].replay()
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), torch.full((_TOKENS, 1, _HIDDEN), 4.0))

    def test_deepstack_outputs_are_concatenated(self):
        runner = _new_runner(
            num_blocks=2,
            deepstack_indexes=(0,),
            deepstack_mergers=[lambda y: y + 10.0],
        )
        runner._create_graph(graph_key=_KEY)
        runner.block_graphs[_KEY].replay()
        torch.npu.synchronize()

        out = runner.block_output[_KEY]
        self.assertEqual(tuple(out.shape), (_TOKENS, 2, _HIDDEN))
        # Two blocks shift by 1.0 each, then merger doubles: (1 + 2) * 2 = 6.
        torch.testing.assert_close(out[:, 0].cpu(), torch.full((_TOKENS, _HIDDEN), 6.0))
        # Deepstack merger runs on block 0 output (1 + 1 = 2) and adds 10 -> 12.
        torch.testing.assert_close(
            out[:, 1].cpu(), torch.full((_TOKENS, _HIDDEN), 12.0)
        )

    def test_deepstack_without_merger_list_raises(self):
        runner = _new_runner(num_blocks=1, deepstack_indexes=(0,))
        with self.assertRaisesRegex(RuntimeError, "deepstack_merger_list is missing"):
            runner._create_graph(graph_key=_KEY)

    def test_unsupported_attention_backend_raises(self):
        runner = _new_runner()
        runner._attn_backend = "flash_attn"
        with self.assertRaisesRegex(RuntimeError, "does not support attention backend"):
            runner._create_graph(graph_key=_KEY)


if __name__ == "__main__":
    unittest.main()
