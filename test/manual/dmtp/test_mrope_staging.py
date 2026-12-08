"""Exercise the worker's MRoPE staging with the real graph-buffer registry."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry, GraphSlot, PaddingPolicy,
)


SOURCE = Path(os.environ.get('WORKER_SOURCE', str(
    Path(__file__).resolve().parents[3] / 'python/sglang/srt/speculative/dflash_worker_v2.py'
)))


def stage(batch, mrope=True, model=None):
    tree = ast.parse(SOURCE.read_text())
    blocks = [node for node in ast.walk(tree) if isinstance(node, ast.If)
              and any(isinstance(value, ast.Constant) and value.value == 'mrope_section'
                      for value in ast.walk(node.test))
              and any(isinstance(s, ast.Assign) and any(
                  isinstance(t, ast.Attribute) and t.attr == 'mrope_positions'
                  and isinstance(t.value, ast.Name) and t.value.id == 'forward_batch'
                  for t in s.targets) for s in node.body)]
    if not blocks:
        return
    assert len(blocks) == 1
    worker = NS(draft_model=model if model is not None else NS(layers=[NS(self_attn=NS(
        rotary_emb=NS(mrope_section=[11, 11, 10] if mrope else None)))]))
    exec(compile(ast.Module(body=blocks, type_ignores=[]), str(SOURCE), 'exec'),
         {'self': worker, 'forward_batch': batch})


class MRoPEStagingTest(unittest.TestCase):
    def registry(self, device):
        registry = CudaGraphBufferRegistry(device=torch.device(device),
            max_bs=4, max_num_tokens=32)
        slot = registry.register_slot(GraphSlot('mrope_positions',
            lambda b, t: (3, t), torch.int64, axis='tokens',
            slice_fn=lambda buf, n: buf[:, :n], padding_policy=PaddingPolicy.ZERO))
        return registry, slot

    def check_replay_inputs(self, device):
        registry, slot = self.registry(device)
        pointer = slot.buffer.data_ptr()
        for bs, width, offset in [(1, 8, 34331), (3, 8, 2047), (1, 7, 64),
                                   (2, 8, 65530), (1, 8, 34339)]:
            positions = (torch.arange(width, device=device)[None]
                         + torch.arange(bs, device=device)[:, None] * 100 + offset).flatten()
            batch = NS(positions=positions, mrope_positions=None)
            stage(batch)
            registry.fill_from(batch, raw_bs=bs, padded_bs=4,
                raw_num_tokens=positions.numel(), padded_num_tokens=32)
            torch.testing.assert_close(slot.buffer[:, :positions.numel()],
                positions[None].expand(3, -1), rtol=0, atol=0)
            self.assertEqual(int(torch.count_nonzero(slot.buffer[:, positions.numel():])), 0)
            self.assertEqual(slot.buffer.data_ptr(), pointer)

    def test_cpu_registry(self):
        self.check_replay_inputs('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_registry(self):
        self.check_replay_inputs('cuda')

    def test_non_mrope_unchanged(self):
        batch = NS(positions=torch.arange(8), mrope_positions=None)
        stage(batch, mrope=False)
        self.assertIsNone(batch.mrope_positions)

    def test_no_rotary_unchanged(self):
        batch = NS(positions=torch.arange(8), mrope_positions=None)
        stage(batch, model=NS(layers=[NS(self_attn=NS())]))
        self.assertIsNone(batch.mrope_positions)


if __name__ == '__main__':
    unittest.main()
