"""GPU test for #54463. Set SGLANG_CONV1D_DIR to a directory containing
{before,after}/causal_conv1d_triton.py from ddc097ae75^ and ddc097ae75.
Run with CONV_GRAPHS=52 CONV_LAYERS=28 for the large prefill pool.
"""

import importlib.util
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import torch  # noqa: E402

from sglang.srt.live_update.cuda_graph import driver  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import (  # noqa: E402
    StatefulSample,
    swap_from_probes,
    verify_stateful_swap,
)
from sglang.srt.live_update.cuda_graph.rank import GraphStep  # noqa: E402
from sglang.srt.live_update.cuda_graph.registry import get_registry  # noqa: E402
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    GraphUpdateRefused,
)
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402

SOURCE = os.getenv("SGLANG_CONV1D_DIR")
PATH = "kernels/ops/mamba/causal_conv1d_triton.py"
WRAPPER = f"{PATH}::_causal_conv1d_fn_triton"
PLAN = Plan(
    level=Level.MODEL_FORWARD,
    rerun=(Stage.GRAPHS,),
    kernel_paths=(PATH,),
    functions=(
        FunctionPlan(
            function=WRAPPER, level=Level.MODEL_FORWARD, stages={Stage.GRAPHS: ()}
        ),
    ),
)


def _load(side):
    path = Path(SOURCE) / side / "causal_conv1d_triton.py"
    spec = importlib.util.spec_from_file_location(f"live_conv_{side}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Bucket:
    """Old packed graph metadata and a separate, natively sized eager reference."""

    def __init__(self, kind, tokens, layers):
        from sglang.srt.layers.attention.linear import gdn_prefill_graph as gdn
        from sglang.srt.layers.attention.linear import kda_prefill_graph as kda

        self.kind, self.tokens, self.layers = kind, tokens, layers
        self.module = kda if kind == "kda" else gdn
        cls = (
            kda.KDAPrefillGraphMetadata
            if kind == "kda"
            else gdn.GDNPrefillGraphMetadata
        )
        opts = dict(
            num_tokens=tokens,
            max_seqs_cap=8,
            track=False,
            cache_index_dtype=torch.int32,
            device=torch.device("cuda"),
        )
        # Reproduce the constant imported by each generation's table producer.
        with patch.object(self.module, "CAUSAL_CONV1D_FWD_BLOCK_M", 8):
            self.meta = cls.allocate(**opts)
        with patch.object(self.module, "CAUSAL_CONV1D_FWD_BLOCK_M", 16):
            self.ref = cls.allocate(**opts)
        self.table_ptr = self.meta.conv_block_table.data_ptr()
        dim = 768
        self.x = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16).T
        self.w = torch.randn(dim, 4, device="cuda")
        self.bias = torch.randn(dim, device="cuda")
        self.state = torch.randn(
            layers, 12, 3, dim, device="cuda", dtype=self.x.dtype
        ).transpose(-1, -2)
        self.initial = self.state.clone()
        self.fill(0, 8)

    def fill(self, phase, block):
        # The rectangular launch keys on the maximum length. Keep that bound
        # fixed there, but change the ragged split and batch in table mode.
        n = self.tokens
        lens = [1, 2, 9, 17, n - 29]
        if self.kind != "rect" and phase % 2:
            lens = [25, 1, 7, n - 33]
        self.lens = lens[phase:] + lens[:phase]
        self.slots = [7, 1, 9, 3, 5][: len(lens)]
        self.prefix = [(i + phase) % 2 == 0 for i in range(len(lens))]
        opts = dict(
            extend_seq_lens=self.lens,
            cache_indices=torch.tensor(self.slots, device="cuda", dtype=torch.int32),
            extend_prefix_lens=torch.tensor(
                self.prefix, device="cuda", dtype=torch.int32
            ),
            track_rows=None,
        )
        with patch.object(self.module, "CAUSAL_CONV1D_FWD_BLOCK_M", block):
            self.meta.fill(**opts)
        with patch.object(self.module, "CAUSAL_CONV1D_FWD_BLOCK_M", 16):
            self.ref.fill(**opts)
        assert self.meta.conv_block_table.data_ptr() == self.table_ptr
        assert self.meta.max_conv_blocks > self.ref.max_conv_blocks
        if block == 16:
            rows = self.ref.max_conv_blocks
            assert torch.equal(
                self.meta.conv_block_table[:rows], self.ref.conv_block_table
            )
            assert torch.all(self.meta.conv_block_table[rows:, 0] == -1)
        self.x.normal_()
        self.initial.normal_()
        self.reset()

    def reset(self):
        self.state.copy_(self.initial)

    def call(self, module, layer=0, *, reference=False):
        meta = self.ref if reference else self.meta
        rect = self.kind == "rect"
        return module._causal_conv1d_fn_triton(
            self.x,
            self.w,
            self.bias,
            self.state[layer],
            meta.cu_seqlens,
            self.lens if rect else None,
            cache_indices=meta.cache_indices,
            has_initial_state=meta.has_initial_state,
            activation="silu",
            block_table=None if rect else meta.conv_block_table,
            output_split_size=256 if self.kind == "kda" else 0,
        )

    def observe(self):
        return (
            self.x,
            self.w,
            self.bias,
            self.state[0],
            self.meta.packed,
            self.meta.cache_indices,
            self.meta.has_initial_state,
        )

    def sample(self, old, new):
        return StatefulSample(
            f"{self.kind}-{self.tokens}",
            lambda: self.call(old),
            lambda: self.call(new),
            self.reset,
            self.observe,
            allocated_output=True,
        )

    def reference(self, new):
        self.expected = [self.call(new, i, reference=True) for i in range(self.layers)]
        # Independently check the entire cache, including the slots not in this batch.
        self.cache = self.initial.clone()
        start = 0
        for length, slot, prefix in zip(
            self.lens, self.slots, self.prefix, strict=True
        ):
            history = self.initial[:, slot]
            if not prefix:
                history = torch.zeros_like(history)
            x = self.x[:, start : start + length].expand(self.layers, -1, -1)
            self.cache[:, slot] = torch.cat((history, x), dim=-1)[..., -3:]
            start += length
        assert torch.equal(self.state, self.cache)


@unittest.skipUnless(
    SOURCE and torch.cuda.is_available(), "supply Conv1D sources on CUDA"
)
class TestPrefillConv(unittest.TestCase):
    def test_prefill(self):
        torch.manual_seed(54463)
        old, new = _load("before"), _load("after")
        self.assertEqual(
            (old.CAUSAL_CONV1D_FWD_BLOCK_M, new.CAUSAL_CONV1D_FWD_BLOCK_M), (8, 16)
        )
        count = int(os.getenv("CONV_GRAPHS", "6"))
        layers = int(os.getenv("CONV_LAYERS", "2"))
        cases, swaps = [], []
        for kind in ("gdn", "kda", "rect"):
            buckets = [_Bucket(kind, n, layers) for n in (128, 256)]
            samples = [c.sample(old, new) for c in buckets]
            swap = swap_from_probes(
                [s.old for s in samples],
                [s.new for s in samples],
                infer_launch=True,
                covered_functions=(WRAPPER,),
            )
            self.assertNotEqual(swap.old.func, swap.new.func)
            self.assertIsNotNone(swap.launch)
            verified = verify_stateful_swap(swap, samples)
            self.assertFalse(verified.mismatches, (kind, verified.mismatches))
            self.assertEqual(len(verified.verified_launches), 2)
            for launch in verified.verified_launches:
                target = verified.launch.resolve(launch)
                self.assertEqual((launch.block[0], target.block[0]), (128, 64))
                x, y, z = launch.grid
                self.assertEqual(
                    target.grid, (x, (y + 1) // 2 if kind == "rect" else y, z)
                )
            cases.extend(buckets)
            swaps.append(verified)
        self.assertEqual(len({s.old.name for s in swaps}), 1)
        self.assertEqual(len({s.old.func for s in swaps}), 3)
        self.assertGreaterEqual(count, len(cases))

        graphs = []
        for i in range(count):
            c = cases[i % len(cases)]
            g = torch.cuda.CUDAGraph()
            with get_registry().scope("prefill"), torch.cuda.graph(g):
                outputs = [c.call(old, j) for j in range(layers)]
                downstream = outputs[-1].neg()
            graphs.append((g, c, outputs, downstream, swaps[(i % len(cases)) // 2]))

        def check(phase, block, patched):
            for c in cases:
                c.fill(phase, block)
                c.reference(new)
            entries = {e.graph(): e for e in get_registry().entries()}
            for g, c, outputs, downstream, swap in graphs:
                nodes = driver.kernel_nodes(entries[g].template)
                fn = swap.new if patched else swap.old
                launches = [k.launch for k in nodes if k.func == fn.func]
                self.assertEqual(len(launches), layers)
                # Check the actual template independently of the inferred override.
                # Table capacity is fixed even when fill() packs 16-token chunks.
                tile = 16 if patched else 8
                grid = (c.meta.max_conv_blocks, 1, 3)
                if c.kind == "rect":
                    grid = (len(c.lens), (max(c.lens) + tile - 1) // tile, 3)
                self.assertEqual({k.grid for k in launches}, {grid})
                self.assertEqual(
                    {k.block for k in launches}, {(64 if patched else 128, 1, 1)}
                )
                c.reset()
                for dst in outputs:
                    dst.fill_(float("nan"))
                g.replay()
                for actual, expected in zip(outputs, c.expected, strict=True):
                    self.assertTrue(
                        torch.equal(
                            actual.contiguous().view(torch.uint8),
                            expected.contiguous().view(torch.uint8),
                        ),
                        (c.kind, phase),
                    )
                self.assertTrue(torch.equal(downstream, -c.expected[-1]))
                self.assertTrue(torch.equal(c.state, c.cache))

        check(0, 8, False)
        step = GraphStep()
        self.assertIs(
            step.decide(plan=PLAN, swaps=swaps[:-1]).action, GraphAction.RECAPTURE
        )
        start = time.perf_counter()
        gp = step.decide(plan=PLAN, swaps=swaps)
        self.assertIs(gp.action, GraphAction.PATCH, gp.reasons)
        receipt = step.rebuild()
        print(
            "Conv1D:",
            receipt.summary(),
            "plan + rebuild ms:",
            round((time.perf_counter() - start) * 1000, 1),
            flush=True,
        )
        try:
            self.assertEqual(
                (receipt.graphs, receipt.nodes, receipt.installed),
                (count, count * layers, 0),
            )
            # The old sequence-major table is a superset: surplus chunks early-return.
            # Native 16-token rows can also be repacked into the original padded view.
            check(1, 8, True)
            check(2, 16, True)
            with self.assertRaisesRegex(GraphUpdateRefused, "specialization"):
                step.rebuild()
        finally:
            step.undo()
        # Refill 8-token rows before launching old kernels; a 16-token table undercovers them.
        check(3, 8, False)


if __name__ == "__main__":
    unittest.main()
