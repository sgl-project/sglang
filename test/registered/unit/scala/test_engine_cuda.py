# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA unit test: the SCALA engine moves the right bytes with the right order.

One synthetic two-arena token-page family. A prefill unit is driven through
the eager consumer hooks; then a decode graph is captured with the side-branch
consumers and replayed for two tokens with a fresh program each. Guards the
protocol (H2D before READY, D2H after CONSUMED, arena reuse only after
writeback) and the exact append-row writeback into canonical host rows.
"""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sglang.srt.scala.arena import ArenaTransferMachine
from sglang.srt.scala.canonical import CanonicalHostStorage
from sglang.srt.scala.engine import ScalaEngine
from sglang.srt.scala.families import (
    Ownership,
    StateFamily,
    TensorGeometry,
    Writeback,
)
from sglang.srt.scala.membership import MembershipSnapshot

LAYERS, ROWS, WIDTH, PAGE = 4, 64, 8, 4


def _mode(*, decode):
    return SimpleNamespace(
        is_decode=lambda: decode,
        is_extend=lambda: not decode,
    )


def _forward_batch(snapshot, *, decode):
    return SimpleNamespace(
        forward_mode=_mode(decode=decode),
        scala_membership=snapshot,
        mamba_cow_src_indices=None,
        mamba_track_indices=None,
        batch_size=1,
    )


def _snapshot(*, pages, rows, version, mode):
    return MembershipSnapshot(
        mode=mode,
        pages_version=version,
        pages=np.array(pages, dtype=np.int64),
        rows=np.array(rows, dtype=np.int64),
        slots_version=0,
        request_slots=np.zeros(0, dtype=np.int64),
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestEngineCUDA(unittest.TestCase):
    def setUp(self):
        from sglang.kernels.ops.kvcache.scala_transfer import (
            scala_enqueue_transfer_program,
            scala_memcpy_batch,
            scala_stream_wait_value32,
            scala_stream_write_value32,
        )

        self.device = torch.device("cuda")
        self.host = CanonicalHostStorage(
            layer_count=LAYERS, rows=ROWS, row_shape=(WIDTH,), dtype=torch.float32
        )
        # canonical value encodes (layer, row)
        for layer in range(LAYERS):
            self.host.buffer[layer] = (
                1000 * layer + torch.arange(ROWS, dtype=torch.float32)[:, None]
            ).expand(ROWS, WIDTH)
        self.arenas = [
            torch.full((ROWS, WIDTH), -1.0, device=self.device) for _ in range(2)
        ]
        family = StateFamily(
            name="kv",
            layer_ids=tuple(range(LAYERS)),
            ownership=Ownership.TOKEN_PAGES,
            writeback=Writeback.APPEND_ROWS,
            slot_base=0,
            page_size=PAGE,
            tensors=(
                TensorGeometry.from_layers(
                    host_layers=self.host.layers, arena_layers=self.arenas
                ),
            ),
        )
        self.machine = ArenaTransferMachine(
            device=self.device,
            slot_count=2,
            consumer_order=tuple(range(LAYERS)),
            slot_of_layer={layer: layer % 2 for layer in range(LAYERS)},
            state_wait=scala_stream_wait_value32,
            state_write=scala_stream_write_value32,
            enqueue_program=scala_enqueue_transfer_program,
            copy_batch=scala_memcpy_batch,
        )
        self.engine = ScalaEngine(families=(family,), machine=self.machine)

    def test_fragmented_prefill_bounds_match_checked_endpoints(self):
        from sglang.kernels.ops.kvcache.scala_transfer import endpoint_bounds

        self.engine._update_blocks(
            _snapshot(pages=[1, 4, 7], rows=[4, 5, 16, 28], version=1, mode="prefill")
        )
        for copies in self.engine._layer_copies().values():
            for src, dst, bounds in (
                (copies.h2d_sources, copies.h2d_destinations, copies.h2d_bounds),
                (copies.d2h_sources, copies.d2h_destinations, copies.d2h_bounds),
            ):
                checked, device = endpoint_bounds(src, dst)
                self.assertEqual(bounds[1], device)
                torch.testing.assert_close(bounds[0], checked)

    def test_batch_allows_shared_reads_and_checks_unsorted_writes(self):
        from sglang.kernels.ops.kvcache.scala_transfer import scala_memcpy_batch

        src, dst = self.host.layers[0], self.arenas[0]
        n = src[0].nbytes
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        def submit(offsets):
            descriptors = torch.tensor(
                [
                    [src.data_ptr() + n] * 3,
                    [dst.data_ptr() + offset for offset in offsets],
                    [n] * 3,
                ],
                dtype=torch.uint64,
            )
            scala_memcpy_batch([src] * 3, [dst] * 3, descriptors)

        with torch.cuda.stream(stream):
            submit([2 * n, 0, n])
            stream.synchronize()
            torch.testing.assert_close(dst[:3].cpu(), src[1].expand(3, -1))
            with self.assertRaisesRegex(RuntimeError, "destination intervals overlap"):
                submit([2 * n, 0, 2 * n - 1])
            with self.assertRaisesRegex(RuntimeError, "out of bounds"):
                submit([0, n, dst.nbytes - n + 1])

    def test_prefill_unit_then_two_decode_graph_replays(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            # --- prefill: event pipeline driven by the layer hooks (as at breakable
            # graph replay); pages 1,2 resident, rows 4..9 written by the chunk.
            snap = _snapshot(
                pages=[1, 2], rows=list(range(4, 10)), version=1, mode="prefill"
            )
            self.engine.begin_unit(_forward_batch(snap, decode=False))
            self.engine.launch_unit()
            for layer in range(LAYERS):
                self.engine.begin_state_consumer(layer, decode=False)
                arena = self.arenas[layer % 2]
                probe = arena[10:12].clone()  # resident rows just streamed in
                rows = torch.arange(4, 10, device=self.device)
                arena.index_copy_(
                    0,
                    rows,
                    (5000.0 + 100 * layer + rows.float())[:, None].expand(6, WIDTH),
                )
                self.engine.end_state_consumer(layer, decode=False)
                stream.synchronize()
                self.assertTrue(
                    torch.equal(probe, self.host.buffer[layer][10:12].to(self.device)),
                    f"layer {layer} H2D",
                )
            self.engine.finish_unit()
            torch.cuda.synchronize()
            for layer in range(LAYERS):
                got = self.host.buffer[layer][4:10, 0].tolist()
                self.assertEqual(
                    got,
                    [5000 + 100 * layer + row for row in range(4, 10)],
                    f"layer {layer} D2H",
                )
            self.assertEqual(self.machine.arena_state.tolist(), [0, 0])
            stats = self.engine.stats.to_dict()
            self.assertEqual(stats["prefill_programs"], 1)
            self.assertEqual(stats["prefill_h2d_bytes"], LAYERS * 2 * PAGE * WIDTH * 4)
            self.assertEqual(stats["prefill_d2h_bytes"], LAYERS * 6 * WIDTH * 4)
            side = torch.cuda.Stream()

            # --- decode graph: capture consumers once, replay with fresh programs
            row_holder = torch.zeros(1, dtype=torch.int64, device=self.device)
            graph = torch.cuda.CUDAGraph()
            side.wait_stream(stream)
            with torch.cuda.stream(side):
                with torch.cuda.graph(graph, stream=side):
                    for layer in range(LAYERS):
                        self.engine.begin_state_consumer(layer, decode=True)
                        arena = self.arenas[layer % 2]
                        arena.index_fill_(0, row_holder, 7000.0 + layer)
                        self.engine.end_state_consumer(layer, decode=True)
                    self.engine.finish_decode_graph_capture()
            stream.wait_stream(side)
            for step, row in enumerate((10, 11)):
                row_holder.fill_(row)
                snap = _snapshot(pages=[1, 2], rows=[row], version=1, mode="decode")
                self.engine.begin_unit(_forward_batch(snap, decode=True))
                self.engine.launch_unit()
                graph.replay()
                self.engine.finish_unit()
                torch.cuda.synchronize()
                for layer in range(LAYERS):
                    self.assertEqual(
                        self.host.buffer[layer][row, 0].item(), 7000.0 + layer
                    )
                    # earlier rows are intact in canonical storage
                    self.assertEqual(
                        self.host.buffer[layer][4, 0].item(), 5000 + 100 * layer + 4
                    )
            self.assertEqual(self.machine.arena_state.tolist(), [0, 0])
            stats = self.engine.stats.to_dict()
            self.assertEqual(stats["decode_programs"], 2)
            # One rebuild for the prefill unit and one for the first decode unit:
            # token-page descriptor keys are namespaced by phase so a prefill
            # subset can never stand in for the returning decode transfer. The
            # second decode unit reuses the first's block.
            self.assertEqual(stats["kv_block_rebuilds"], 2)

            # --- two more prefill units after decode: arena reuse across protocols
            for row in (12, 13):
                snap = _snapshot(pages=[1, 2, 3], rows=[row], version=2, mode="prefill")
                self.engine.begin_unit(_forward_batch(snap, decode=False))
                self.engine.launch_unit()
                for layer in range(LAYERS):
                    self.engine.begin_state_consumer(layer, decode=False)
                    self.arenas[layer % 2][row] = 9000.0 + layer
                    self.engine.end_state_consumer(layer, decode=False)
                self.engine.finish_unit()
                torch.cuda.synchronize()
                for layer in range(LAYERS):
                    self.assertEqual(
                        self.host.buffer[layer][row, 0].item(), 9000.0 + layer
                    )
            self.assertEqual(self.machine.arena_state.tolist(), [0, 0])
            self.assertEqual(self.engine.stats.to_dict()["prefill_programs"], 3)


if __name__ == "__main__":
    unittest.main()
