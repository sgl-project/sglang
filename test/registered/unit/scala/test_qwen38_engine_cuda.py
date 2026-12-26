# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA liveness and writeback gate for the Qwen3.8 hybrid topology."""

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sglang.srt.scala.build import _machine
from sglang.srt.scala.canonical import CanonicalHostStorage
from sglang.srt.scala.engine import ScalaEngine
from sglang.srt.scala.families import (
    Ownership,
    StateFamily,
    TensorGeometry,
    Writeback,
)
from sglang.srt.scala.membership import MembershipSnapshot
from sglang.srt.scala.qwen38 import (
    QWEN38_27B_GDN_LAYER_IDS,
    QWEN38_27B_GQA_LAYER_IDS,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=40, stage="base-b", runner_config="1-gpu-small")

ROWS = 8
PAGE = 2
REPLAYS = 128


def _forward_batch(snapshot):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True, is_extend=lambda: False),
        scala_membership=snapshot,
        batch_size=1,
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestQwen38EngineCUDA(CustomTestCase):
    def test_four_arena_pipeline_survives_128_queued_replays(self):
        self._check_queued_replays(2)

    def test_six_recurrent_arenas_survive_128_queued_replays(self):
        # Other tests may already have initialized CUDA with eight queues.
        # Match the server's 32-queue setup before creating the CUDA context.
        if os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS") != "32":
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    f"{type(self).__name__}.{self._testMethodName}",
                ],
                env=dict(os.environ, CUDA_DEVICE_MAX_CONNECTIONS="32"),
                check=True,
                timeout=120,
            )
            return
        self._check_queued_replays(6)

    def test_pd_slot_fence_covers_all_recurrent_layers(self):
        self._check_queued_replays(2, pd=True)

    def _check_queued_replays(self, gdn_count, *, pd=False):
        device = torch.device("cuda")

        gdn_hosts = (
            CanonicalHostStorage(
                layer_count=48, rows=ROWS, row_shape=(2,), dtype=torch.float32
            ),
            CanonicalHostStorage(
                layer_count=48, rows=ROWS, row_shape=(3,), dtype=torch.float32
            ),
        )
        gdn_arenas = tuple(
            tuple(
                torch.full((ROWS, width), -1.0, device=device) for _ in range(gdn_count)
            )
            for width in (2, 3)
        )
        gdn_zero_rows = tuple(
            torch.zeros((1, width), pin_memory=True) for width in (2, 3)
        )
        for tensor_index, host in enumerate(gdn_hosts):
            for ordinal in range(48):
                host.buffer[ordinal, 1] = 10000 * tensor_index + 100 * ordinal + 1

        gqa_hosts = (
            CanonicalHostStorage(
                layer_count=16, rows=ROWS, row_shape=(2,), dtype=torch.float32
            ),
            CanonicalHostStorage(
                layer_count=16, rows=ROWS, row_shape=(2,), dtype=torch.float32
            ),
        )
        gqa_arenas = tuple(
            tuple(torch.full((ROWS, 2), -1.0, device=device) for _ in range(2))
            for _ in range(2)
        )
        for tensor_index, host in enumerate(gqa_hosts):
            for ordinal in range(16):
                host.buffer[ordinal, 2:4] = (
                    20000 * tensor_index + 100 * ordinal + torch.arange(2)[:, None]
                )

        gdn = StateFamily(
            name="gdn",
            layer_ids=QWEN38_27B_GDN_LAYER_IDS,
            ownership=Ownership.REQUEST_SLOTS,
            writeback=Writeback.FULL_STATE,
            slot_base=0,
            arena_count=gdn_count,
            tensors=tuple(
                TensorGeometry.from_layers(
                    host_layers=host.layers,
                    arena_layers=arenas,
                    zero_rows=zeros,
                )
                for host, arenas, zeros in zip(gdn_hosts, gdn_arenas, gdn_zero_rows)
            ),
        )
        gqa = StateFamily(
            name="gqa",
            layer_ids=QWEN38_27B_GQA_LAYER_IDS,
            ownership=Ownership.TOKEN_PAGES,
            writeback=Writeback.APPEND_ROWS,
            slot_base=gdn_count,
            page_size=PAGE,
            tensors=tuple(
                TensorGeometry.from_layers(host_layers=host.layers, arena_layers=arenas)
                for host, arenas in zip(gqa_hosts, gqa_arenas)
            ),
        )
        machine = _machine((gdn, gqa), device)
        engine = ScalaEngine(families=(gdn, gqa), machine=machine)

        engine.pd_enabled = pd
        expected_slots = tuple(
            (
                gdn.slot_of_ordinal(QWEN38_27B_GDN_LAYER_IDS.index(layer_id))
                if layer_id in QWEN38_27B_GDN_LAYER_IDS
                else gqa.slot_of_ordinal(QWEN38_27B_GQA_LAYER_IDS.index(layer_id))
            )
            for layer_id in range(64)
        )
        self.assertEqual(
            tuple(machine.slot_of_layer[layer_id] for layer_id in range(64)),
            expected_slots,
        )
        self.assertEqual(machine.slot_count, gdn_count + 2)
        self.assertEqual(
            len({stream.cuda_stream for stream in machine.transfer_streams}),
            gdn_count + 2,
        )

        gdn_ordinals = {layer: i for i, layer in enumerate(gdn.layer_ids)}
        gqa_ordinals = {layer: i for i, layer in enumerate(gqa.layer_ids)}
        graph = torch.cuda.CUDAGraph()
        capture_stream = torch.cuda.Stream()
        with torch.cuda.graph(graph, stream=capture_stream):
            for layer_id in range(64):
                engine.begin_state_consumer(layer_id, decode=True)
                if layer_id in gdn_ordinals:
                    ordinal = gdn_ordinals[layer_id]
                    arena = ordinal % gdn_count
                    for tensors in gdn_arenas:
                        tensors[arena][1].add_(1)
                else:
                    ordinal = gqa_ordinals[layer_id]
                    arena = ordinal % 2
                    for tensors in gqa_arenas:
                        tensors[arena][2].add_(1)
                engine.end_state_consumer(layer_id, decode=True)
            engine.finish_decode_graph_capture()

        snapshot = MembershipSnapshot(
            mode="decode",
            pages_version=1,
            pages=np.array([1], dtype=np.int64),
            rows=np.array([2], dtype=np.int64),
            slots_version=1,
            request_slots=np.array([1], dtype=np.int64),
        )
        launch_stream = torch.cuda.Stream()
        with torch.cuda.stream(launch_stream):
            for _ in range(REPLAYS):
                engine.begin_unit(_forward_batch(snapshot))
                engine.launch_unit()
                graph.replay()
                engine.finish_unit()
        if pd:
            # Read canonical rows after only the slot fence, with no device drain.
            engine.wait_for_recurrent_slot(1)
        else:
            torch.cuda.synchronize()

        for tensor_index, host in enumerate(gdn_hosts):
            for ordinal in range(48):
                expected = 10000 * tensor_index + 100 * ordinal + 1 + REPLAYS
                self.assertTrue(torch.all(host.buffer[ordinal, 1] == expected))
                self.assertTrue(torch.all(host.buffer[ordinal, 0] == 0))
        for tensor_index, host in enumerate(gqa_hosts):
            for ordinal in range(16):
                expected = 20000 * tensor_index + 100 * ordinal + REPLAYS
                self.assertTrue(torch.all(host.buffer[ordinal, 2] == expected))
                untouched = 20000 * tensor_index + 100 * ordinal + 1
                self.assertTrue(torch.all(host.buffer[ordinal, 3] == untouched))

        self.assertEqual(machine.arena_state.tolist(), [0] * (gdn_count + 2))
        stats = engine.stats.to_dict()
        self.assertEqual(stats["decode_programs"], REPLAYS)
        self.assertEqual(stats["gdn_block_rebuilds"], 1)
        self.assertEqual(stats["gqa_block_rebuilds"], 1)


if __name__ == "__main__":
    unittest.main()
