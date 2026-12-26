"""Opt-in two-GPU decode replay and busy-peer checks for attention DP and EP."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang_forward_hot_reload import BUSY_REFUSAL, hot_reload_forward, restore_forward

MODEL = os.environ.get(
    "SGLANG_FORWARD_HOT_RELOAD_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"
)
MOE_MODEL = os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_MOE_MODEL")
SAMPLING = {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True}
PROMPT = "The capital of France is"

CANDIDATE = """
from pathlib import Path

import torch
import torch.distributed as dist
import sglang_forward_hot_reload as plugin
from sglang_forward_hot_reload import forward_hot_reload as runtime
from sglang.srt.runtime_context import get_parallel


def make_forward(original):
    if get_parallel().ep_size == 2:
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        if not any(
            isinstance(layer, FusedMoE) and layer.moe_ep_size == 2
            for layer in original.__self__.modules()
        ):
            raise RuntimeError("EP2 test needs a model with sharded MoE experts")

    counter = torch.zeros((), dtype=torch.int32, device="cuda")

    def forward(*args, **kwargs):
        if torch.cuda.is_current_stream_capturing():
            counter.add_(1)
        return original(*args, **kwargs)

    # Keep the counter alive after restore in this test engine only.
    def probe(scheduler, directory):
        torch.cuda.synchronize()
        rank = dist.get_rank(scheduler.tp_group.cpu_group)
        (Path(directory) / str(rank)).write_text(str(counter.item()))

    def busy_restore(scheduler):
        # The scheduler cannot advance the stream between this vote and restore.
        idle = runtime._every_rank(scheduler, scheduler.is_fully_idle())
        if all(idle):
            return
        if idle != [True, False]:
            raise AssertionError(f"unexpected idle ranks: {idle}")
        runtime.restore_forward(scheduler)
        raise AssertionError("restore succeeded while shard 1 was serving")

    runtime.test_probe = probe
    runtime.test_busy_restore = busy_restore
    plugin.RPC_METHOD_TO_HANDLER["plugin_test_probe"] = "test_probe"
    plugin.RPC_METHOD_TO_HANDLER["plugin_test_busy_restore"] = "test_busy_restore"
    return forward
"""


def _probe(engine):
    with tempfile.TemporaryDirectory() as directory:
        engine.collective_rpc("plugin_test_probe", directory=directory)
        return tuple(int((Path(directory) / str(i)).read_text()) for i in range(2))


@unittest.skipUnless(
    os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_DP_EP") == "1",
    "requires an installed plugin and two GPUs",
)
class TestAttentionDP(unittest.TestCase):
    def _check_busy_peer(self, engine):
        # Retry only when the stream finished before the scheduler received the RPC.
        for length in (512, 1024, 2048):
            stream = engine.generate(
                PROMPT,
                {**SAMPLING, "max_new_tokens": length},
                stream=True,
                routed_dp_rank=1,
            )
            try:
                next(stream)
                try:
                    engine.collective_rpc("plugin_test_busy_restore")
                except RuntimeError as exc:
                    self.assertIn(BUSY_REFUSAL, str(exc))
                    return
            finally:
                for _ in stream:
                    pass
        self.fail("no restore attempt reached shard 1 while it was serving")

    def _generate(self, engine, rank):
        self.assertTrue(engine.flush_cache().success)
        result = engine.generate(PROMPT, SAMPLING, routed_dp_rank=rank)
        self.assertEqual(len(result["output_ids"]), SAMPLING["max_new_tokens"])
        return result["output_ids"]

    def _exercise(self, model, ep_size):
        import sglang as sgl

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"SGLANG_FORWARD_HOT_RELOAD": "1"}),
            sgl.Engine(
                model_path=model,
                # Attention DP derives several TCP endpoints from the port.
                # The first engine's tokenizer can still hold them after shutdown.
                port=30000 if ep_size == 1 else 31000,
                tp_size=2,
                attn_dp_size=2,
                ep_size=ep_size,
                disable_overlap_schedule=True,
                cuda_graph_backend_prefill="disabled",
                cuda_graph_backend_decode="full",
                cuda_graph_max_bs_decode=4,
            ) as engine,
        ):
            candidate = Path(directory) / "count_replays.py"
            candidate.write_text(CANDIDATE)
            baseline = [self._generate(engine, rank) for rank in range(2)]
            result = hot_reload_forward(engine, str(candidate))
            self.assertEqual(result["attn_dp_size"], 2)
            self.assertEqual(result["ep_size"], ep_size)
            self.assertEqual(len(result["calls"]), 2)
            self.assertTrue(all(row["capture"] > 0 for row in result["calls"]))

            self._check_busy_peer(engine)

            for active in (True, False):
                if not active:
                    self.assertEqual(restore_forward(engine)["active"], "original")
                for rank, tokens in enumerate(baseline):
                    before = _probe(engine)
                    self.assertEqual(self._generate(engine, rank), tokens)
                    after = _probe(engine)
                    # Prefill emits the first token. Both TP ranks replay each decode.
                    expected = len(tokens) - 1 if active else 0
                    delta = tuple(b - a for a, b in zip(before, after))
                    self.assertEqual(delta, (expected, expected))

    def test_attention_dp(self):
        self._exercise(MODEL, ep_size=1)

    @unittest.skipUnless(MOE_MODEL, "set SGLANG_FORWARD_HOT_RELOAD_TEST_MOE_MODEL")
    def test_attention_dp_with_ep(self):
        self._exercise(MOE_MODEL, ep_size=2)
