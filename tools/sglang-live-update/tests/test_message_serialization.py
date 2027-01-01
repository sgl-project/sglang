"""Process records, plans and transaction replies must survive serialization."""

import unittest

import msgspec
from sglang_live_update.kernels import KernelBuild
from sglang_live_update.plan import FunctionPlan, Plan
from sglang_live_update.records import StageRecord
from sglang_live_update.transactions import (
    LiveUpdateReply,
    PreparedUpdate,
    RankStep,
    RankStepReply,
)

from sglang.srt.live_update.lifecycle import API_VERSION, Level, ProcessRole, Stage
from sglang.srt.live_update.manager import LiveUpdateStatus


class TestMessageSerialization(unittest.TestCase):
    def test_json_and_msgpack_round_trip(self):
        """Preserve stage observations and independent plan flags in nested replies."""
        record = StageRecord(
            pid=123,
            role=ProcessRole.RANK,
            base_digest="d0",
            capability_epoch="epoch-1",
            api_version=API_VERSION,
            coverage_complete=True,
            monitoring_gap=True,
            functions={
                "srt/models/qwen3.py::Qwen3ForCausalLM.forward": {
                    Stage.GRAPHS: ("ModelRunner.capture_bs",),
                    Stage.FWD: ("ModelRunner.forward",),
                }
            },
            code_as_data=("srt/models/qwen3.py::Qwen3ForCausalLM.forward",),
            weight_manifest_version="gen-42",
            graph_archive_digest="arch-abc",
        )
        plan = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            functions=(
                FunctionPlan(
                    function="srt/models/qwen3.py::Qwen3ForCausalLM.forward",
                    level=Level.MODEL_FORWARD,
                    stages={Stage.GRAPHS: ("ModelRunner.capture_bs",)},
                ),
            ),
            reload_weights=False,
            invalidate_graph_archive=True,
            reenter_event_loop=True,
        )
        prepared = PreparedUpdate(
            tx_id="tx1",
            base_digest="d0",
            candidate_digest="d1",
            weight_digest="w0",
            forward_digest="f1",
            plan=plan,
            loaded_kernels=("argmax_fp16",),
            kernel_builds=(KernelBuild(name="argmax_fp16", path="k.so", digest="sha"),),
        )
        reply = LiveUpdateReply(
            success=True,
            tx_id=prepared.tx_id,
            plan=plan,
            status=LiveUpdateStatus(
                tree_digest="d1",
                rollback_depth=1,
                retained_versions=2,
                loaded_kernels={"k": "sha"},
            ),
            seconds={"commit": 0.5},
        )
        snapshot_reply = RankStepReply(
            rank=0,
            pid=123,
            generation=0,
            tx_id="tx0",
            step=RankStep.SNAPSHOT,
            ok=True,
            record=record,
        )
        for obj in (record, plan, prepared, snapshot_reply, reply):
            for codec in (msgspec.json, msgspec.msgpack):
                with self.subTest(message=type(obj).__name__, codec=codec.__name__):
                    decoded = codec.decode(codec.encode(obj), type=type(obj))
                    self.assertEqual(decoded, obj)
