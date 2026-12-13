"""Unit tests for unified stage/op profiling, graph-node capture, and trace metadata."""

import json
import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from sglang.srt.observability.stage_op_profiler import (
    _NULL_CONTEXT,
    STAGE_ATTENTION,
    STAGE_EXPERT_FFN,
    STAGE_MOE_FINALIZE,
    STAGE_MOE_ROUTING,
    begin_profile_trace_session,
    capture_graph_stage_map,
    clear_captured_graph_maps,
    end_profile_trace_session,
    flush_profile_trace_metadata,
    format_graph_key,
    get_captured_graph_maps,
    prof_forward_step,
    prof_graph_replay,
    prof_graph_replay_segment,
    prof_op,
    prof_stage,
    profile_recording_enabled,
    record_profile_batch_requests,
    set_record_function_override,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeGraphInspector:
    """Deterministic fake CUDA/HIP graph driver inspector for unit tests."""

    def __init__(self):
        self.active_graph: int | None = 1001
        self.nodes_by_graph: dict[int, list[int]] = {1001: []}
        self.types_by_node: dict[int, str] = {}
        self._next_node = 1

    def emit_node(self, node_type: str = "kernel") -> int:
        assert self.active_graph is not None
        nid = self._next_node
        self._next_node += 1
        self.nodes_by_graph.setdefault(self.active_graph, []).append(nid)
        self.types_by_node[nid] = node_type
        return nid

    def switch_segment(self, raw_graph: int) -> None:
        self.active_graph = raw_graph
        self.nodes_by_graph.setdefault(raw_graph, [])

    def current_capturing_graph(self, stream_handle=None):
        return self.active_graph

    def graph_nodes(self, raw_graph: int) -> list[int]:
        return list(self.nodes_by_graph.get(raw_graph, []))

    def node_type(self, node_handle: int) -> str:
        return self.types_by_node.get(node_handle, "other")


class _FakeTorchProfiler:
    def __init__(self):
        self.metadata_json: dict[str, str] = {}

    def add_metadata_json(self, key: str, value: str) -> None:
        self.metadata_json[key] = value


class TestStageOpProfiler(unittest.TestCase):
    def setUp(self):
        end_profile_trace_session()
        clear_captured_graph_maps()
        set_record_function_override(None)

    def tearDown(self):
        end_profile_trace_session()
        clear_captured_graph_maps()
        set_record_function_override(None)

    def test_inactive_fast_path_returns_null_singleton(self):
        self.assertFalse(profile_recording_enabled())
        self.assertIs(prof_stage(STAGE_ATTENTION, layer_id=0), _NULL_CONTEXT)
        self.assertIs(
            prof_op(STAGE_ATTENTION, "qkv_projection", layer_id=0), _NULL_CONTEXT
        )

    def test_lexical_record_function_nesting_during_active_session(self):
        events: list[tuple[str, str]] = []

        @contextmanager
        def fake_rf(label: str):
            events.append(("enter", label))
            try:
                yield
            finally:
                events.append(("exit", label))

        set_record_function_override(fake_rf)
        begin_profile_trace_session()

        with prof_stage(STAGE_ATTENTION, layer_id=3):
            with prof_op(STAGE_ATTENTION, "qkv_projection", layer_id=3):
                pass
            with prof_op(STAGE_ATTENTION, "radix_attention", layer_id=3):
                pass

        self.assertEqual(
            events,
            [
                ("enter", "sglang.stage[stage=attention layer=3]"),
                ("enter", "sglang.op[stage=attention op=qkv_projection layer=3]"),
                ("exit", "sglang.op[stage=attention op=qkv_projection layer=3]"),
                ("enter", "sglang.op[stage=attention op=radix_attention layer=3]"),
                ("exit", "sglang.op[stage=attention op=radix_attention layer=3]"),
                ("exit", "sglang.stage[stage=attention layer=3]"),
            ],
        )

    def test_duplicate_nested_stage_is_deduplicated_and_propagates_layer_id(self):
        events: list[tuple[str, str]] = []

        @contextmanager
        def fake_rf(label: str):
            events.append(("enter", label))
            try:
                yield
            finally:
                events.append(("exit", label))

        set_record_function_override(fake_rf)
        begin_profile_trace_session()

        with prof_stage(STAGE_MOE_ROUTING, layer_id=5):
            # Nested same-stage scope is deduplicated
            nested = prof_stage(STAGE_MOE_ROUTING, layer_id=5)
            self.assertIs(nested, _NULL_CONTEXT)
            with nested:
                # Op omitting layer_id inherits layer=5 from active thread stage
                with prof_op(STAGE_MOE_ROUTING, "pre_ffn_norm"):
                    pass

        self.assertEqual(
            events,
            [
                ("enter", "sglang.stage[stage=moe_routing layer=5]"),
                ("enter", "sglang.op[stage=moe_routing op=pre_ffn_norm layer=5]"),
                ("exit", "sglang.op[stage=moe_routing op=pre_ffn_norm layer=5]"),
                ("exit", "sglang.stage[stage=moe_routing layer=5]"),
            ],
        )

    def test_graph_capture_maps_nested_scopes_and_non_gpu_nodes(self):
        inspector = _FakeGraphInspector()
        with capture_graph_stage_map("DecodeRunner:bs=64", inspector=inspector):
            # Unscoped preamble node (e.g. stream wait event)
            inspector.emit_node("event_wait")
            with prof_stage(STAGE_ATTENTION, layer_id=0):
                # Stage-level kernel before inner op opens
                inspector.emit_node("kernel")
                # Inner op without explicit layer_id inherits layer=0 from enclosing stage
                with prof_op(STAGE_ATTENTION, "qkv_projection"):
                    inspector.emit_node("kernel")
                    inspector.emit_node("memcpy")
                # Stage-level kernel after inner op closes
                inspector.emit_node("kernel")
            # Multi-stream MoE style sequence
            with prof_op(STAGE_MOE_ROUTING, "router_fc", layer_id=0):
                inspector.emit_node("kernel")
            with prof_op(STAGE_EXPERT_FFN, "routed_experts", layer_id=0):
                inspector.emit_node("kernel")
            with prof_op(STAGE_EXPERT_FFN, "shared_experts", layer_id=0):
                inspector.emit_node("kernel")
                inspector.emit_node("event_record")
            with prof_op(STAGE_MOE_FINALIZE, "combine", layer_id=0):
                inspector.emit_node("kernel")

        maps = get_captured_graph_maps()
        self.assertIn("DecodeRunner:bs=64", maps)
        nodes = maps["DecodeRunner:bs=64"]
        self.assertEqual(len(nodes), 10)

        # idx=0 is non-GPU event_wait -> no gpu_idx
        self.assertEqual(nodes[0], {"idx": 0, "type": "event_wait"})
        # idx=1 is stage-level kernel -> gpu_idx=0
        self.assertEqual(
            nodes[1],
            {
                "idx": 1,
                "gpu_idx": 0,
                "type": "kernel",
                "stage": "attention",
                "layer": 0,
            },
        )
        # idx=2, 3 are qkv_projection -> gpu_idx=1, 2 with inherited layer=0
        self.assertEqual(
            nodes[2],
            {
                "idx": 2,
                "gpu_idx": 1,
                "type": "kernel",
                "stage": "attention",
                "op": "qkv_projection",
                "layer": 0,
            },
        )
        self.assertEqual(
            nodes[3],
            {
                "idx": 3,
                "gpu_idx": 2,
                "type": "memcpy",
                "stage": "attention",
                "op": "qkv_projection",
                "layer": 0,
            },
        )
        # idx=4 returns to enclosing attention stage -> gpu_idx=3
        self.assertEqual(
            nodes[4],
            {
                "idx": 4,
                "gpu_idx": 3,
                "type": "kernel",
                "stage": "attention",
                "layer": 0,
            },
        )
        # idx=8 is event_record (no gpu_idx), idx=9 is combine -> gpu_idx=7
        self.assertNotIn("gpu_idx", nodes[8])
        self.assertEqual(
            nodes[9],
            {
                "idx": 9,
                "gpu_idx": 7,
                "type": "kernel",
                "stage": "moe_finalize",
                "op": "combine",
                "layer": 0,
            },
        )

    def test_multi_segment_breakable_graph_capture_and_replay_labels(self):
        inspector = _FakeGraphInspector()
        with capture_graph_stage_map("BreakablePrefill:toks=512", inspector=inspector):
            with prof_op(STAGE_ATTENTION, "qkv_projection", layer_id=0):
                inspector.emit_node("kernel")
            # Simulate eager attention break followed by segment 1
            inspector.switch_segment(1002)
            with prof_op(STAGE_ATTENTION, "o_projection", layer_id=0):
                inspector.emit_node("kernel")

        nodes = get_captured_graph_maps()["BreakablePrefill:toks=512"]
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[0]["seg"], 0)
        self.assertEqual(nodes[0]["op"], "qkv_projection")
        self.assertEqual(nodes[1]["seg"], 1)
        self.assertEqual(nodes[1]["op"], "o_projection")

        labels: list[str] = []

        @contextmanager
        def fake_rf(label: str):
            labels.append(label)
            yield

        set_record_function_override(fake_rf)
        begin_profile_trace_session()
        with prof_graph_replay("BreakablePrefill:toks=512"):
            with prof_graph_replay_segment(0):
                pass
            with prof_graph_replay_segment(1):
                pass

        self.assertEqual(
            labels,
            [
                "sglang.graph_replay[key=BreakablePrefill:toks=512]",
                "sglang.graph_replay[key=BreakablePrefill:toks=512 seg=0]",
                "sglang.graph_replay[key=BreakablePrefill:toks=512 seg=1]",
            ],
        )

    def test_profile_session_correlates_requests_steps_and_used_graphs(self):
        inspector = _FakeGraphInspector()
        with capture_graph_stage_map("DecodeCudaGraphRunner:bs=2", inspector=inspector):
            with prof_op(STAGE_ATTENTION, "qkv_projection", layer_id=0):
                inspector.emit_node("kernel")
        with capture_graph_stage_map("DecodeCudaGraphRunner:bs=4", inspector=inspector):
            with prof_op(STAGE_ATTENTION, "qkv_projection", layer_id=0):
                inspector.emit_node("kernel")

        begin_profile_trace_session()

        req_a = SimpleNamespace(
            rid="rid_a",
            external_request_id="client_uuid_a",
            response_id="rid_a",
            trace_id="0123456789abcdef0123456789abcdef",
            origin_input_ids=[1, 2, 3, 4, 5],
            prefix_indices=[1, 2],
            output_ids=[10],
            finished_reason=None,
        )
        req_b = SimpleNamespace(
            rid="msg_anthropic_b",
            external_request_id=None,
            response_id="msg_anthropic_b",
            trace_id=None,
            origin_input_ids=[7, 8, 9],
            prefix_indices=[],
            output_ids=[],
            finished_reason=None,
        )
        sched_batch = SimpleNamespace(reqs=[req_a, req_b])
        record_profile_batch_requests(sched_batch)

        # Step 1: EXTEND for req_b
        fb_extend = SimpleNamespace(
            forward_mode=SimpleNamespace(name="EXTEND"),
            batch_size=1,
            extend_num_tokens=3,
            rids=["msg_anthropic_b"],
            extend_seq_lens_cpu=[3],
            extend_prefix_lens_cpu=[0],
            seq_lens_cpu=[3],
            spec_info=None,
        )
        with prof_forward_step(forward_id=10, forward_batch=fb_extend):
            pass

        # Step 2: DECODE for [req_a, req_b] using bs=2 CUDA graph
        req_a.output_ids.append(11)
        req_b.output_ids.append(21)
        req_a.finished_reason = SimpleNamespace(type="stop")
        fb_decode = SimpleNamespace(
            forward_mode=SimpleNamespace(name="DECODE"),
            batch_size=2,
            extend_num_tokens=None,
            rids=["rid_a", "msg_anthropic_b"],
            extend_seq_lens_cpu=None,
            extend_prefix_lens_cpu=None,
            seq_lens_cpu=[7, 4],
            spec_info=None,
        )
        with prof_forward_step(forward_id=11, forward_batch=fb_decode):
            with prof_graph_replay("DecodeCudaGraphRunner:bs=2"):
                pass

        fake_prof = _FakeTorchProfiler()
        flush_profile_trace_metadata(fake_prof)
        self.assertFalse(profile_recording_enabled())

        requests_meta = json.loads(fake_prof.metadata_json["sglang_requests"])
        steps_meta = json.loads(fake_prof.metadata_json["sglang_steps"])
        graph_meta = json.loads(fake_prof.metadata_json["sglang_graph_map"])

        by_rid = {r["rid"]: r for r in requests_meta}
        self.assertEqual(
            by_rid["rid_a"],
            {
                "rid": "rid_a",
                "request_id": "client_uuid_a",
                "response_id": "rid_a",
                "trace_id": "0123456789abcdef0123456789abcdef",
                "prompt_tokens": 5,
                "cached_tokens": 2,
                "completion_tokens": 2,
                "finish_reason": "stop",
            },
        )
        # req_b had no client x-request-id -> server_request_id == response_id
        self.assertEqual(
            by_rid["msg_anthropic_b"],
            {
                "rid": "msg_anthropic_b",
                "request_id": "msg_anthropic_b",
                "server_request_id": "msg_anthropic_b",
                "response_id": "msg_anthropic_b",
                "prompt_tokens": 3,
                "cached_tokens": 0,
                "completion_tokens": 1,
            },
        )

        self.assertEqual(
            steps_meta,
            [
                {
                    "forward_id": 10,
                    "stage": "EXTEND",
                    "bs": 1,
                    "toks": 3,
                    "reqs": [{"rid": "msg_anthropic_b", "n_q": 3, "n_kv": 3}],
                },
                {
                    "forward_id": 11,
                    "stage": "DECODE",
                    "bs": 2,
                    "graph_key": "DecodeCudaGraphRunner:bs=2",
                    "reqs": [
                        {"rid": "rid_a", "n_q": 1, "n_kv": 7},
                        {"rid": "msg_anthropic_b", "n_q": 1, "n_kv": 4},
                    ],
                },
            ],
        )

        # Only the bs=2 graph that actually ran in the session is exported
        self.assertEqual(list(graph_meta.keys()), ["DecodeCudaGraphRunner:bs=2"])

    def test_format_graph_key_distinguishes_draft_worker(self):
        target_runner = SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=False)
        )
        draft_runner = SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=True)
        )
        self.assertEqual(
            format_graph_key(target_runner, "bs=8"), "SimpleNamespace:bs=8"
        )
        self.assertEqual(
            format_graph_key(draft_runner, "bs=8"), "SimpleNamespace:draft:bs=8"
        )

    def test_step_span_includes_forward_id_when_profiling_active(self):
        # Verify the step_span contract without importing GPU-only modules:
        # forward_id is appended automatically when profile_recording_enabled() is True
        # and omitted by default when inactive.
        def build_label(stage: str, bs: int, forward_id: int, detailed: bool = False):
            base = f"step[{stage} bs={bs}"
            if detailed or profile_recording_enabled():
                base = f"{base} forward_id={forward_id}"
            return f"{base}]"

        self.assertEqual(build_label("DECODE", 64, 7), "step[DECODE bs=64]")
        begin_profile_trace_session()
        self.assertEqual(
            build_label("DECODE", 64, 7), "step[DECODE bs=64 forward_id=7]"
        )


if __name__ == "__main__":
    unittest.main()
