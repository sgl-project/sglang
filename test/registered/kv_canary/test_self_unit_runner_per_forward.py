from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag, VerifyPlan
from sglang.kernels.ops.kv_canary.write import WritePlan
from sglang.srt.kv_canary import endpoint as endpoint_module
from sglang.srt.kv_canary.api import _attach_to_model_runner
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.expected_inputs import ExpectedInputs
from sglang.srt.kv_canary.runner import kernel_launcher as kernel_launcher_module
from sglang.srt.kv_canary.single_forward_manager import manager as manager_module
from sglang.srt.kv_canary.state import ViolationLog
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner_utils.shared_read_event import (
    maybe_publish_prefill_shared_read_done,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.fixtures import (
    bind_iteration,
    make_band,
    make_forward_batch,
    make_req_to_token_pool,
)
from sglang.test.kv_canary.runner_test_base import (
    CanaryManagerTestCase,
    RecordingEndpoint,
    make_config,
    make_manager,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=45, suite="extra-a-test-1-gpu-small-amd")


class TestManagerPerForward(CanaryManagerTestCase):
    def test_per_forward_orchestrates_plan_head_tail(self) -> None:
        """Verify per-forward execution launches plan, head/tail verify kernels, and write kernels in order."""
        calls: list[object] = []
        with (
            patch.object(
                manager_module,
                "invoke_plan",
                lambda **kwargs: calls.append("plan") or kwargs["verify_plan"],
            ),
            patch.object(
                endpoint_module,
                "launch_canary_verify_kernel",
                lambda **kwargs: calls.append(
                    ("verify", kwargs["context"].kernel_kind.name)
                ),
            ),
            patch.object(
                endpoint_module,
                "launch_canary_write_kernel",
                lambda **kwargs: calls.append(
                    ("write", kwargs["context"].kernel_kind.name)
                ),
            ),
        ):
            manager = make_manager(device=self.device)
            forward_batch = make_forward_batch(self.device)
            with manager.with_ops_outside_graph(
                single_forward_indices=[0],
                maybe_inaccurate_forward_batch=forward_batch,
            ):
                with manager.with_active_single_forward_manager(0):
                    pre_ops_output = manager.pre_ops_maybe_inside_graph(forward_batch)
                    manager.post_ops_maybe_inside_graph(forward_batch, pre_ops_output)

        self.assertEqual(calls[0], "plan")
        self.assertTrue(
            any(
                call[0] == "verify" and "HEAD" in call[1]
                for call in calls[1:]
                if isinstance(call, tuple)
            )
        )
        self.assertTrue(
            any(
                call[0] == "verify" and "TAIL" in call[1]
                for call in calls[1:]
                if isinstance(call, tuple)
            )
        )


class TestTailReadsTheResolvedRows(CanaryManagerTestCase):
    def test_a_window_table_rewritten_mid_forward_does_not_move_the_tail(self) -> None:
        """The tail seals the same window rows even after the scheduler reuses its map."""
        table = torch.arange(16, dtype=torch.int64, device=self.device) + 100
        band = make_band(device=self.device, kind=PoolKind.SWA, id_table=table)
        written_rows: list[torch.Tensor] = []

        def resolve(**kwargs):
            kwargs["write_rows"].copy_(kwargs["rows"].stores)
            return kwargs["verify_plan"]

        with (
            patch.object(manager_module, "invoke_plan", resolve),
            patch.object(
                endpoint_module,
                "launch_canary_write_kernel",
                lambda **kwargs: written_rows.append(kwargs["out_cache_loc"].clone()),
            ),
        ):
            manager = make_manager(device=self.device, group=band)
            forward_batch = make_forward_batch(
                self.device,
                out_cache_loc=torch.tensor(
                    [3, 5], dtype=torch.int64, device=self.device
                ),
            )
            with manager.with_ops_outside_graph(
                single_forward_indices=[0],
                maybe_inaccurate_forward_batch=forward_batch,
            ):
                with manager.with_active_single_forward_manager(0):
                    pre_ops_output = manager.pre_ops_maybe_inside_graph(forward_batch)
                    table.zero_()
                    manager.post_ops_maybe_inside_graph(forward_batch, pre_ops_output)

        head_rows, tail_rows = written_rows
        self.assertEqual(head_rows.tolist(), [103, 105])
        self.assertEqual(tail_rows.tolist(), [103, 105])

    def test_input_ids_rewritten_by_the_forward_do_not_reach_the_tail(self) -> None:
        """A multimodal forward replaces its placeholder ids in place; the tail
        must seal against the ids the head stamped, or every such row is
        reported as a token mismatch."""
        sealed_inputs: list[torch.Tensor] = []
        with patch.object(
            endpoint_module,
            "launch_canary_write_kernel",
            lambda **kwargs: sealed_inputs.append(kwargs["input_ids"].clone()),
        ):
            manager = make_manager(device=self.device)
            forward_batch = make_forward_batch(
                self.device,
                input_ids=torch.tensor([7, 9], dtype=torch.int64, device=self.device),
            )
            with manager.with_ops_outside_graph(
                single_forward_indices=[0],
                maybe_inaccurate_forward_batch=forward_batch,
            ):
                with manager.with_active_single_forward_manager(0):
                    pre_ops_output = manager.pre_ops_maybe_inside_graph(forward_batch)
                    forward_batch.input_ids.fill_(5)
                    manager.post_ops_maybe_inside_graph(forward_batch, pre_ops_output)

        head_inputs, tail_inputs = sealed_inputs
        self.assertEqual(head_inputs.tolist(), [7, 9])
        self.assertEqual(tail_inputs.tolist(), [7, 9])


_REQ_ROW = 1
_A_PROMPT_ROWS = (5, 6, 7)
_A_NEW_ROW = 8
# What the scheduler writes into the request row once it hands it to request B.
_B_ROWS = (9, 10, 11, 12)
# About 0.1 s at 2 GHz: the scheduler's write after the fence lands in it.
_HOLD_CYCLES = 200_000_000


class _Model:
    def forward(self, input_ids, positions, forward_batch):
        return SimpleNamespace(auxiliary_device_output=None)


def _request_a_batch(*, mode: ForwardMode, prefix_len: int, rows, tokens):
    device = torch.device("cuda")
    num_tokens = len(rows)
    extend = mode.is_extend()
    return ForwardBatch(
        forward_mode=mode,
        batch_size=1,
        input_ids=torch.tensor(tokens, dtype=torch.int64, device=device),
        req_pool_indices=torch.tensor([_REQ_ROW], dtype=torch.int64, device=device),
        seq_lens=torch.tensor([prefix_len + num_tokens], device=device),
        out_cache_loc=torch.tensor(rows, dtype=torch.int64, device=device),
        seq_lens_sum=prefix_len + num_tokens,
        positions=torch.arange(
            prefix_len, prefix_len + num_tokens, dtype=torch.int64, device=device
        ),
        extend_prefix_lens=(
            torch.tensor([prefix_len], device=device) if extend else None
        ),
        extend_seq_lens=torch.tensor([num_tokens], device=device) if extend else None,
        sampling_info=SimpleNamespace(
            temperatures=torch.ones(1, dtype=torch.float32, device=device),
            top_ps=torch.ones(1, dtype=torch.float32, device=device),
            top_ks=torch.ones(1, dtype=torch.int32, device=device),
            min_ps=torch.zeros(1, dtype=torch.float32, device=device),
        ),
    )


class _RequestA:
    """A canary on real kernels, wired into a model runner as install_canary
    wires it, after request A's prompt went through one forward."""

    def __init__(self, *, info: bool = True) -> None:
        device = torch.device("cuda")
        self.band = make_band(device=device, num_slots=16)
        self.pool = make_req_to_token_pool(device=device, max_reqs=4, max_seq_len=8)
        self.manager = make_manager(
            device=device,
            config=make_config(
                mode=CanaryMode.LOG, enable_verify_token_assert=False, enable_info=info
            ),
            group=self.band,
            req_pool=self.pool,
        )
        self.model_runner = SimpleNamespace(
            model=_Model(),
            capture_head_hooks=[],
            canary_manager=self.manager,
            shared_read_done_event=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            attn_backend=None,
            kv_offload_fenced_on_forward_stream=False,
        )
        _attach_to_model_runner(model_runner=self.model_runner, manager=self.manager)
        self.pool.req_to_token[_REQ_ROW, :4] = torch.tensor(
            (*_A_PROMPT_ROWS, _A_NEW_ROW), dtype=torch.int32
        )
        self._b_rows = torch.tensor(_B_ROWS, dtype=torch.int32, device=device)
        prompt = _request_a_batch(
            mode=ForwardMode.EXTEND, prefix_len=0, rows=_A_PROMPT_ROWS, tokens=(1, 2, 3)
        )
        bind_iteration(prompt, self.pool.req_to_token)
        with self.forward(prompt):
            self.run_model(prompt)

    def next_token_batch(self, mode: ForwardMode) -> ForwardBatch:
        batch = _request_a_batch(
            mode=mode, prefix_len=3, rows=(_A_NEW_ROW,), tokens=(4,)
        )
        bind_iteration(batch, self.pool.req_to_token)
        return batch

    @contextlib.contextmanager
    def forward(self, batch: ForwardBatch):
        with (
            self.manager.with_ops_outside_graph(
                single_forward_indices=[0], maybe_inaccurate_forward_batch=batch
            ),
            self.manager.with_active_single_forward_manager(0),
        ):
            yield

    def run_model(self, batch: ForwardBatch) -> None:
        self.model_runner.model.forward(batch.input_ids, batch.positions, batch)

    def give_its_row_to_request_b(self) -> None:
        self.pool.req_to_token[_REQ_ROW, :4].copy_(self._b_rows)

    def sample(self, batch: ForwardBatch) -> torch.Tensor | None:
        logits_output = SimpleNamespace(auxiliary_device_output=None)
        self.manager.on_sampled(
            logits_output=logits_output,
            forward_batch=batch,
            next_token_ids=torch.tensor([5], device=batch.input_ids.device),
        )
        if logits_output.auxiliary_device_output is None:
            return None
        return logits_output.auxiliary_device_output.values

    def report(self, canary_info: torch.Tensor | None):
        """What the forward's tail and sampling left: the violation count, the
        label rows and the canary info."""
        torch.cuda.synchronize()
        violations = self.manager._device_state.violation_log.violation_write_index
        return (
            int(violations.item()),
            self.band.labels.clone(),
            None if canary_info is None else canary_info.clone(),
        )


class _RewriteAtFence:
    """A read-done event at whose firing the scheduler rewrites the row."""

    def __init__(self, rewrite) -> None:
        self._rewrite = rewrite

    def record(self) -> None:
        self._rewrite()


@unittest.skipUnless(torch.cuda.is_available(), "real canary kernels")
class TestHeldForwardKeepsTheOriginalRows(CustomTestCase):
    """Once a forward's read-done event fires, the scheduler may give the
    forward's request row to another request. On every publication path the
    canary resolves before that event: the forward, held after it, still
    checks, seals and reports the original request's rows, exactly as an
    undisturbed forward does."""

    def setUp(self) -> None:
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _prefill(self, *, rewrite: bool, canary_batch_known: bool):
        """A's next token as an extend, its read end published pre-replay by
        the helper the eager and prefill-graph runners call."""
        request = _RequestA()
        batch = request.next_token_batch(ForwardMode.EXTEND)
        event = _RewriteAtFence(
            request.give_its_row_to_request_b if rewrite else lambda: None
        )
        with request.forward(batch):
            maybe_publish_prefill_shared_read_done(
                request.model_runner,
                SharedReadEnds.PRE_REPLAY,
                SimpleNamespace(Event=lambda: event),
                canary_batch=batch if canary_batch_known else None,
            )
            published = request.model_runner.shared_read_done_event
            request.run_model(batch)
            canary_info = request.sample(batch)
        if rewrite and published is None:
            # The whole-forward barrier lets the scheduler write only now.
            request.give_its_row_to_request_b()
        return published, request.report(canary_info)

    def _decode_graph(self, *, rewrite: bool, info: bool = True):
        """A's next token replayed from a decode graph captured in the order of
        ``DecodeCudaGraphRunner.capture_one_shape``, held after its marker."""
        request = _RequestA(info=info)
        batch = request.next_token_batch(ForwardMode.DECODE)
        runner = SimpleNamespace(
            _canary_reads_after_marker=False,
            backend=SimpleNamespace(supports_shared_read_events=True),
        )
        runner.device_module = torch.cuda
        runner.model_runner = request.model_runner
        runner.in_graph_metadata_prep_done = None
        graph = torch.cuda.CUDAGraph()
        with (
            request.manager.with_active_single_forward_manager(0),
            torch.cuda.graph(graph),
        ):
            for capture_hook in request.model_runner.capture_head_hooks:
                capture_hook(runner, batch)
            request.manager.resolve(batch)
            DecodeCudaGraphRunner._record_in_graph_metadata_prep_done(runner)
            torch.cuda._sleep(_HOLD_CYCLES)
            request.run_model(batch)

        declares_in_replay = SimpleNamespace(
            shared_read_ends=lambda mode: SharedReadEnds.IN_REPLAY
        )
        with request.forward(batch):
            read_ends = DecodeCudaGraphRunner._resolve_shared_read_ends(
                runner, declares_in_replay, ForwardMode.DECODE
            )
            graph.replay()
            DecodeCudaGraphRunner._publish_read_done(runner, in_graph=True)
            published = request.model_runner.shared_read_done_event
            if rewrite:
                scheduler_stream = torch.cuda.Stream()
                scheduler_stream.wait_event(published)
                with torch.cuda.stream(scheduler_stream):
                    request.give_its_row_to_request_b()
            canary_info = request.sample(batch)
        return read_ends, published, runner, request.report(canary_info)

    def _staged_draft(self, *, rewrite: bool):
        """Run the final staged step with a real capture and a held model.
        The draft's read marker must replace the earlier target marker."""
        from sglang.srt.model_executor.runner_utils.shared_read_event import (
            make_external_event,
        )
        from sglang.srt.speculative import (
            multi_layer_eagle_draft_extend_cuda_graph_runner as draft_graph,
        )
        from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
            MultiLayerEagleDraftWorker,
        )

        request = _RequestA()
        batch = request.next_token_batch(ForwardMode.DECODE)
        batch.spec_info = SimpleNamespace(hidden_states=None)
        batch.dp_padding_mode = SimpleNamespace(is_max_len=lambda: False)
        marker = make_external_event(torch.cuda)
        if marker is None:
            self.skipTest("requires CUDA graph external events")

        @contextlib.contextmanager
        def hold_after_marker():
            torch.cuda._sleep(_HOLD_CYCLES)
            yield

        runner = SimpleNamespace(
            model_runner=request.model_runner,
            canary_read_done=marker,
            buffers=SimpleNamespace(draft_probs=None),
            model_context=hold_after_marker,
            eagle_worker=SimpleNamespace(chain_mtp_hidden_states=False),
            _compute_topk=lambda ret, bs: None,
        )
        target = SimpleNamespace(shared_read_done_event=torch.cuda.Event())
        worker = SimpleNamespace(
            target_worker=SimpleNamespace(model_runner=target),
            draft_runner_list=[request.model_runner],
            cuda_graph_runner_for_draft_extend=SimpleNamespace(runners=[runner]),
        )
        graph = torch.cuda.CUDAGraph()
        with (
            patch.object(draft_graph, "set_dp_buffer_len"),
            patch.object(draft_graph, "set_is_extend_in_batch"),
            request.manager.with_active_single_forward_manager(0),
            torch.cuda.graph(graph),
        ):
            draft_graph.MultiLayerEagleDraftExtendCudaGraphRunner._run_step_body(
                runner, batch, num_tokens=1, bs=1
            )
        with request.forward(batch):
            target.shared_read_done_event.record()
            graph.replay()
            MultiLayerEagleDraftWorker._finish_staged_reads(worker)
            self.assertIs(target.shared_read_done_event, marker)
            if rewrite:
                scheduler = torch.cuda.Stream()
                scheduler.wait_event(marker)
                with torch.cuda.stream(scheduler):
                    request.give_its_row_to_request_b()
            info = request.sample(batch)
        return request.report(info)

    def test_staged_draft_fence(self) -> None:
        self._assert_same_report(
            self._staged_draft(rewrite=True), self._staged_draft(rewrite=False)
        )

    def _assert_same_report(self, held, undisturbed) -> None:
        held_violations, held_labels, held_info = held
        violations, labels, info = undisturbed
        self.assertEqual((held_violations, violations), (0, 0))
        self.assertTrue(labels[_A_NEW_ROW].any())
        self.assertTrue(torch.equal(held_labels, labels))
        if info is None:
            self.assertIsNone(held_info)
        else:
            self.assertTrue(torch.equal(held_info, info))

    def test_pre_replay_fence(self) -> None:
        published, held = self._prefill(rewrite=True, canary_batch_known=True)
        self.assertIsInstance(published, _RewriteAtFence)
        _, undisturbed = self._prefill(rewrite=False, canary_batch_known=True)
        self._assert_same_report(held, undisturbed)

    @unittest.skipIf(is_hip(), "no external events to mark a read end in a graph")
    def test_in_replay_fence(self) -> None:
        for info in (False, True):
            with self.subTest(info=info):
                read_ends, published, runner, held = self._decode_graph(
                    rewrite=True, info=info
                )
                self.assertIs(read_ends, SharedReadEnds.IN_REPLAY)
                self.assertIs(published, runner.in_graph_metadata_prep_done)
                *_, undisturbed = self._decode_graph(rewrite=False, info=info)
                self.assertEqual(held[-1] is not None, info)
                self._assert_same_report(held, undisturbed)

    def test_coarse_barrier_without_the_forward_batch(self) -> None:
        published, held = self._prefill(rewrite=True, canary_batch_known=False)
        self.assertIsNone(published)
        _, undisturbed = self._prefill(rewrite=False, canary_batch_known=False)
        self._assert_same_report(held, undisturbed)


class TestLaunchEndpointsPerForward(CanaryManagerTestCase):
    def test_launch_endpoints_per_forward_keeps_padded_token_tensors(self) -> None:
        """Verify endpoint launch preserves contiguous int64 tensor shapes/values through the canonicalizer."""
        group = make_band(device=self.device)
        endpoint = RecordingEndpoint(kernel_kind=CanaryLaunchTag.HEAD_FULL)
        forward_batch = make_forward_batch(self.device, bs=1, seq_lens_list=(1,))
        forward_batch.input_ids = torch.tensor(
            [101, 0, 0], dtype=torch.int64, device=self.device
        )
        forward_batch.positions = torch.tensor(
            [10, 0, 0], dtype=torch.int64, device=self.device
        )
        forward_batch.out_cache_loc = torch.tensor(
            [7, 0, 0], dtype=torch.int64, device=self.device
        )
        forward_batch.global_num_token_non_padded_cpu = 1

        inputs = kernel_launcher_module.forward_inputs(forward_batch)
        kernel_launcher_module.launch_endpoints_per_forward(
            endpoints=(endpoint,),
            group=group,
            tag_filter=lambda tag: True,
            verify_plan=VerifyPlan.allocate(verify_capacity=1, device=self.device),
            write_plan=WritePlan.allocate(write_req_capacity=1, device=self.device),
            write_rows=inputs.out_cache_loc,
            inputs=inputs,
            expected_inputs=ExpectedInputs.allocate(capacity=3, device=self.device),
            violation_log=ViolationLog.allocate(ring_capacity=2, device=self.device),
            real_kv_hash_mode=RealKvHashMode.NONE,
            enable_write_input_assert=False,
            enable_verify_token_assert=False,
        )

        self.assertEqual(len(endpoint.calls), 1)
        call = endpoint.calls[0]
        self.assertTrue(
            torch.equal(
                call["input_ids"],
                torch.tensor([101, 0, 0], dtype=torch.int64, device=self.device),
            )
        )
        self.assertTrue(
            torch.equal(
                call["positions"],
                torch.tensor([10, 0, 0], dtype=torch.int64, device=self.device),
            )
        )
        self.assertTrue(
            torch.equal(
                call["write_rows"],
                torch.tensor([7, 0, 0], dtype=torch.int64, device=self.device),
            )
        )

    def test_launch_endpoints_per_forward_promotes_int32_boundary_tensors_to_int64(
        self,
    ) -> None:
        """Verify int32 boundary tensors are promoted to int64 at the launch boundary."""
        group = make_band(device=self.device)
        endpoint = RecordingEndpoint(kernel_kind=CanaryLaunchTag.HEAD_FULL)
        forward_batch = make_forward_batch(self.device, bs=1, seq_lens_list=(1,))
        forward_batch.input_ids = torch.tensor(
            [101], dtype=torch.int32, device=self.device
        )
        forward_batch.positions = torch.tensor(
            [10], dtype=torch.int32, device=self.device
        )
        forward_batch.out_cache_loc = torch.tensor(
            [7], dtype=torch.int32, device=self.device
        )
        forward_batch.global_num_token_non_padded_cpu = 1

        inputs = kernel_launcher_module.forward_inputs(forward_batch)
        kernel_launcher_module.launch_endpoints_per_forward(
            endpoints=(endpoint,),
            group=group,
            tag_filter=lambda tag: True,
            verify_plan=VerifyPlan.allocate(verify_capacity=1, device=self.device),
            write_plan=WritePlan.allocate(write_req_capacity=1, device=self.device),
            write_rows=inputs.out_cache_loc,
            inputs=inputs,
            expected_inputs=ExpectedInputs.allocate(capacity=1, device=self.device),
            violation_log=ViolationLog.allocate(ring_capacity=2, device=self.device),
            real_kv_hash_mode=RealKvHashMode.NONE,
            enable_write_input_assert=False,
            enable_verify_token_assert=False,
        )

        self.assertEqual(len(endpoint.calls), 1)
        call = endpoint.calls[0]
        self.assertEqual(call["input_ids"].dtype, torch.int64)
        self.assertEqual(call["positions"].dtype, torch.int64)
        self.assertEqual(call["write_rows"].dtype, torch.int64)

    def test_launch_endpoints_per_forward_propagates_enable_verify_token_assert_true(
        self,
    ) -> None:
        """Verify enable_verify_token_assert=True is plumbed through to the endpoint kwargs."""
        group = make_band(device=self.device)
        endpoint = RecordingEndpoint(kernel_kind=CanaryLaunchTag.HEAD_FULL)
        forward_batch = make_forward_batch(self.device, bs=1, seq_lens_list=(1,))
        forward_batch.input_ids = torch.tensor(
            [101, 0, 0], dtype=torch.int64, device=self.device
        )
        forward_batch.positions = torch.tensor(
            [10, 0, 0], dtype=torch.int64, device=self.device
        )
        forward_batch.out_cache_loc = torch.tensor(
            [7, 0, 0], dtype=torch.int64, device=self.device
        )
        forward_batch.global_num_token_non_padded_cpu = 1

        inputs = kernel_launcher_module.forward_inputs(forward_batch)
        kernel_launcher_module.launch_endpoints_per_forward(
            endpoints=(endpoint,),
            group=group,
            tag_filter=lambda tag: True,
            verify_plan=VerifyPlan.allocate(verify_capacity=1, device=self.device),
            write_plan=WritePlan.allocate(write_req_capacity=1, device=self.device),
            write_rows=inputs.out_cache_loc,
            inputs=inputs,
            expected_inputs=ExpectedInputs.allocate(capacity=3, device=self.device),
            violation_log=ViolationLog.allocate(ring_capacity=2, device=self.device),
            real_kv_hash_mode=RealKvHashMode.NONE,
            enable_write_input_assert=False,
            enable_verify_token_assert=True,
        )

        self.assertEqual(len(endpoint.calls), 1)
        call = endpoint.calls[0]
        self.assertEqual(call["enable_verify_token_assert"], True)

    def test_launch_endpoints_per_forward_materializes_strided_boundary_tensors(
        self,
    ) -> None:
        """Verify non-contiguous boundary views are materialized contiguous at launch."""
        group = make_band(device=self.device)
        endpoint = RecordingEndpoint(kernel_kind=CanaryLaunchTag.HEAD_FULL)
        forward_batch = make_forward_batch(self.device, bs=1, seq_lens_list=(1,))
        forward_batch.input_ids = torch.tensor(
            [[101, 102]], dtype=torch.int64, device=self.device
        )[:, 0]
        forward_batch.positions = torch.tensor(
            [[10, 11]], dtype=torch.int64, device=self.device
        )[:, 0]
        forward_batch.out_cache_loc = torch.tensor(
            [[7, 8]], dtype=torch.int64, device=self.device
        )[:, 0]
        forward_batch.global_num_token_non_padded_cpu = 1

        inputs = kernel_launcher_module.forward_inputs(forward_batch)
        kernel_launcher_module.launch_endpoints_per_forward(
            endpoints=(endpoint,),
            group=group,
            tag_filter=lambda tag: True,
            verify_plan=VerifyPlan.allocate(verify_capacity=1, device=self.device),
            write_plan=WritePlan.allocate(write_req_capacity=1, device=self.device),
            write_rows=inputs.out_cache_loc,
            inputs=inputs,
            expected_inputs=ExpectedInputs.allocate(capacity=1, device=self.device),
            violation_log=ViolationLog.allocate(ring_capacity=2, device=self.device),
            real_kv_hash_mode=RealKvHashMode.NONE,
            enable_write_input_assert=False,
            enable_verify_token_assert=False,
        )

        self.assertEqual(len(endpoint.calls), 1)
        call = endpoint.calls[0]
        self.assertTrue(call["input_ids"].is_contiguous())
        self.assertTrue(call["positions"].is_contiguous())
        self.assertTrue(call["write_rows"].is_contiguous())


class TestManagerBeforeForward(CanaryManagerTestCase):
    def test_disabled_exact_history_skips_staging(self) -> None:
        manager = make_manager(
            device=self.device, config=make_config(enable_verify_token_assert=False)
        )
        with patch.object(manager_module, "stage_history") as stage:
            _drive_one_cycle(manager, make_forward_batch(self.device))
        stage.assert_not_called()

    def test_before_forward_does_not_throw_on_oversized_prefix_sum(self) -> None:
        """Verify oversized prefix sums are handled without host-side errors."""
        manager = make_manager(device=self.device, per_forward_verify_capacity=4)
        forward_batch = make_forward_batch(self.device, bs=2, seq_lens_list=(5, 5))
        _drive_one_cycle(manager, forward_batch)

    def test_before_forward_passes_when_sum_prefix_lens_fits(self) -> None:
        """Verify prefix sums within capacity pass before-forward handling."""
        manager = make_manager(device=self.device, per_forward_verify_capacity=16)
        forward_batch = make_forward_batch(self.device, bs=2, seq_lens_list=(5, 5))
        _drive_one_cycle(manager, forward_batch)


def _drive_one_cycle(manager, forward_batch) -> None:
    with manager.with_ops_outside_graph(
        single_forward_indices=[0],
        maybe_inaccurate_forward_batch=forward_batch,
    ):
        with manager.with_active_single_forward_manager(0):
            pre_ops_output = manager.pre_ops_maybe_inside_graph(forward_batch)
            manager.post_ops_maybe_inside_graph(forward_batch, pre_ops_output)


class TestCanaryManagerActiveSingleForwardManagerDispatch(CanaryManagerTestCase):
    def test_pre_ops_maybe_inside_graph_dispatches_to_bracketed_sfm(
        self,
    ) -> None:
        """Verify the dispatcher routes phase 2 to the bracketed SingleForwardManager."""
        manager = make_manager(
            device=self.device, speculative_num_steps=3, is_eagle_draft_decode=True
        )
        forward_batch = make_forward_batch(self.device)
        target_sfm = manager._single_forward_managers[1]
        observed: list[object] = []
        original_phase_2 = target_sfm.pre_ops_maybe_inside_graph

        def _record(fb):
            observed.append(fb)
            return original_phase_2(fb)

        target_sfm.pre_ops_maybe_inside_graph = _record
        manager._single_forward_managers[0].pre_ops_outside_graph(
            maybe_inaccurate_forward_batch=forward_batch
        )
        manager._single_forward_managers[1].pre_ops_outside_graph(
            maybe_inaccurate_forward_batch=forward_batch
        )
        with manager.with_active_single_forward_manager(1):
            manager.pre_ops_maybe_inside_graph(forward_batch)
        self.assertEqual(observed, [forward_batch])

    def test_pre_ops_maybe_inside_graph_asserts_outside_bracket(
        self,
    ) -> None:
        manager = make_manager(device=self.device)
        forward_batch = make_forward_batch(self.device)
        with self.assertRaises(AssertionError):
            manager.pre_ops_maybe_inside_graph(forward_batch)


if __name__ == "__main__":
    unittest.main()
