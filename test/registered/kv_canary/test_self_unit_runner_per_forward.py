from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
from sglang.srt.kv_canary import endpoint as endpoint_module
from sglang.srt.kv_canary.api import _attach_to_model_runner
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.plan_input import PlanInput
from sglang.srt.kv_canary.runner import canary_manager as runner_module
from sglang.srt.kv_canary.runner import kernel_launcher as kernel_launcher_module
from sglang.srt.kv_canary.single_forward_manager import manager as manager_module
from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace
from sglang.srt.kv_canary.state import ViolationLog
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner_utils.shared_read_event import (
    make_external_event,
    maybe_publish_prefill_shared_read_done,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.fixtures import (
    bind_iteration,
    make_band,
    make_forward_batch,
    make_req_to_token_pool,
)
from sglang.test.kv_canary.runner_test_base import (
    CanaryManagerTestCase,
    DecodeGraphReadFence,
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
                lambda **kwargs: calls.append("plan"),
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
            kwargs["write_rows"].copy_(kwargs["verify_plan"].rows.stores)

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
    # Draft decode reserves a write slot per step for one live token.
    num_tokens = len(tokens)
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
        global_num_token_non_padded_cpu=num_tokens,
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
            is_draft_worker=False,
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
        """Replay A's decode with the model held after the production read marker."""
        request = _RequestA(info=info)
        batch = request.next_token_batch(ForwardMode.DECODE)
        batch.dp_padding_mode = DpPaddingMode.get_default_mode_in_cuda_graph()
        backend = request.manager._single_forward_managers[0]._backend_provider()
        backend.init_forward_metadata_out_graph = lambda fb, in_capture: None
        backend.init_forward_metadata_in_graph = lambda fb: None
        backend.shared_read_ends = lambda mode: SharedReadEnds.IN_REPLAY
        graph = torch.cuda.CUDAGraph()

        def capture_one(key, run_once, **kwargs):
            with torch.cuda.graph(graph):
                run_once()

        def held_forward(*args):
            torch.cuda._sleep(_HOLD_CYCLES)
            return request.model_runner.model.forward(*args)

        class DecodeCapture(DecodeGraphReadFence):
            _metadata_glue = None
            _init_capture_attn_metadata = (
                DecodeCudaGraphRunner._init_capture_attn_metadata
            )
            _run_capture_tail_hooks = DecodeCudaGraphRunner._run_capture_tail_hooks
            _with_logits_variant = DecodeCudaGraphRunner._with_logits_variant
            _make_graph_key = DecodeCudaGraphRunner._make_graph_key
            _capture_graph_size = DecodeCudaGraphRunner._capture_graph_size
            _precapture_metadata_glue = DecodeCudaGraphRunner._precapture_metadata_glue

        runner = DecodeCapture(request.model_runner, capture_one=capture_one)

        def check_snapshot(*_):
            self.assertIsNotNone(
                request.manager._active_single_forward_manager()._snapshot
            )

        runner.model_runner.capture_head_hooks = [check_snapshot]
        runner.model_runner.capture_tail_hooks = []
        runner.captured_req_width = runner.pp_size = 1
        runner.ragged_verify_mode = runner.dllm_uses_input_embeds = False
        runner.tbo_plugin = SimpleNamespace(
            capture_one_batch_size=lambda *a, **kw: None
        )
        runner.deepep_adapter = SimpleNamespace(capture=lambda **kw: None)
        runner.capture_prepare = lambda *a, **kw: (batch, backend, None)
        # Recapturing on a sweep step must not delay ordinary replays.
        with patch.object(
            request.manager, "_sweep_orchestrator", SimpleNamespace(due=True)
        ):
            DecodeCudaGraphRunner.capture_one_shape(runner, 1, held_forward)
            self.assertIs(
                runner._resolve_shared_read_ends(backend, ForwardMode.DECODE),
                SharedReadEnds.UNKNOWN,
            )

        with request.forward(batch):
            self.assertIs(
                runner._resolve_shared_read_ends(backend, ForwardMode.DECODE),
                SharedReadEnds.IN_REPLAY,
            )
            graph.replay()
            runner._publish_read_done(in_graph=True)
            published = request.model_runner.shared_read_done_event
            self.assertIs(published, runner.in_graph_metadata_prep_done)
            if rewrite:
                scheduler_stream = torch.cuda.Stream()
                scheduler_stream.wait_event(published)
                with torch.cuda.stream(scheduler_stream):
                    request.give_its_row_to_request_b()
            canary_info = request.sample(batch)
        return request.report(canary_info)

    def _staged_draft(self, *, rewrite: bool):
        """Run the final staged step with a real capture and a held model.
        The draft's read marker must replace the earlier target marker."""
        from sglang.srt.speculative import (
            multi_layer_eagle_draft_extend_cuda_graph_runner as draft_graph,
        )
        from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
            MultiLayerEagleWorkerV2,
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
            device_module=torch.cuda,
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
            MultiLayerEagleWorkerV2._finish_staged_reads(worker)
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

    def test_only_prepared_rows_survive_an_early_rewrite(self) -> None:
        """Force a second stream to reuse the row before resolve reads it."""

        def run(*, prepared, rewrite):
            request = _RequestA()
            batch = request.next_token_batch(ForwardMode.DECODE)
            with request.forward(batch):
                if prepared:
                    request.manager.resolve(batch)
                if rewrite:
                    marker = torch.cuda.Event()
                    marker.record()
                    scheduler = torch.cuda.Stream()
                    scheduler.wait_event(marker)
                    with torch.cuda.stream(scheduler):
                        request.give_its_row_to_request_b()
                    torch.cuda.current_stream().wait_stream(scheduler)
                request.run_model(batch)
                info = request.sample(batch)
            return request.report(info)

        control = run(prepared=False, rewrite=False)
        self._assert_same_report(run(prepared=True, rewrite=True), control)
        violations, _, _ = run(prepared=False, rewrite=True)
        self.assertGreater(violations, 0)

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

    def test_in_replay_fence(self) -> None:
        if make_external_event(torch.cuda) is None:
            self.skipTest("requires CUDA graph external events")
        for info in (False, True):
            with self.subTest(info=info):
                held = self._decode_graph(rewrite=True, info=info)
                undisturbed = self._decode_graph(rewrite=False, info=info)
                self.assertEqual(held[-1] is not None, info)
                self._assert_same_report(held, undisturbed)

    def test_coarse_barrier_without_the_forward_batch(self) -> None:
        published, held = self._prefill(rewrite=True, canary_batch_known=False)
        self.assertIsNone(published)
        _, undisturbed = self._prefill(rewrite=False, canary_batch_known=False)
        self._assert_same_report(held, undisturbed)


class TestLaunchEndpointsPerForward(CanaryManagerTestCase):
    def _launch(self, forward_batch, *, check_tokens=False):
        group = make_band(device=self.device)
        endpoint = RecordingEndpoint(kernel_kind=CanaryLaunchTag.HEAD_FULL)
        work = ForwardWorkspace.allocate(
            num_bands=1,
            verify_capacity=1,
            write_req_capacity=1,
            write_entry_capacity=3,
            device=self.device,
        )
        inputs = PlanInput.snapshot(forward_batch, work)
        kernel_launcher_module.launch_endpoints_per_forward(
            endpoints=(endpoint,),
            group=group,
            tag_filter=lambda tag: True,
            verify_plan=work.checks(
                0, PhysicalRows.table(inputs.out_cache_loc.view(1, -1), 1), 1
            ),
            write_plan=work.write_plans[0],
            write_rows=inputs.out_cache_loc,
            inputs=inputs,
            expected_inputs=None,
            violation_log=ViolationLog.allocate(ring_capacity=2, device=self.device),
            real_kv_hash_mode=RealKvHashMode.NONE,
            enable_verify_token_assert=check_tokens,
        )

        self.assertEqual(len(endpoint.calls), 1)
        return endpoint.calls[0]

    def test_launch_endpoints_per_forward_keeps_padded_token_tensors(self) -> None:
        """Verify endpoint launch preserves contiguous int64 tensor shapes/values through the canonicalizer."""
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

        call = self._launch(forward_batch)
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
        """Verify int32 token/position tensors promote to int64 while out_cache_loc stays int32 without copy."""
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

        work = ForwardWorkspace.allocate(
            num_bands=1,
            verify_capacity=1,
            write_req_capacity=1,
            write_entry_capacity=3,
            device=self.device,
        )
        inputs = PlanInput.snapshot(forward_batch, work)
        self.assertEqual(inputs.input_ids.dtype, torch.int64)
        self.assertEqual(inputs.positions.dtype, torch.int64)
        self.assertEqual(inputs.out_cache_loc.dtype, torch.int32)
        self.assertEqual(
            inputs.out_cache_loc.data_ptr(), forward_batch.out_cache_loc.data_ptr()
        )
        # snapshot_stores promotes int32 out_cache_loc into int64 workspace.write_rows
        # and isolates TAIL from subsequent mutation of forward_batch.out_cache_loc.
        from sglang.kernels.ops.kv_canary.plan.offsets_kernel import snapshot_stores

        snapshot_stores(inputs.out_cache_loc, work.write_rows[0], 1, 16, 1)
        forward_batch.out_cache_loc.fill_(9)
        self.assertEqual(work.write_rows[0][0].item(), 7)

    def test_snapshot_last_written_rows_handles_empty_forward_after_nonempty(
        self,
    ) -> None:
        """An empty forward after a nonempty one clears last_written_rows instead of failing index_select."""
        manager = make_manager(device=self.device, config=make_config(enable_info=True))
        sfm = manager._single_forward_managers[0]
        sfm._workspace.last_written_rows[:2].fill_(99)
        empty_rows = (torch.empty(0, dtype=torch.int64, device=self.device),)
        sfm._snapshot_last_written_rows(
            write_plans=sfm._workspace.write_plans,
            write_rows=empty_rows,
            batch_size=2,
        )
        self.assertEqual(sfm._workspace.last_written_rows[:2].tolist(), [0, 0])

    def test_unpadded_idle_forward_succeeds_without_backend_metadata(self) -> None:
        """Unpadded DP IDLE batches clear forward_metadata and run with 0 rows."""
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        from sglang.srt.model_executor.forward_mode import ForwardMode

        class _IdleTritonBackend:
            forward_metadata = None
            physical_rows = TritonAttnBackend.physical_rows

        backend = _IdleTritonBackend()
        manager = make_manager(device=self.device)
        manager._single_forward_managers[0]._backend_provider = lambda: backend
        empty = torch.empty(0, dtype=torch.int64, device=self.device)
        batch = make_forward_batch(self.device)
        batch.batch_size = 0
        batch.forward_mode = ForwardMode.IDLE
        batch.req_pool_indices = empty
        batch.input_ids = empty
        batch.positions = empty
        batch.out_cache_loc = empty
        batch.seq_lens = empty
        batch.spec_info = None
        batch.iteration_ids = None
        with manager.with_ops_outside_graph(
            single_forward_indices=[0],
            maybe_inaccurate_forward_batch=batch,
        ):
            with manager.with_active_single_forward_manager(0):
                pre = manager.pre_ops_maybe_inside_graph(batch)
                manager.post_ops_maybe_inside_graph(batch, pre)
        self.assertEqual(pre.verify_plans[0].verify_num_valid.item(), 0)

    def test_launch_endpoints_per_forward_propagates_enable_verify_token_assert_true(
        self,
    ) -> None:
        """Verify enable_verify_token_assert=True is plumbed through to the endpoint kwargs."""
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

        call = self._launch(forward_batch, check_tokens=True)
        self.assertEqual(call["enable_verify_token_assert"], True)

    def test_launch_endpoints_per_forward_materializes_strided_boundary_tensors(
        self,
    ) -> None:
        """Verify non-contiguous boundary views are materialized contiguous at launch."""
        forward_batch = make_forward_batch(self.device, bs=1, seq_lens_list=(1,))
        forward_batch.input_ids = torch.tensor(
            [[101, 102], [103, 104]], dtype=torch.int64, device=self.device
        )[:, 0]
        forward_batch.positions = torch.tensor(
            [[10, 11], [12, 13]], dtype=torch.int64, device=self.device
        )[:, 0]
        forward_batch.out_cache_loc = torch.tensor(
            [[7, 8], [9, 10]], dtype=torch.int64, device=self.device
        )[:, 0]
        forward_batch.global_num_token_non_padded_cpu = 1

        call = self._launch(forward_batch)
        self.assertTrue(call["input_ids"].is_contiguous())
        self.assertTrue(call["positions"].is_contiguous())
        self.assertTrue(call["write_rows"].is_contiguous())


class TestManagerBeforeForward(CanaryManagerTestCase):
    def test_stage_exact_history_once_for_all_inner_forwards(self):
        manager = make_manager(
            device=self.device,
            speculative_num_steps=3,
            is_eagle_draft_decode=True,
            config=make_config(enable_verify_token_assert=True),
        )
        batch = make_forward_batch(self.device)
        batch.req_all_ids_flat = torch.tensor([11, 12, 21])
        batch.req_all_ids_lens = torch.tensor([2, 1])
        workspace = manager._workspace
        with patch.object(
            runner_module, "stage_history", wraps=runner_module.stage_history
        ) as stage:
            manager._pre_ops_outside_graph(
                single_forward_indices=[], maybe_inaccurate_forward_batch=batch
            )
            stage.assert_not_called()
            manager._pre_ops_outside_graph(
                single_forward_indices=[0, 1], maybe_inaccurate_forward_batch=batch
            )
            stage.assert_called_once()
        self.assertEqual(workspace.history[:3].tolist(), [11, 12, 21])
        self.assertEqual(workspace.history_offsets[:3].tolist(), [0, 2, 3])

    def test_bad_metadata_is_reported_separately_from_overflow(self):
        manager = make_manager(device=self.device)
        warner = manager._single_forward_managers[0]._enable_warner
        with self.assertLogs(
            "sglang.srt.kv_canary.runner.enable_warner", level="ERROR"
        ) as logs:
            warner.tick(-1)
        self.assertIn("malformed", logs.output[0])
        self.assertEqual(warner._overflow_count_total, 0)

    def test_disabled_exact_history_skips_staging(self) -> None:
        manager = make_manager(
            device=self.device, config=make_config(enable_verify_token_assert=False)
        )
        with patch.object(runner_module, "stage_history") as stage:
            _drive_one_cycle(manager, make_forward_batch(self.device))
        stage.assert_not_called()
        self.assertEqual(manager._workspace.history.numel(), 0)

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

    def test_mid_forward_exception_fails_closed_without_publishing_step(
        self,
    ) -> None:
        """An aborted forward must leave neither prepared rows nor a readable prefix."""
        for stage in (
            "in_pre_ops",
            "after_snapshot",
            "after_resolve",
            "after_head",
            "in_post_ops",
        ):
            with self.subTest(stage=stage):
                manager = make_manager(device=self.device)
                batch = make_forward_batch(self.device)
                sfm = manager._single_forward_managers[0]
                # Read the same completed step before and after the abort.
                before = manager.prefix_generation
                _drive_one_cycle(manager, batch)
                self.assertIsNotNone(manager.prefix_result(before, 1))

                def fail(**kwargs):
                    raise ValueError(f"boom:{stage}")

                if stage == "in_pre_ops":
                    manager._perturb_manager.perturb = fail
                elif stage == "in_post_ops":
                    manager._health_checker.step = fail

                with (
                    self.assertRaisesRegex(ValueError, f"boom:{stage}"),
                    manager.with_ops_outside_graph(
                        single_forward_indices=[0], maybe_inaccurate_forward_batch=batch
                    ),
                    manager.with_active_single_forward_manager(0),
                ):
                    if stage == "after_snapshot":
                        manager.snapshot(batch)
                        fail()
                    if stage == "after_resolve":
                        manager.resolve(batch)
                        fail()
                    pre = manager.pre_ops_maybe_inside_graph(batch)
                    if stage == "after_head":
                        fail()
                    manager.post_ops_maybe_inside_graph(batch, pre)

                self.assertEqual(manager.prefix_generation, before + 1)
                self.assertIsNone(sfm._resolved)
                self.assertIsNone(sfm._snapshot)
                self.assertIsNone(manager.prefix_result(before, 1))
                with self.assertRaisesRegex(RuntimeError, "failed closed"):
                    _drive_one_cycle(manager, batch)

    def test_multi_layer_eagle_warmup_resolves_without_recording_capture_event(
        self,
    ) -> None:
        """Warmup calls resolve() without recording canary_read_done; capture records it."""
        from sglang.srt.speculative.multi_layer_eagle_draft_extend_cuda_graph_runner import (
            MultiLayerEagleDraftExtendCudaGraphRunner,
        )

        events: list[str] = []
        capturing = False
        runner = SimpleNamespace(
            buffers=SimpleNamespace(
                hidden_states=torch.zeros((1, 2)),
                draft_probs=None,
            ),
            canary_read_done=SimpleNamespace(record=lambda: events.append("record")),
            device_module=SimpleNamespace(
                is_current_stream_capturing=lambda: capturing
            ),
            model_context=contextlib.nullcontext,
            eagle_worker=SimpleNamespace(chain_mtp_hidden_states=False),
            _compute_topk=lambda ret, bs: None,
            model_runner=SimpleNamespace(
                canary_manager=SimpleNamespace(
                    resolve=lambda fb: events.append("resolve")
                ),
                model=SimpleNamespace(
                    forward=lambda ids, pos, fb: SimpleNamespace(hidden_states=None)
                ),
            ),
        )
        fb = SimpleNamespace(
            global_dp_buffer_len=None,
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: False),
            global_num_tokens_cpu=None,
            out_cache_loc=torch.zeros(1),
            input_ids=torch.zeros(1),
            positions=torch.zeros(1),
            spec_info=SimpleNamespace(hidden_states=torch.zeros(1)),
        )
        MultiLayerEagleDraftExtendCudaGraphRunner._run_step_body(runner, fb, 1, 1)
        self.assertEqual(events, ["resolve"])
        capturing = True
        MultiLayerEagleDraftExtendCudaGraphRunner._run_step_body(runner, fb, 1, 1)
        self.assertEqual(events, ["resolve", "resolve", "record"])


@unittest.skipUnless(
    torch.cuda.is_available(), "CUDA required for nested bracketing check"
)
class TestNestedModelForwardBracketing(CustomTestCase):
    def test_nested_model_forward_and_two_draft_steps(self) -> None:
        """The real EAGLE loop selects one manager per step, even on re-entry."""
        from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        device = torch.device("cuda")
        band = make_band(device=device, num_slots=16)
        pool = make_req_to_token_pool(device=device, max_reqs=4, max_seq_len=8)
        pool.req_to_token[1, :3] = torch.tensor(
            [2, 3, 4], dtype=torch.int32, device=device
        )

        steps = []
        logits = SimpleNamespace(
            next_token_logits=torch.zeros((1, 16), device=device),
            next_token_logits_layout=None,
            hidden_states=None,
        )

        class NestedModel:
            def forward(self, input_ids, positions, forward_batch, *, nested=False):
                if not nested:
                    return self.forward(
                        input_ids, positions, forward_batch, nested=True
                    )
                steps.append(manager._active_single_forward_manager_index)
                return SimpleNamespace(logits_output=logits)

        manager = make_manager(
            device=device,
            config=make_config(mode=CanaryMode.LOG, enable_verify_token_assert=False),
            group=band,
            req_pool=pool,
            speculative_num_steps=3,  # 2 inner draft SFMs: indices 0 and 1
            is_eagle_draft_decode=True,
        )
        manager.mark_init_finished()
        runner = SimpleNamespace(
            model=NestedModel(),
            canary_manager=manager,
            model_config=SimpleNamespace(model_is_mrope=False),
        )
        _attach_to_model_runner(model_runner=runner, manager=manager)

        def run_step(fb):
            bind_iteration(fb, pool.req_to_token)
            return runner.model.forward(fb.input_ids, fb.positions, fb)

        runner.forward = run_step

        class DraftChain:
            _build_verify_draft_probs = EAGLEWorkerV2._build_verify_draft_probs

        worker = DraftChain()
        worker.draft_runner = runner
        worker.draft_attn_backend = SimpleNamespace(
            attn_backends=[
                m._backend_provider() for m in manager._single_forward_managers
            ]
        )
        worker.topk = 1
        worker.device = device
        worker.speculative_num_steps = 3
        worker.speculative_num_draft_tokens = 4
        worker.hot_token_id = None
        worker.target_vocab_size = logits.next_token_logits.shape[-1]
        worker.draft_probs_need_vocab_scatter = False
        worker.index_share_for_mtp_iteration = False
        worker.seed_dsa_topk_from_draft_extend = False
        EAGLEWorkerV2._rebuild_topk1_chain_buffers(worker)
        batch = _request_a_batch(
            mode=ForwardMode.DECODE, prefix_len=0, rows=[2, 3, 4], tokens=[11]
        )
        batch.spec_info = SimpleNamespace(
            topk_p=torch.ones((1, 1), device=device),
            topk_index=batch.input_ids.view(1, 1),
            hidden_states=None,
        )
        with manager.with_ops_outside_graph(
            single_forward_indices=[0, 1], maybe_inaccurate_forward_batch=batch
        ):
            EAGLEWorkerV2.draft_forward(worker, batch, greedy=True)
        self.assertEqual(steps, [0, 1])
        torch.cuda.synchronize(device)
        self.assertEqual(
            int(manager._device_state.violation_log.violation_write_index.item()), 0
        )
        counters = manager._device_state.kernel_run_counters.cpu()
        # 2 bracketed forwards * (verify + write) = 4; recursive nested call did not double-bracket.
        self.assertEqual(int(counters[CanaryLaunchTag.HEAD_FULL.value].item()), 4)
        self.assertEqual(int(counters[CanaryLaunchTag.TAIL_FULL.value].item()), 4)

    def test_late_cuda_graph_recapture_after_init_finished_preserves_checks(self):
        """After mark_init_finished(), suspend_checks_for_graph_capture()
        must allow warmup + real CUDA graph capture entering from IDLE without
        tripping SimplePhaseChecker or chain-position asserts, keep device flag
        addresses stable inside the captured graph, and restore both checks for
        subsequent replay."""
        from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
        from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
        from sglang.test.kv_canary.runner_test_base import make_perturb_config

        device = torch.device("cuda")
        band = make_band(device=device, num_slots=16)
        pool = make_req_to_token_pool(device=device, max_reqs=4, max_seq_len=8)
        pool.req_to_token[1, :4] = torch.tensor(
            [2, 3, 4, 5], dtype=torch.int32, device=device
        )

        class _TableBackend:
            def physical_rows(self, batch, *, sub_pool="full"):
                ids = pool.req_to_token.index_select(0, batch.req_pool_indices.long())
                return PhysicalRows.table(ids, 1)

        manager = CanaryManager(
            backend_provider=lambda: _TableBackend(),
            config=make_config(mode=CanaryMode.LOG, enable_verify_token_assert=False),
            perturb_config=make_perturb_config(),
            bands=(band,),
            device=device,
            req_to_token_pool=pool,
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=32,
                per_forward_write_req_capacity=4,
                per_forward_write_entry_capacity=16,
            ),
        )
        manager.mark_init_finished()

        sfm = manager._single_forward_managers[0]
        phase_flag_ptr = sfm.phase_checker._enable_assert_device.data_ptr()
        chain_flag_ptr = manager._device_state.enable_chain_position_assert.data_ptr()
        self.assertEqual(int(sfm.phase_checker._enable_assert_device.item()), 1)
        self.assertEqual(
            int(manager._device_state.enable_chain_position_assert.item()), 1
        )

        # Seed a valid prefix (slots 2, 3, 4) before late decode capture.
        fb_prefill = make_forward_batch(
            device,
            bs=1,
            is_extend=True,
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            seq_lens_list=(3,),
            extend_prefix_lens=torch.zeros(1, dtype=torch.int64, device=device),
            extend_seq_lens=torch.tensor([3], dtype=torch.int64, device=device),
            global_num_token_non_padded_cpu=3,
            input_ids=torch.tensor([11, 22, 33], dtype=torch.int64, device=device),
            positions=torch.tensor([0, 1, 2], dtype=torch.int64, device=device),
            out_cache_loc=torch.tensor([2, 3, 4], dtype=torch.int64, device=device),
        )
        bind_iteration(fb_prefill, pool.req_to_token)
        _drive_one_cycle(manager, fb_prefill)

        # Warmup and capture enter directly from IDLE and append at slot 5.
        fb_cap = make_forward_batch(
            device,
            bs=1,
            is_extend=False,
            req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device),
            seq_lens_list=(4,),
            input_ids=torch.tensor([44], dtype=torch.int64, device=device),
            positions=torch.tensor([3], dtype=torch.int64, device=device),
            out_cache_loc=torch.tensor([5], dtype=torch.int64, device=device),
        )
        bind_iteration(fb_cap, pool.req_to_token)

        graph = torch.cuda.CUDAGraph()
        capture_stream = torch.cuda.Stream(device=device)
        with manager.suspend_checks_for_graph_capture():
            self.assertEqual(int(sfm.phase_checker._enable_assert_device.item()), 0)
            self.assertEqual(
                int(manager._device_state.enable_chain_position_assert.item()), 0
            )
            # Warmup directly from IDLE (no pre_ops_outside_graph).
            with manager.with_active_single_forward_manager(0):
                manager.snapshot(fb_cap)
                pre = manager.pre_ops_maybe_inside_graph(fb_cap)
                manager.post_ops_maybe_inside_graph(fb_cap, pre)
            torch.cuda.synchronize(device)

            # Capture real CUDA graph on a non-default stream.
            capture_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(capture_stream):
                with torch.cuda.graph(graph, stream=capture_stream):
                    with manager.with_active_single_forward_manager(0):
                        manager.snapshot(fb_cap)
                        pre = manager.pre_ops_maybe_inside_graph(fb_cap)
                        manager.post_ops_maybe_inside_graph(fb_cap, pre)
            torch.cuda.current_stream(device).wait_stream(capture_stream)
            torch.cuda.synchronize(device)

        # Both checks restored, stable device addresses, phase back at IDLE (0).
        self.assertEqual(
            sfm.phase_checker._enable_assert_device.data_ptr(), phase_flag_ptr
        )
        self.assertEqual(
            manager._device_state.enable_chain_position_assert.data_ptr(),
            chain_flag_ptr,
        )
        self.assertEqual(int(sfm.phase_checker._enable_assert_device.item()), 1)
        self.assertEqual(
            int(manager._device_state.enable_chain_position_assert.item()), 1
        )
        self.assertEqual(int(sfm.phase_checker._phase.item()), 0)

        # Replay captured graph inside with_ops_outside_graph with BOTH checks active.
        before_head = int(
            manager._device_state.kernel_run_counters[
                CanaryLaunchTag.HEAD_FULL.value
            ].item()
        )
        with manager.with_ops_outside_graph(
            single_forward_indices=[0], maybe_inaccurate_forward_batch=fb_cap
        ):
            graph.replay()
        torch.cuda.synchronize(device)
        after_head = int(
            manager._device_state.kernel_run_counters[
                CanaryLaunchTag.HEAD_FULL.value
            ].item()
        )
        self.assertEqual(after_head, before_head + 2)
        self.assertEqual(
            int(manager._device_state.violation_log.violation_write_index.item()), 0
        )
        self.assertEqual(int(sfm.phase_checker._phase.item()), 0)


if __name__ == "__main__":
    unittest.main()
