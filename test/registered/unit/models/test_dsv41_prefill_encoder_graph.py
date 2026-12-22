# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for gfx1250 encoder recording and live breaks."""

import __future__

import ast
import importlib
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"
BCG = "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph"


def _load_tape():
    # Run the real Python graph-break decorator without probing GPU hardware
    # or importing platform process utilities (e.g. resource on Windows).
    package = ModuleType(BCG)
    package.__path__ = [
        str(ROOT / "model_executor/runner_backend_utils/breakable_cuda_graph")
    ]
    utils = SimpleNamespace(
        get_device_module=lambda: torch.cuda,
        **{
            name: lambda: False
            for name in (
                "is_cuda_alike",
                "is_hip",
                "is_mlu",
                "is_musa",
                "is_npu",
                "is_xpu",
            )
        },
    )
    with patch.dict(sys.modules, {BCG: package, "sglang.srt.utils": utils}):
        primitive = importlib.import_module(f"{BCG}.breakable_cuda_graph")
        runtime = importlib.import_module(
            "sglang.srt.models.deepseek_common.amd.prefill_encoder_graph"
        )
    return primitive, runtime


bcg, tape = _load_tape()


def _methods(file, class_name, names, scope):
    """Load model methods without importing GPU-only kernels."""
    path = ROOT / file
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if getattr(node, "name", "") == class_name)
    body = [node for node in cls.body if getattr(node, "name", "") in names]
    exec(
        compile(
            ast.Module(body=body, type_ignores=[]),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        scope,
    )
    return [scope[name] for name in names]


def _inputs(rows, offset=0):
    return (
        torch.ones(rows, 4, 8, dtype=torch.bfloat16),
        torch.arange(offset, rows + offset),
        torch.arange(offset + 1, rows + offset + 1),
    )


def _layout(rows):
    return tuple(
        SimpleNamespace(
            shape=t.shape,
            ndim=t.ndim,
            dtype=t.dtype,
            is_cuda=True,
            device=torch.device("cuda:0"),
            is_contiguous=lambda: True,
        )
        for t in _inputs(rows)
    )


class TestEncoderProgram(TestCase):
    def test_exact_and_all_bucket_edges(self):
        for rows, capacity in (
            (1, 256),
            (256, 256),
            (257, 512),
            (512, 512),
            (513, 1024),
            (1024, 1024),
            (1025, 2048),
            (2048, 2048),
            (2049, 3072),
            (3072, 3072),
        ):
            with self.subTest(rows=rows):
                bucket, exact = tape.keys(_layout(rows), "bucket", ("program",))
                self.assertEqual(bucket.capacity, capacity)
                self.assertEqual(exact.capacity, rows)
                self.assertNotEqual(bucket, exact)
                self.assertEqual(
                    tape.keys(_layout(rows), "exact", ("program",)), (exact,)
                )
        self.assertEqual(tape.keys(_layout(0), "exact", ()), ())
        self.assertEqual(tape.keys(_layout(3073), "bucket", ()), ())
        self.assertEqual(
            tape.keys(_layout(752), "bucket", (1,))[0],
            tape.keys(_layout(800), "bucket", (1,))[0],
        )
        self.assertNotEqual(
            tape.keys(_layout(752), "bucket", (1,))[0],
            tape.keys(_layout(800), "bucket", (2,))[0],
        )

    def test_bad_layout_is_not_captured(self):
        x, pos, ids = _layout(512)
        pos.is_contiguous = lambda: False
        self.assertEqual(tape.keys((x, pos, ids), "bucket", ()), ())
        x, pos, ids = _layout(512)
        ids.shape = (511,)
        self.assertEqual(tape.keys((x, pos, ids), "exact", ()), ())
        self.assertEqual(tape.keys(_inputs(512), "exact", ()), ())

    def test_only_resolved_standard_aiter_mxfp4_moe_is_eligible(self):
        class FusedMoE(SimpleNamespace):
            pass

        class StandardDispatcher(SimpleNamespace):
            pass

        class Fp8MoEMethod(SimpleNamespace):
            pass

        backend = SimpleNamespace(is_aiter=lambda: True)
        quant = Fp8MoEMethod(
            is_fp4_expert=True,
            block_quant=True,
            dequant_fp4_to_fp8=False,
            use_mxfp8=False,
            runner=SimpleNamespace(runner_backend=backend),
        )
        dispatcher = StandardDispatcher(
            moe_ep_size=1, fp4_allgather=False, use_aiter_moe_runner=True
        )
        mlp = SimpleNamespace(
            moe_a2a_backend=SimpleNamespace(is_none=lambda: True),
            _enable_a2a_moe=False,
            _fuse_shared_experts_inside_sbo=False,
            experts=FusedMoE(
                quant_method=quant,
                dispatcher=dispatcher,
                moe_runner_config=SimpleNamespace(no_combine=False),
            ),
        )
        roots = "sglang.srt.layers"
        with patch.dict(
            sys.modules,
            {
                f"{roots}.moe.fused_moe_triton.layer": SimpleNamespace(
                    FusedMoE=FusedMoE
                ),
                f"{roots}.moe.token_dispatcher.standard": SimpleNamespace(
                    StandardDispatcher=StandardDispatcher
                ),
                f"{roots}.quantization.fp8": SimpleNamespace(Fp8MoEMethod=Fp8MoEMethod),
                f"{roots}.quantization.mxfp4": SimpleNamespace(
                    Mxfp4MoEMethod=type(None)
                ),
            },
        ):
            self.assertEqual(tape.local_moe_route(mlp), "fp8-config/aiter-mxfp4")
            for obj, attr, value in (
                (quant, "is_fp4_expert", False),
                (quant, "dequant_fp4_to_fp8", True),
                (mlp, "_enable_a2a_moe", True),
                (dispatcher, "moe_ep_size", 2),
                (dispatcher, "fp4_allgather", True),
                (backend, "is_aiter", lambda: False),
            ):
                with patch.object(obj, attr, value):
                    self.assertIsNone(tape.local_moe_route(mlp))

    def test_layer20_gets_independent_real_state(self):
        class Normed:
            pass

        class Quantized:
            pass

        class State:
            def __init__(self, streams, pre, operand):
                self.streams, self.pre, self.input = streams, pre, operand

            def take_rows(self, rows):
                return State(rows(self.streams), rows(self.pre), self.input)

        validate, finish = _methods(
            "models/deepseek_v4.py",
            "DeepseekV4Model",
            ("_validate_prefill_encoder_state", "_finish_prefill_encoder"),
            {"mhc": SimpleNamespace(HcQuantized=Quantized)},
        )
        state = State(torch.ones(8, 4, 2), torch.ones(8, 4), Normed())
        validate(state, 8)
        seam = finish(state, 8, 5)
        self.assertEqual(seam.streams.shape[0], 5)
        self.assertEqual(seam.pre.shape[0], 5)
        seam.streams.zero_()
        self.assertTrue(state.streams.all())
        state.input = Quantized()
        with self.assertRaisesRegex(ValueError, "swizzled"):
            validate(state, 8)
        state.input = None
        state.pre = state.pre[:4]
        with self.assertRaisesRegex(ValueError, "token-major"):
            validate(state, 8)

    def test_native_hip_route_keeps_existing_inbox_push_and_staged_rings(self):
        (route,) = _methods(
            "distributed/device_communicators/custom_all_reduce_v2.py",
            "CustomAllReduceV2",
            ("hip_graph_route",),
            {"_is_hip": True, "_KERNEL_API_LOG_LEVEL": 0},
        )
        comm = SimpleNamespace(
            disabled=False,
            forced_algo=None,
            _supports_graph_inputs=False,
            should_custom_ar=Mock(return_value=True),
            _inbox=SimpleNamespace(choose=Mock(return_value=False)),
            _eager_plan=Mock(),
        )
        inp = torch.zeros(8, 4, dtype=torch.bfloat16)
        self.assertEqual(route(comm, inp), "inbox_1shot")
        comm._eager_plan.assert_not_called()
        comm._inbox.choose.return_value = True
        self.assertEqual(route(comm, inp), "inbox_2shot")
        comm._inbox.choose.return_value = None
        for name in ("2shot_push", "ring_simple", "hier_ring_simple"):
            comm._eager_plan.return_value = (None, name, False)
            self.assertEqual(route(comm, inp), name)
        comm._eager_plan.return_value = (None, "2shot_pull", False)
        self.assertIsNone(route(comm, inp))
        comm._eager_plan.return_value = (None, "2shot_push", False)
        for flag, value in (
            ("forced_algo", "forced"),
            ("_supports_graph_inputs", True),
        ):
            with patch.object(comm, flag, value):
                self.assertIsNone(route(comm, inp))

    def test_model_keeps_the_layer20_source_write_before_tail_gather(self):
        x, pos, ids = _inputs(5)
        p = SimpleNamespace(attn_dp_size=1, tp_group=object(), attn_tp_group=object())
        key = tape.keys(_layout(5), "exact", ())[0]
        scope_events = []

        class State:
            def __init__(self, streams):
                self.residual = streams
                self.pre = None

            def take_rows(self, rows):
                scope_events.append("gather")
                return State(rows(self.residual))

            def materialized(self, _):
                return self

        tail = SimpleNamespace(
            scatter_indices=None, rows=lambda v: v[-2:], positions=pos[-2:]
        )
        backend = SimpleNamespace(
            tail_forward_metadata=SimpleNamespace(late_layer_tail=tail),
            write_tail_source_kv=Mock(
                side_effect=lambda **_: scope_events.append("source")
            ),
            enter_late_layer_tail=Mock(return_value=object()),
            exit_late_layer_tail=Mock(),
        )
        (forward,) = _methods(
            "models/deepseek_v4.py",
            "DeepseekV4Model",
            ("_forward_layers_hc_pre_from_prev",),
            {
                "torch": torch,
                "ForwardMode": ForwardMode,
                "_is_hip": True,
                "_is_cuda": False,
                "_hip": SimpleNamespace(fused_boundary_this_step=lambda _: False),
                "mhc": SimpleNamespace(
                    HcState=State, combine=lambda hc, s: s.residual[:, 0]
                ),
                "is_cp_active": lambda _: False,
                "is_in_breakable_cuda_graph": lambda: False,
                "is_in_prefill_graph_scope": lambda: False,
                "get_is_capture_mode": lambda: False,
                "get_parallel": lambda: p,
                "get_forward": lambda: SimpleNamespace(sp_active=False),
                "get_attn_backend": lambda: backend,
                "_low_ratio_sources_break": lambda *_: False,
                "check_cuda_graph_backend": lambda *_: True,
                "Phase": SimpleNamespace(PREFILL=object()),
                "Backend": SimpleNamespace(TC_PIECEWISE=object()),
                "logger": Mock(),
                "nullcontext": nullcontext,
            },
        )

        def layer(i):
            def run(**kwargs):
                scope_events.append(i)
                return kwargs["state"]

            return SimpleNamespace(
                attn_hc=None,
                hc_boundary_fused=False,
                self_attn=object(),
                engram=None,
                forward_hc_pre_from_prev=Mock(side_effect=run),
                hc_cfg=None,
            )

        pool = SimpleNamespace(
            mode="exact",
            select=Mock(),
            prime=Mock(side_effect=lambda *_: scope_events.append("record")),
            run=Mock(side_effect=lambda *_: State(x)),
        )
        model = SimpleNamespace(
            start_layer=0,
            end_layer=21,
            late_layer_start=20,
            pp_group=SimpleNamespace(world_size=1),
            tail_writes_source_kv=True,
            decoder_replay_tail=None,
            engram_hasher=None,
            layers=[layer(i) for i in range(21)],
            prefill_encoder_graphs=pool,
            _check_late_layer_tail_readers=Mock(),
            _hoist_engram_kv=lambda *_, **kw: None,
            _prefill_encoder_program=lambda *_: (),
            _record_prefill_encoder=Mock(),
            _validate_prefill_encoder_state=Mock(),
            _finish_prefill_encoder=Mock(),
        )
        modules = {
            "sglang.srt.distributed.parallel_state": SimpleNamespace(
                get_moe_tp_group=lambda: p.tp_group
            ),
            tape.__name__: tape,
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(tape, "keys", return_value=(key,)),
        ):
            pool.select.return_value = (key, False)
            batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
            out, _, actual_tail = forward(model, pos, x, batch, ids, ids, False, None)
            self.assertEqual(
                scope_events, [*range(20), "record", "source", "gather", 20]
            )
            self.assertEqual(out.shape[0], 2)
            self.assertIs(actual_tail, tail)
            self.assertEqual(
                backend.write_tail_source_kv.call_args.kwargs["x"].shape[0], 5
            )
            scope_events.clear()
            pool.select.return_value = (key, True)
            forward(model, pos, x, batch, ids, ids, False, None)
            self.assertEqual(scope_events, ["source", "gather", 20])
            scope_events.clear()
            batch.forward_mode = ForwardMode.MIXED
            forward(model, pos, x, batch, ids, ids, False, None)
            self.assertEqual(scope_events, [*range(20), "source", "gather", 20])
            scope_events.clear()
            batch.forward_mode = ForwardMode.EXTEND
            model._prefill_encoder_program = Mock(
                side_effect=RuntimeError("local preflight failed")
            )
            pool.select.return_value = (None, False)
            forward(model, pos, x, batch, ids, ids, False, None)
            self.assertEqual(pool.select.call_args.args[-1], ())
            self.assertEqual(scope_events, [*range(20), "source", "gather", 20])
        self.assertEqual(pool.select.call_count, 3)
        pool.prime.assert_called_once()
        pool.run.assert_called_once()


class FakeGraph:
    def __init__(self):
        self.callbacks = []
        self.reset = Mock()
        self.replay = Mock(side_effect=self._replay)

    def _replay(self):
        for callback in self.callbacks:
            callback()


@contextmanager
def _record_callbacks(graph, **kwargs):
    recorder = SimpleNamespace(
        retain_for_replay=lambda value: value,
        end_current_segment=Mock(),
        begin_next_segment=Mock(),
        register_eager_call=graph.callbacks.append,
    )
    with bcg.use_breakable_capture_recorder(recorder):
        yield


class TestEncoderTape(TestCase):
    def setUp(self):
        self.pool = tape.EncoderGraphPool("bucket", 65536, 4096, max_tapes=1)
        self.stream = Mock()
        self.group = SimpleNamespace(
            world_size=4,
            cpu_group=object(),
            ca_comm=SimpleNamespace(
                prepare_hip_graph_route=Mock(return_value="inbox_1shot")
            ),
        )
        self.key = tape.keys(_layout(5), "bucket", ())[0]
        self.inputs = _inputs(5, 31)
        self.capture_graph = FakeGraph()

    def _prime(self, encode, *, remote_routes=True, free=16384, retained=32):
        def gather(group, local):
            self.assertIs(group, self.group)
            remote = local if local is True or remote_routes else None
            return [local, local, remote, local]

        def validate_native(native):
            native.routes.append(("tp:0", "inbox_1shot", (256, 8), torch.bfloat16))
            return nullcontext()

        with (
            patch.object(tape, "_gather", side_effect=gather),
            patch.object(tape, "BreakableCUDAGraph", return_value=self.capture_graph),
            patch.object(tape, "BreakableCUDAGraphCapture", _record_callbacks),
            patch.dict(
                sys.modules,
                {
                    "sglang.srt.distributed.parallel_state": SimpleNamespace(
                        validate_graph_all_reduce=validate_native
                    ),
                },
            ),
            patch.multiple(
                torch.cuda,
                Stream=Mock(return_value=self.stream),
                current_stream=Mock(return_value=self.stream),
                mem_get_info=Mock(return_value=(free, 32768)),
                memory_reserved=Mock(return_value=100),
                graph_pool_handle=Mock(return_value=(10, 0)),
                memory_snapshot=Mock(return_value=[{"total_size": retained}]),
            ),
            patch.object(torch.autograd, "_profiler_enabled", return_value=False),
        ):
            self.pool.prime(self.key, self.inputs, encode, Mock(), (self.group,), 1)

    def test_cold_capture_and_cross_q_replay_only_use_live_kv_positions(self):
        side_effects = []
        attn = SimpleNamespace(n_local_heads=2, head_dim=4)
        model = SimpleNamespace(_collect_encoder_aux=Mock())
        model._apply_engram = Mock(side_effect=lambda *args: args[1] + 1)

        def attention(x, positions, batch, *, x_quant, encoder_qkv):
            side_effects.append((batch.slots, positions.tolist()))
            self.assertEqual(x.shape[0], positions.shape[0])
            self.assertTrue(all(y.shape[0] == positions.shape[0] for y in encoder_qkv))
            return x[:, :2, :4], None, None, False

        attn._attention_output = Mock(side_effect=attention)

        def encode(x, pos, ids):
            qkv = x[..., 0]
            o = tape.attention(attn, x, qkv, qkv, qkv)
            o = tape.engram(lambda: model._apply_engram, 3, o)
            tape.aux(model._collect_encoder_aux, o)
            return o

        self._prime(encode)
        self.assertIn(self.key, self.pool.entries)
        self.assertEqual(
            self.group.ca_comm.prepare_hip_graph_route.call_args.args[0].shape,
            (256, 8),
        )
        self.assertEqual(len(self.capture_graph.callbacks), 3)
        self.assertFalse(side_effects)
        model._apply_engram.assert_not_called()
        model._collect_encoder_aux.assert_not_called()
        static = self.pool.entries[self.key].inputs
        for rows, offset in ((5, 100), (3, 800), (9, 200)):
            x, pos, ids = _inputs(rows, offset)
            batch = SimpleNamespace(slots=tuple(range(offset, offset + rows)))
            hashes = torch.ones(rows, 2)
            live = tape.Live(batch, pos, ids, hashes, None, object())
            output = self.pool.run(
                self.key, (x, pos, ids), live, lambda out, capacity, q: out[:q].clone()
            )
            torch.testing.assert_close(output, x[:, :2, :4] + 1)
            self.assertEqual(side_effects[-1], (batch.slots, pos.tolist()))
            self.assertIs(model._apply_engram.call_args.args[2], ids)
            self.assertIs(model._apply_engram.call_args.args[4], hashes)
            self.assertEqual(
                model._collect_encoder_aux.call_args.args[0].shape[0], rows
            )
            self.assertTrue(all(t[rows:].count_nonzero() == 0 for t in static))
        self.assertEqual(len(side_effects), 3)
        self.assertEqual(len(self.pool.entries), 1)

    def test_rank_disagreement_on_q_candidate_or_stream_does_not_replay(self):
        for remote in ((self.key, False, 6), (None, False, 5), (self.key, True, 5)):
            with (
                self.subTest(remote=remote),
                patch.object(
                    tape, "_gather", side_effect=lambda _, local: [local] * 3 + [remote]
                ),
            ):
                self.assertEqual(
                    self.pool.select(self.group, self.inputs, (self.key,)),
                    (None, False),
                )

    def test_capture_failure_or_rank_rejection_keeps_exact_available(self):
        self._prime(lambda *_: object(), remote_routes=False)
        self.assertNotIn(self.key, self.pool.entries)
        self.assertIn(self.key, self.pool.rejected)
        self.capture_graph.reset.assert_called_once()
        self.capture_graph.replay.assert_not_called()
        self.assertFalse(tape.recording())
        exact = tape.keys(_layout(5), "exact", ())[0]
        with patch.object(tape, "_gather", side_effect=lambda _, v: [v] * 4):
            self.assertEqual(
                self.pool.select(self.group, self.inputs, (self.key, exact)),
                (exact, False),
            )
        self.key = exact
        self._prime(Mock(side_effect=RuntimeError("HIP capture failed")))
        self.assertIn(exact, self.pool.rejected)
        self.assertFalse(tape.recording())

    def test_cold_reserve_warm_entry_cap_and_allocator_budget(self):
        encode = Mock(return_value=object())
        self._prime(encode, free=4096)
        encode.assert_not_called()
        self._prime(encode, retained=65536)
        encode.assert_called_once()
        self.assertIn(self.key, self.pool.rejected)
        self.pool.clear()
        self._prime(encode)
        self.assertIn(self.key, self.pool.entries)
        self.assertGreater(self.pool.bytes, 0)
        self.key = tape.keys(_layout(5), "exact", ())[0]
        self._prime(encode)
        self.assertEqual(encode.call_count, 2)
        self.assertNotIn(self.key, self.pool.entries)
        self.pool.clear()
        self.assertEqual(self.pool.entries, {})
        self.assertEqual(self.pool.bytes, 0)

    def test_replay_error_is_fatal_and_never_reruns_a_live_break(self):
        self.capture_graph.callbacks.extend(
            [Mock(), Mock(side_effect=RuntimeError("late segment failed"))]
        )
        self._prime(lambda *args: object())
        x, pos, ids = self.inputs
        finish = Mock()
        with self.assertRaisesRegex(RuntimeError, "late segment failed"):
            self.pool.run(
                self.key,
                (x, pos, ids),
                tape.Live(None, pos, ids, None, None, None),
                finish,
            )
        self.capture_graph.callbacks[0].assert_called_once()
        finish.assert_not_called()
        self.assertIsNone(tape._LIVE.get())

    def test_real_q_break_output_has_shape_contract(self):
        attn = SimpleNamespace(
            _attention_output=Mock(
                return_value=(torch.empty(8, 2, 4), None, None, False)
            )
        )
        x, pos, ids = _inputs(5)
        physical, _, _ = _inputs(8)
        token = tape._LIVE.set(tape.Live(None, pos, ids, None, None, None))
        try:
            with self.assertRaisesRegex(ValueError, "real-Q"):
                tape.attention.run_eager(
                    attn, physical, physical[..., 0], None, None, out=physical[:, :2]
                )
        finally:
            tape._LIVE.reset(token)

    def test_initial_segment_failure_restores_graph_context(self):
        class FakeStream:
            def wait_stream(self, other):
                pass

        device = SimpleNamespace(
            Stream=FakeStream, stream=lambda _: nullcontext(), current_stream=FakeStream
        )
        original_wait = FakeStream.wait_stream
        with (
            patch.object(bcg, "get_device_module", return_value=device),
            patch.object(bcg, "_device_graph_cls", return_value=Mock),
            patch.object(
                bcg.BreakableCUDAGraphCapture,
                "_begin_new_segment",
                side_effect=RuntimeError("capture_begin failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "capture_begin failed"),
            bcg.BreakableCUDAGraphCapture(
                bcg.BreakableCUDAGraph(), stream=FakeStream()
            ),
        ):
            self.fail("unexpected capture")
        self.assertIsNone(bcg.get_breakable_capture_recorder())
        self.assertIsNone(bcg._current_stream_var.get())
        self.assertIs(FakeStream.wait_stream, original_wait)
