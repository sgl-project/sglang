"""Single-GPU live update checks using the current checkout, without model weights."""

import json
import os
import runpy
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import msgspec  # noqa: E402
import torch  # noqa: E402

from sglang.kernels.ops.activation.activation import (  # noqa: E402
    gelu_tanh_and_mul,
    silu_and_mul,
)
from sglang.srt.live_update.cuda_graph import driver, rank, recapture, rpc  # noqa: E402
from sglang.srt.live_update.cuda_graph.capture import (  # noqa: E402
    CapturedNode,
    _warmup_key,
)
from sglang.srt.live_update.cuda_graph.probe import (  # noqa: E402
    ReplayCheck,
    probe,
    swap_from_probes,
    verify_collective_op_swap,
    verify_collective_swap,
    verify_op_swap,
    verify_region_swap,
    verify_swap,
)
from sglang.srt.live_update.cuda_graph.rank import graph_swaps  # noqa: E402
from sglang.srt.live_update.cuda_graph.recording import _freeze_value  # noqa: E402
from sglang.srt.live_update.cuda_graph.region_swap import (  # noqa: E402
    _check_region_tensor,
    region_launch,
)
from sglang.srt.live_update.cuda_graph.registry import (  # noqa: E402
    OpSite,
    TensorMeta,
    get_registry,
    materialize_value,
    region_copy_binding,
    scratch_value,
)
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    GraphPlan,
    GraphRollbackError,
    GraphUpdateRefused,
    KernelCommunication,
    KernelRef,
    Launch,
    OpSwap,
    RegionSwap,
    is_random,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep  # noqa: E402
from sglang.srt.live_update.kernels import KernelBuild  # noqa: E402
from sglang.srt.model_executor.runner.shape_key import ShapeKey  # noqa: E402
from sglang.srt.model_executor.runner_utils.recapture_warmup import (  # noqa: E402
    decode_recapture,
    warmup_iterations,
)
from sglang.test.ci.ci_register import register_cuda_ci  # noqa: E402
from sglang.test.test_utils import CustomTestCase  # noqa: E402

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

ACT = "sglang.kernels.ops.activation.activation:"
PARAMS = dict(
    old=ACT + "silu_and_mul", new=ACT + "gelu_tanh_and_mul", shapes=[[1, 128]]
)
PLAN = rpc._kernel_plan(PARAMS)


class TestGraphCoordination(CustomTestCase):
    def test_cuda_graph_demo_batching_and_failed_flush(self):
        playground = Path(__file__).resolve().parents[4] / "scripts/playground"
        for script in (
            playground / "live_update_cuda_graph_demo.py",
            playground / "live_update_cuda_graph_newso/demo.py",
        ):
            with (
                self.subTest(script=script),
                patch.object(sys, "path", sys.path.copy()),
                patch.dict(sys.modules, newso_silu=Mock()),
            ):
                self._check_demo_batching(script)

    def _check_demo_batching(self, script):
        flag = "enable_tokenizer_batch_encode"
        with tempfile.TemporaryDirectory() as out:
            argv = [str(script), "--out-dir", out, "--tp-size", "2"]
            for options, expected in [
                ({}, True),
                ({flag: False}, False),
                ({"enable_dynamic_batch_tokenizer": True}, None),
                ({"dp_size": 2}, None),
                ({"attn_dp_size": 2}, None),
                ({"dwdp_size": 2}, None),
            ]:
                args = argv + ["--engine-kwargs", json.dumps(options)]
                with (
                    self.subTest(options=options),
                    patch.dict(os.environ),
                    patch.object(sys, "argv", args),
                    patch("sglang.Engine", new_callable=Mock) as engine,
                ):
                    llm = engine.return_value
                    llm.flush_cache.return_value = Mock(success=False, message="busy")
                    llm.generate.side_effect = AssertionError(
                        "generated after failed flush"
                    )
                    with self.assertRaisesRegex(RuntimeError, "busy"):
                        runpy.run_path(str(script), run_name="__main__")
                    kwargs = engine.call_args.kwargs
                    if expected is None:
                        self.assertNotIn(flag, kwargs)
                    else:
                        self.assertIs(kwargs[flag], expected)
                    llm.shutdown.assert_called_once_with()

    def test_inferred_grid_must_match_the_captured_shape_before_replay(self):
        # The initial shapes fit a 2x rule, but a partially filled last CTA
        # needs just three blocks at the additional captured shape.
        def launch(n):
            return Launch(grid=(n, 1, 1), block=(128, 1, 1))

        old, new = KernelRef(name="old", func=1), KernelRef(name="new", func=2)
        step = GraphStep(updater=Mock())
        step.updater.registry.entries.return_value = [Mock()]
        with (
            patch.object(rpc, "_rank", return_value=0),
            patch.object(rpc, "_gather", side_effect=lambda vote: [vote]),
            patch.object(
                rpc,
                "_calls",
                side_effect=[
                    [[(old, launch(1))], [(old, launch(4))]],
                    [[(new, launch(2))], [(new, launch(8))]],
                ]
                * 2,
            ),
            patch.object(driver, "kernel_nodes", return_value=[Mock(func=1)]),
            patch.object(rpc, "activation_site", return_value=(3, 128, launch(2))),
            patch.object(rpc, "_activation_calls", return_value=(None, Mock(), Mock())),
            patch.object(
                rpc, "probe", side_effect=[[(old, launch(2))], [(new, launch(3))]]
            ),
            patch.object(rpc, "canary") as canary,
        ):
            params = dict(PARAMS, shapes=[[4, 128], [16, 128]], infer_launch=True)
            for enabled, reason in (
                (True, "launch changed at 3x128"),
                (False, "requires a canary"),
            ):
                result = rpc._swap(step, dict(params, canary=enabled))
                self.assertFalse(result["applied"])
                self.assertIs(step.graph_plan.action, GraphAction.RECAPTURE)
                self.assertIn(reason, step.graph_plan.reasons[0])
            canary.assert_not_called()

    def test_registry_adapter_and_recording_share_dispatch_and_sites(self):
        from sglang.srt.live_update.cuda_graph import recording, region_record, registry

        # Adapters import the decorator from registry; verification reads it
        # through recording and must recognize the same specialization.
        dispatch = registry.RegionDispatch("silu", static=True)

        @dispatch
        def launcher(x):
            return x

        self.assertIs(recording.region_dispatch(launcher), dispatch)
        self.assertIs(registry.OpSite, recording.OpSite)
        self.assertIs(registry.TensorMeta, recording.TensorMeta)
        self.assertIs(registry.region_barrier, region_record.region_barrier)
        self.assertIs(registry.upload_region_table, region_record.upload_region_table)

    def test_private_copy_mapping_only_authorizes_removal_in_original_site(self):
        src = TensorMeta(100, (16,), (1,), torch.float32, 0)
        dst = replace(src, ptr=500, shape=(32,))
        site = OpSite(
            "pad",
            (),
            (src,),
            {"out": (replace(src, ptr=200),)},
            private_copies=((src, dst),),
        )
        with (
            patch.object(torch.cuda, "current_device", return_value=0) as device,
            patch.object(
                driver, "device_copy", return_value=driver.DeviceCopy(100, 564, 64)
            ) as desc,
        ):
            region_copy_binding(site, None, removing=True)
            with self.assertRaises(ValueError):
                region_copy_binding(site, None)
            with self.assertRaises(ValueError):
                region_copy_binding(replace(site, replaced=True), None, removing=True)
            device.return_value = 1
            with self.assertRaises(ValueError):
                region_copy_binding(site, None, removing=True)
            device.return_value = 0
            for invalid in (
                (100, 565, 64),
                (100, 499, 64),
                (101, 500, 64),
                (100, 500, 63),
                (500, 100, 64),
                (100, 100, 64),
            ):
                desc.return_value = driver.DeviceCopy(*invalid)
                with self.assertRaises(ValueError):
                    region_copy_binding(site, None, removing=True)

    def test_removed_copy_may_read_but_not_import_an_old_intermediate(self):
        src = TensorMeta(100, (16,), (1,), torch.float32, 0)
        site = OpSite("copy", (), (src,), {"out": (replace(src, ptr=200),)})
        with (
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(
                driver, "device_copy", return_value=driver.DeviceCopy(500, 200, 64)
            ) as desc,
            patch.object(driver, "check_local_allocation") as check,
        ):
            region_copy_binding(site, None, removing=True)
            check.assert_called_once_with(500, 64)
            with self.assertRaisesRegex(ValueError, "outside allowed"):
                region_copy_binding(site, None)
            for start, end in ((140, 200), (500, 100), (500, 800)):
                desc.return_value = driver.DeviceCopy(start, end, 48)
                with self.assertRaises(ValueError):
                    region_copy_binding(site, None, removing=True)
            check.assert_called_once()

    def test_region_copy_binds_slots_offsets_size_and_scratch(self):
        def launch(src, dst, size, base=0, device=0):
            def tensor(ptr):
                return TensorMeta(base + ptr, (16,), (1,), torch.float32, device)

            site = OpSite(
                "copy",
                (),
                (tensor(100),),
                {"out": (tensor(200),), "scratch": tensor(300)},
            )
            node = CapturedNode("memcpy", None)
            with (
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(
                    driver,
                    "device_copy",
                    return_value=driver.DeviceCopy(base + src, base + dst, size),
                ),
            ):
                return region_launch(site, [node])

        key = launch(100, 200, 32)
        self.assertEqual(key, launch(100, 200, 32, base=4096))
        for copy in (
            (104, 200, 32),
            (100, 204, 32),
            (100, 200, 16),
            (100, 300, 32),
            (300, 200, 32),
        ):
            self.assertNotEqual(key, launch(*copy))
        for copy in (
            (100, 100, 4),
            (200, 100, 32),
            (132, 200, 33),
            (100, 240, 25),
            (50, 200, 16),
            (100, 900, 16),
            (300, 316, 32),
        ):
            with self.subTest(copy=copy), self.assertRaises(GraphUpdateRefused):
                launch(*copy)
        with self.assertRaisesRegex(GraphUpdateRefused, "current CUDA device"):
            launch(100, 200, 32, device=1)

    def test_pitched_copy_binds_geometry_and_both_full_spans(self):
        x = TensorMeta(100, (32,), (1,), torch.float32, 0)
        site = OpSite("box", (), (x,), {"out": (replace(x, ptr=400),)})
        layout = (0, 0, 0, 16, 4)
        box = driver.DeviceCopy(100, 400, 8, 4, 2, layout, layout)
        with (
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(driver, "device_copy") as desc,
        ):

            def key(copy):
                desc.return_value = copy
                return region_launch(site, [CapturedNode("memcpy", None)])

            for change in (
                dict(rows=3),
                dict(depth=1),
                dict(width=4),
                dict(source=(8, 0, 0, 16, 4)),
                dict(target=(0, 0, 0, 12, 4)),
            ):
                self.assertNotEqual(key(box), key(replace(box, **change)))
            for change in (
                dict(src=109),
                dict(dst=409),
                dict(dst=100),
                dict(src=900),
                dict(source=(9, 0, 0, 16, 4)),
                dict(target=(0, 1, 0, 16, 4)),
                dict(source=(0, 0, 1, 16, 4)),
                dict(target=(0, 0, 0, 16, 0)),
            ):
                with self.subTest(change=change), self.assertRaises(GraphUpdateRefused):
                    key(replace(box, **change))

    def test_region_output_tolerance_only_accepts_bounded_finite_error(self):
        want = torch.tensor([0.0, 100.0])
        got = torch.tensor([0.001, 100.5])
        with self.assertRaisesRegex(ValueError, "max_abs=0.5, max_rel=inf"):
            _check_region_tensor(got, want, "out")
        _check_region_tensor(got, want, "out", (0.002, 0.005))
        with self.assertRaisesRegex(ValueError, "max_abs"):
            _check_region_tensor(got, want, "out", (0.002, 0.001))
        for v in (float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                t = torch.tensor([v])
                _check_region_tensor(t, t, "out", (1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "byte-exact"):
            _check_region_tensor(got.int(), want.int(), "ids", (1, 1))
        with self.assertRaisesRegex(ValueError, "max_abs=0"):
            _check_region_tensor(torch.tensor([-0.0]), torch.tensor([0.0]), "state")

    def test_invalid_region_tolerance_is_refused_before_capture(self):
        swap = RegionSwap(region="test", communication=KernelCommunication.LOCAL)
        for policy in (
            {-1: (0, 1)},
            {0: (0, float("nan"))},
            {0: (True, 0)},
            {0: (-1, 0)},
            {0: (0, float("inf"))},
        ):
            with self.assertRaisesRegex(GraphUpdateRefused, "nonnegative"):
                verify_region_swap(swap, abs, abs, [], output_tolerances=policy)

    def test_region_variants_require_complete_fresh_canaries(self):
        swap = RegionSwap(
            region="test",
            communication=KernelCommunication.LOCAL,
            scratch_bytes=256,
            verified_variants={"a": ("scratch:256:stale",)},
        )
        primary = {"a": "scratch:256:0", "b": "scratch:256:1"}
        other = {"a": "scratch:256:2", "b": "scratch:256:1"}
        samples = [(torch.ones(2),), (torch.ones(3),)]

        def check(second):
            def canary(spec, ref, fn, inputs, *args):
                self.assertIs(inputs, samples)
                self.assertFalse(spec.verified_variants)
                return msgspec.structs.replace(
                    spec, verified=primary if fn is abs else second
                )

            with patch(
                "sglang.srt.live_update.cuda_graph.region_swap._verify_region_launcher",
                side_effect=canary,
            ):
                return verify_region_swap(
                    swap, abs, abs, samples, alternate_launchers=(torch.abs,)
                )

        self.assertEqual(check(other).verified_variants, {"a": ("scratch:256:2",)})
        incomplete = check({"a": other["a"]})
        self.assertFalse(incomplete.verified)
        self.assertIn("incomplete", incomplete.mismatches[0])

    def test_warmup_key_ignores_addresses_and_keyword_order(self):
        meta = TensorMeta(1024, (2, 3), (8, 1), torch.float32, 0)
        site = OpSite("op", (), ([meta],), {"out": meta, "scale": 2})
        other = replace(meta, ptr=2048)
        same = OpSite("op", (), ([other],), {"scale": 2, "out": other})
        keys = {_warmup_key(site)}
        self.assertIn(_warmup_key(same), keys)
        for change in (
            dict(shape=(3, 3)),
            dict(stride=(3, 1)),
            dict(dtype=torch.float16),
            dict(device_index=1),
        ):
            different = replace(site, args=([replace(meta, **change)],))
            self.assertNotIn(_warmup_key(different), keys)
        scaled = replace(site, kwargs={"out": meta, "scale": 3})
        self.assertNotIn(_warmup_key(scaled), keys)

    def test_storage_span_counts_padding_but_not_broadcast_repeats(self):
        meta = TensorMeta(1024, (2, 3), (8, 1), torch.float32, 0)
        self.assertEqual(meta.storage_numel(), 11)
        self.assertEqual(replace(meta, stride=(0, 1)).storage_numel(), 3)
        self.assertEqual(replace(meta, shape=(0, 3)).storage_numel(), 0)
        self.assertEqual(replace(meta, shape=(), stride=()).storage_numel(), 1)

    def test_recapture_warmup_is_scoped_and_keeps_barriers(self):
        model = SimpleNamespace(
            decode_cuda_graph_runner=SimpleNamespace(capture_bs=[1, 2, 8])
        )
        runner = SimpleNamespace(model_runner=model, max_bs=8)
        backend = Mock(_cuda_graph_runner=runner)

        def runs(size, needs_output=False, **kwargs):
            return list(
                warmup_iterations(
                    backend, ShapeKey(size, **kwargs), needs_output=needs_output
                )
            )

        self.assertEqual(runs(1), [False, True])
        for steps in (0, 1, 2):
            with decode_recapture(model, steps) as stats:
                self.assertEqual(runs(8), [False, True])
                backend.reset_mock()
                self.assertEqual(len(runs(2)), steps)
                self.assertEqual(backend._tp_group.barrier.call_count, max(1, steps))
                self.assertEqual(
                    backend._device_module.synchronize.call_count, max(1, steps)
                )
                self.assertEqual((stats.shapes, stats.forwards), (2, 2 + steps))
                self.assertEqual(runs(1, needs_output=True), [False, True])
                self.assertEqual(runs(1, variant_label="lora"), [False, True])
                self.assertEqual(runs(4), [False, True])  # not previously captured
        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            with decode_recapture(model, 0):
                runs(8)
                raise RuntimeError("capture failed")
        self.assertEqual(runs(1), [False, True])

    def test_recapture_warmup_must_be_explicit(self):
        with (
            patch.object(rpc, "_STEP", GraphStep(Mock())),
            patch.object(rpc.registry, "enabled", return_value=True),
        ):
            with self.assertRaisesRegex(ValueError, "recapture_warmup"):
                rpc.handle(dict(op="swap", recapture_warmup=0, **PARAMS))
            for value in (True, -1, 3, "1"):
                with self.assertRaisesRegex(ValueError, "recapture_warmup"):
                    rpc.handle(
                        dict(
                            op="swap",
                            recapture="always",
                            recapture_warmup=value,
                            **PARAMS,
                        )
                    )

    def test_recapture_preflight_votes_before_releasing_graphs(self):
        step = GraphStep(Mock())
        model, flush = Mock(), Mock()
        site = SimpleNamespace(fn=object())
        swap = recapture.DecodeSwap(site, "fn", site.fn, object(), 1, 2)
        layout = ("full", (1, 8))
        with (
            patch.object(recapture, "_layout", return_value=layout),
            patch.object(recapture, "_inventory", return_value=(2, 4, 0)),
            patch.object(
                rank,
                "control_gather",
                return_value=[(layout, None), (None, "peer refused")],
            ),
            self.assertRaisesRegex(GraphUpdateRefused, "peer refused"),
        ):
            recapture.recapture_decode(step, model, lambda: swap, flush)
        model.recapture_decode_cuda_graph.assert_not_called()
        flush.assert_not_called()
        self.assertIs(site.fn, swap.before)
        self.assertIsNone(step.rollback_error)

    def test_recapture_verification_failure_requires_restart(self):
        step = GraphStep(Mock())
        model = Mock()
        model.decode_cuda_graph_runner.capture_bs = [1, 8]
        site = SimpleNamespace(fn=object())
        swap = recapture.DecodeSwap(site, "fn", site.fn, object(), 1, 2)
        with (
            patch.object(recapture, "_layout", return_value=("full", (1, 8))),
            patch.object(recapture, "_inventory", return_value=(2, 4, 0)),
            patch.object(rank, "control_gather", side_effect=lambda x: [x]),
            self.assertRaisesRegex(GraphRollbackError, "coverage changed"),
        ):
            recapture.recapture_decode(step, model, lambda: swap, lambda: True)
        model.recapture_decode_cuda_graph.assert_called_once()
        self.assertIn("restart", step.rollback_error)
        self.assertEqual(step.pending, 0)

    def test_recapture_refuses_unreproducible_graph_edits(self):
        step = GraphStep(Mock())
        step.graph_plan = GraphPlan(action=GraphAction.PATCH)
        step.updater.apply.return_value.action = GraphAction.PATCH
        step.rebuild()
        with self.assertRaisesRegex(GraphUpdateRefused, "undo history"):
            rpc._prepare_decode_swap(step, PARAMS)
        step.retire()
        with self.assertRaisesRegex(GraphUpdateRefused, "graph edits"):
            rpc._prepare_decode_swap(step, PARAMS)

    def test_bench_details_cover_only_sampled_graphs(self):
        step = GraphStep(Mock())
        step.updater.registry.entries.return_value = [
            Mock(tag="prefill", installed=1),
            Mock(tag="decode", installed=0),
            Mock(tag="decode", installed=2),
            Mock(tag="decode", installed=3),
        ]
        params = dict(graphs=2, repeats=1, iters=1)
        with patch.object(torch.cuda, "Event") as event:
            event.return_value.elapsed_time.side_effect = [0.01, 0.02] * 2
            basic = rpc._bench(step, params)
            detailed = rpc._bench(step, dict(params, details=True))
        self.assertEqual(basic, dict(tag="decode", us=[10, 20], installed=2))
        self.assertEqual(
            detailed.pop("details"),
            [
                dict(index=0, us=10, replaced=False),
                dict(index=1, us=20, replaced=True),
            ],
        )
        self.assertEqual(detailed, basic)

    def test_single_rank_skips_transport_but_cannot_approve_collectives(self):
        with (
            patch.object(torch.distributed, "is_initialized", return_value=False),
            patch.object(
                torch.distributed, "all_gather_object", side_effect=AssertionError
            ),
            patch.object(torch.distributed, "barrier", side_effect=AssertionError),
        ):
            self.assertEqual(rank.gather("local"), ["local"])
            self.assertEqual(rank.control_gather("local"), ["local"])
            self.assertFalse(rank.collective_agree(True))
            rank.barrier()

    def test_rpc_votes_without_sharing_local_handles(self):
        step = GraphStep(Mock())
        local = GraphPlan(action=GraphAction.PATCH, source_modules=(42,))
        step.updater.plan.return_value = local
        with patch.object(
            rpc, "_gather", return_value=[(None, None), ((), None)]
        ) as vote:
            agreed = rpc._decide(step, PARAMS, dict)
        vote.assert_called_once_with((None, None))
        self.assertIs(agreed, step.graph_plan)
        self.assertTrue(agreed.release_graphs)
        self.assertEqual(agreed.reasons, ("another rank recaptures",))

        with patch.object(
            rpc, "_gather", return_value=[(None, None), (None, "peer error")]
        ):
            with self.assertRaisesRegex(RuntimeError, "peer error"):
                rpc._decide(step, PARAMS, dict)
        self.assertIsNone(step.graph_plan)

    def test_failed_apply_preserves_earlier_receipts(self):
        step = GraphStep(Mock())
        step.graph_plan = GraphPlan(action=GraphAction.PATCH)
        previous = step.rebuild()
        step.updater.apply.return_value = Mock()
        with patch.object(
            rpc, "_gather", side_effect=[[None, "peer failed"], [None, None]]
        ):
            with self.assertRaisesRegex(RuntimeError, "peer failed"):
                rpc._commit(step, step.graph_plan, {})
        step.updater.undo.assert_called_once_with(step.updater.apply.return_value)
        self.assertEqual(step.pending, 1)
        self.assertIs(step.undo(), previous)

    def test_missing_binding_participates_in_apply_and_cleanup_votes(self):
        step = GraphStep(Mock())
        step.graph_plan = GraphPlan(action=GraphAction.PATCH)
        bindings = SimpleNamespace(active="original")
        with (
            patch.object(rpc, "_SITES", []),
            patch.object(rpc, "_resolve", side_effect=lambda key: (bindings, key)),
            patch.object(rpc, "_gather", side_effect=lambda x: [x, None]) as vote,
        ):
            with self.assertRaisesRegex(RuntimeError, "commit undone.*missing"):
                rpc._commit(step, step.graph_plan, {}, site=("active", "missing"))
            self.assertEqual(vote.call_count, 2)
            self.assertEqual((step.pending, len(rpc._SITES)), (0, 0))
            self.assertEqual(bindings.active, "original")
            step.updater.apply.assert_not_called()

    def test_removed_rpc_options_cannot_publish_a_swap(self):
        step = GraphStep(Mock())
        with (
            patch.object(rpc, "_STEP", step),
            patch.object(rpc.registry, "enabled", return_value=True),
        ):
            with self.assertRaisesRegex(ValueError, "unknown graph operation"):
                rpc.handle({"op": "compact"})
            with self.assertRaisesRegex(ValueError, "no longer supported"):
                rpc.handle({"op": "swap", "compact": True, **PARAMS})
        step.updater.apply.assert_not_called()

    def test_second_swap_failure_preserves_first_on_both_ranks(self):
        for local_failure in (False, True):
            step = GraphStep(Mock())
            step.graph_plan = GraphPlan(action=GraphAction.PATCH)
            previous, retry = Mock(), Mock()
            failed = RuntimeError("install failed") if local_failure else Mock()
            step.updater.apply.side_effect = [previous, failed, retry]
            bindings = SimpleNamespace(active="original", a="first", b="second")
            peer = iter(
                [None, None if local_failure else "peer install failed", None, None]
            )
            with (
                patch.object(rpc, "_SITES", []),
                patch.object(rpc, "_resolve", side_effect=lambda key: (bindings, key)),
                patch.object(
                    rpc, "_gather", side_effect=lambda x: [x, next(peer)]
                ) as vote,
            ):
                rpc._commit(step, step.graph_plan, {}, site=("active", "a"))
                step.graph_plan = GraphPlan(action=GraphAction.REINSTANTIATE)
                with self.assertRaisesRegex(RuntimeError, "commit undone"):
                    rpc._commit(step, step.graph_plan, {}, site=("active", "b"))
                self.assertEqual(vote.call_count, 3)
                self.assertEqual((step.pending, len(rpc._SITES)), (1, 1))
                self.assertEqual(bindings.active, "first")
                self.assertEqual(step.updater.undo.call_count, int(not local_failure))
                rpc._commit(step, step.graph_plan, {}, site=("active", "b"))
                self.assertEqual((step.pending, len(rpc._SITES)), (2, 2))
                self.assertEqual(bindings.active, "second")
                rpc._undo(step, {})
                step.updater.undo.assert_called_with(retry)
                self.assertEqual(bindings.active, "first")
                rpc._undo(step, {})
                step.updater.undo.assert_called_with(previous)
                self.assertEqual(bindings.active, "original")
                self.assertEqual((step.pending, len(rpc._SITES)), (0, 0))

    def test_swap_cleanup_failure_requires_recapture_everywhere(self):
        for failure in ("internal", "peer", "undo"):
            step = GraphStep(Mock())
            step.graph_plan = GraphPlan(action=GraphAction.REINSTANTIATE)
            if failure == "internal":
                step.updater.apply.side_effect = GraphRollbackError("restore failed")
            elif failure == "undo":
                step.updater.undo.side_effect = RuntimeError("restore failed")
            else:
                step.updater.apply.side_effect = RuntimeError("install failed")
            with (
                patch.object(rpc, "_STEP", step),
                patch.object(rpc, "_SITES", []),
                patch.object(rpc.registry, "enabled", return_value=True),
                patch.object(rpc, "_gather") as vote,
            ):
                peer = iter(
                    [
                        "install failed" if failure == "undo" else None,
                        "restore failed" if failure == "peer" else None,
                    ]
                )
                vote.side_effect = lambda x: [x, next(peer)]
                with self.assertRaisesRegex(GraphRollbackError, "restore failed"):
                    rpc._commit(step, step.graph_plan, {})
                self.assertTrue(step.graph_plan.release_graphs)
                self.assertFalse(rpc._SITES)
                with self.assertRaisesRegex(GraphRollbackError, "recapture required"):
                    rpc.handle({"op": "undo"})
                self.assertEqual(vote.call_count, 2)


class TestGraphSafety(CustomTestCase):
    def setUp(self):
        super().setUp()
        get_registry().arm()
        self.step = GraphStep()
        self.swap = swap_from_probes(
            rpc._calls(PARAMS["old"], PARAMS),
            rpc._calls(PARAMS["new"], PARAMS),
            pdl_safe=True,
            communication=KernelCommunication.LOCAL,
        )

    def test_automatic_forward_return_replay_and_undo(self):
        self._exercise_forward_boundary(interior=False)

    def test_automatic_ffn_input_replay_and_undo(self):
        import sys

        if sys.version_info[:2] != (3, 12):
            self.skipTest("requires the reviewed CPython 3.12 CALL layout")
        self._exercise_forward_boundary(interior=True)

    def test_automatic_unary_region_replay_and_undo(self):
        import sys

        if sys.version_info[:2] != (3, 12):
            self.skipTest("requires the reviewed CPython 3.12 CALL layout")
        self._exercise_forward_boundary(interior=False, region=True)

    def test_automatic_gate_region_replay_and_undo(self):
        import sys

        if sys.version_info[:2] != (3, 12):
            self.skipTest("requires the reviewed CPython 3.12 CALL layout")
        self._exercise_forward_boundary(interior=False, region=True, gate=True)

    def test_automatic_paired_region_replay_and_undo(self):
        import sys

        if sys.version_info[:2] != (3, 12):
            self.skipTest("requires the reviewed CPython 3.12 CALL layout")
        self._exercise_forward_boundary(
            interior=False, region=True, gate=True, paired=True
        )

    def test_automatic_linear_region_replay_and_undo(self):
        import sys

        if sys.version_info[:2] != (3, 12):
            self.skipTest("requires the reviewed CPython 3.12 CALL layout")
        self._exercise_forward_boundary(interior=False, region=True, linear=True)

    def _exercise_forward_boundary(
        self, *, interior, region=False, gate=False, paired=False, linear=False
    ):
        import sys

        from sglang.srt.live_update import recorder
        from sglang.srt.live_update.cuda_graph import observer
        from sglang.srt.live_update.cuda_graph.forward import (
            STAGE_PREPARE,
            forward_swaps,
            prepare_op,
            return_op,
        )
        from sglang.srt.live_update.plan import FunctionPlan, Level, Plan

        if not hasattr(sys, "monitoring"):
            self.skipTest("live update requires Python 3.12")
        root = observer._ROOT
        path = "srt/layers/example.py"
        key = path + "::Layer.forward"
        old = """class Layer:
    def forward(self, x):
        y = x.neg()
        return y
"""
        new = old.replace("return y", "y.add_(3)\n        return y")
        if region:
            new = old.replace("x.neg()", "x.tanh()\n        y.neg_()")
        if linear:
            old = old.replace(
                "y = x.neg()", "a = x.neg()\n        b = a.abs()\n        y = b.neg()"
            )
            new = old.replace("x.neg()", "x.tanh()\n        a.neg_()").replace(
                "b.neg()", "b.sigmoid()"
            )
        if gate:
            old = old.replace(
                "y = x.neg()",
                "g = x.sigmoid()\n        t = g.mul(x)\n        y = t.neg()",
            )
            new = old.replace("g.mul(x)", "g.sub(x)\n        t.tanh_()")
            if paired:
                new = new.replace("y = t.neg()", "y = t.abs()\n        y.neg_()")
        ns = {}
        if interior:
            producer = """class StageBoundary:
    def prepare(self, x, batch):
        return x + 1
"""
            exec(compile(producer, root + STAGE_PREPARE.split("::")[0], "exec"), ns)
            old = """class Layer:
    def forward(self, hidden_states, forward_batch=None):
        hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        y = hidden_states.neg()
        return y
"""
            new = old.replace(
                "y = hidden_states.neg()",
                "hidden_states.mul_(2)\n        y = hidden_states.neg()",
            ).replace(
                "hidden_states = self.ffn_boundary",
                "hidden_states.mul_(3)\n        hidden_states = self.ffn_boundary",
            )
        exec(compile(old, root + path, "exec"), ns)  # noqa: S102 - fixed fixture
        layer = ns["Layer"]()
        if interior:
            layer.attn_boundary = layer.ffn_boundary = ns["StageBoundary"]()
        x = torch.arange(32, device="cuda", dtype=torch.float32).view(2, 16)
        layer.forward(x)
        g = torch.cuda.CUDAGraph()
        self.addCleanup(g.reset)
        with (
            get_registry().scope("decode"),
            torch.cuda.graph(g),
        ):
            a = layer.forward(x)
            b = layer.forward(x)
            y = a + b

        entries = get_registry().entries()
        entry = next(e for e in entries if e.graph() is g)
        self.assertEqual(entry.forward_returns[return_op(key)], 2)
        mappings = forward_swaps(key, old, new, entries)
        if interior:
            expected = [prepare_op(key, n) for n in ("attn_boundary", "ffn_boundary")]
            self.assertEqual([swap.op for swap, _ in mappings], expected)
            for name in expected:
                self.assertEqual(entry.forward_returns[name], 2)
        fn = FunctionPlan(
            function=key, level=Level.MODEL_FORWARD, stages={recorder.Stage.GRAPHS: ()}
        )
        plan = Plan(
            level=Level.MODEL_FORWARD, functions=(fn,), rerun=(recorder.Stage.GRAPHS,)
        )
        gp = self.step.decide(plan=plan, swaps=[swap for swap, _ in mappings])
        if region:
            self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
            self.assertEqual(len(mappings), 2 if paired or linear else 1)
            impls = {swap.region: launch for swap, launch in mappings}
            for name in impls:
                self.assertEqual(sum(s.op == name for s in entry.sites), 2)
            if paired:
                stale = list(entry.sites)
                stale.remove(next(s for s in stale if s.op == mappings[0][0].region))
                with patch.object(entry, "sites", stale):
                    with self.assertRaisesRegex(
                        GraphUpdateRefused, "stale region site count"
                    ):
                        self.step.updater.apply(gp, op_impls=impls)
            self.step.rebuild(op_impls=impls)
            expected = -2 * (x.sigmoid() - x).tanh() if gate else -2 * x.tanh()
            if paired:
                expected = -expected.abs()
            if linear:
                expected = 2 * x.tanh().neg().abs().sigmoid()
        else:
            self.assertIs(gp.action, GraphAction.PATCH, gp.reasons)
            self.step.rebuild(op_impls={swap.op: launch for swap, launch in mappings})
            expected = -4 * (3 * (x + 1) + 1) if interior else 2 * (3 - x)
        g.replay()
        self.assertTrue(torch.equal(y, expected))
        self.step.undo()
        g.replay()
        initial = -2 * (x + 2) if interior else -2 * x
        if gate:
            initial = -2 * (x.sigmoid() * x)
        self.assertTrue(torch.equal(y, initial))

    def test_local_jit_replay_rejects_equal_eager_with_different_arguments(self):
        from sglang.srt.live_update.cuda_graph.local_mapping import LocalMapping

        x = torch.full((128,), 2.0, device="cuda")
        y, z = x + 2, x + 1
        a, b = torch.empty_like(x), torch.empty_like(x)

        def old():
            return torch.add(x, y, out=a)

        def new():
            return torch.mul(x, z, out=b)

        # 2 + 4 == 2 * 3, but repointing the captured operands yields 2 * 4.
        self.assertTrue(torch.equal(old(), new()))
        ((ref, launch),) = probe(old, communication=KernelCommunication.LOCAL)
        mapping = LocalMapping([(ref.func, launch)])
        with self.assertRaisesRegex(GraphUpdateRefused, "repointed JIT launch"):
            mapping.check(old, new, original=ref)
        self.assertFalse(mapping.swaps)
        mapping.check(old, lambda: torch.add(x, y, out=b), original=ref)
        self.assertTrue(mapping.finish()[0].canary_verified)

    def test_triton_reprobe_after_cache_eviction_uses_captured_function(self):
        import gc
        from pathlib import Path

        from sglang.kernels.ops.moe import fused_moe_triton_kernels as moe
        from sglang.srt.live_update.cuda_graph.triton_moe import (
            MOE_PATH,
            build_triton_moe_swaps,
        )

        cache = moe._moe_sum_reduce_kernel.device_caches
        isolated = patch.dict(cache, clear=True)
        isolated.start()
        self.addCleanup(isolated.stop)
        self.addCleanup(get_registry().entries)
        x = torch.ones((4, 2, 128), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((4, 128), dtype=x.dtype, device=x.device)
        moe.moe_sum_reduce_triton(x, out, 1.0)
        g = torch.cuda.CUDAGraph()
        self.addCleanup(g.reset)
        with get_registry().scope("decode"), torch.cuda.graph(g):
            moe.moe_sum_reduce_triton(x, out, 1.0)
        entry = next(e for e in get_registry().entries() if e.graph() is g)
        self.assertEqual(len(entry.triton.launches), 1)
        (original,) = entry.triton.owners
        source = Path(moe.__file__).read_bytes()
        for _ in range(2):
            # Simulate activate/undo clearing the JIT cache between probes.
            cache.clear()
            gc.collect()
            swaps, targets = build_triton_moe_swaps(
                path=MOE_PATH,
                old_source=source,
                new_source=source,
                candidate=moe,
                entries=[entry],
                communication=KernelCommunication.LOCAL,
            )
            (swap,) = swaps
            self.assertEqual(swap.old.func, original)
            self.assertEqual(swap.covered_kernel_paths, (MOE_PATH,))
            self.assertIn(swap.new.func, targets)
            self.assertTrue(swap.canary_verified)
            self.assertFalse(swap.mismatches)
            out.zero_()
            g.replay()
            self.assertTrue(torch.equal(out, x.sum(dim=1)))

    def test_scratch_is_independent_but_materialize_reuses_storage(self):
        live = torch.ones((2, 8), device="cuda")[:, 1:4]
        frozen = _freeze_value(([live], 3))
        scratch = scratch_value(frozen)
        self.assertIsInstance(scratch, tuple)
        self.assertIsInstance(scratch[0], list)
        self.assertEqual(scratch[1], 3)
        buf = scratch[0][0]
        self.assertEqual(buf.stride(), live.stride())
        self.assertTrue(torch.equal(buf, torch.zeros_like(live)))
        buf.fill_(5)
        view = materialize_value(frozen)[0][0]
        self.assertEqual(view.data_ptr(), live.data_ptr())
        self.assertEqual(view.stride(), live.stride())
        self.assertTrue(torch.equal(view, torch.ones_like(live)))

    def capture(self, rows, fn=silu_and_mul):
        x = torch.randn(rows, 128, dtype=torch.bfloat16, device="cuda")
        g = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(g):
            y = fn(x).neg()
        self.addCleanup(g.reset)
        return g, x, y

    def test_empty_canary_cannot_certify_a_swap(self):
        with self.assertRaises(GraphUpdateRefused):
            verify_swap(self.swap, [], [])
        rejected = verify_collective_swap(self.swap, [], [])
        self.assertFalse(rejected.canary_verified or rejected.collective_verified)
        for verify in (verify_op_swap, verify_collective_op_swap):
            with self.assertRaises(GraphUpdateRefused):
                verify(
                    OpSwap(op="act", communication=KernelCommunication.LOCAL),
                    self.fail,
                    self.fail,
                    [],
                )

    def test_unknown_communication_never_runs_a_launcher(self):
        unknown = msgspec.structs.replace(
            self.swap, communication=KernelCommunication.UNKNOWN
        )
        with self.assertRaises(GraphUpdateRefused):
            probe(self.fail)

        def custom_allreduce():
            self.fail("marker conflict reached warmup")

        with self.assertRaises(GraphUpdateRefused):
            probe(custom_allreduce, communication=KernelCommunication.LOCAL)
        with self.assertRaises(GraphUpdateRefused):
            swap_from_probes([self.fail], [self.fail])
        with self.assertRaises(GraphUpdateRefused):
            verify_swap(unknown, [self.fail], [self.fail])
        with self.assertRaises(GraphUpdateRefused):
            verify_op_swap(
                OpSwap(op="opaque"), self.fail, self.fail, [((), {}, self.fail)]
            )
        with self.assertRaises(GraphUpdateRefused):
            verify_region_swap(RegionSwap(region="opaque"), self.fail, self.fail, [()])
        with self.assertRaises(GraphUpdateRefused):
            self.step.updater.apply(
                GraphPlan(action=GraphAction.PATCH, swaps=(unknown,))
            )
        with patch.object(rpc, "_resolve", side_effect=AssertionError):
            with self.assertRaises(GraphUpdateRefused):
                rpc._calls("custom:opaque", PARAMS)

    def test_rng_names_ignore_case(self):
        self.assertTrue(is_random("at::PhiloxCudaState"))
        self.assertTrue(is_random("CuRand"))
        self.assertFalse(is_random(self.swap.old.name))

    def test_patch_reuses_coverage_but_verifies_the_updated_template(self):
        g, x, y = self.capture(2)
        swap = rpc._verify_activations(self.step, self.swap, PARAMS)
        gp = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(gp.action, GraphAction.PATCH)
        # A write that silently did nothing must be caught by the real verify().
        with patch.object(driver, "set_params"):
            with self.assertRaisesRegex(RuntimeError, "still launch a replaced kernel"):
                self.step.updater.apply(gp)
        with patch.object(driver, "kernel_nodes", wraps=driver.kernel_nodes) as scan:
            receipt = self.step.updater.apply(gp)
        try:
            # Only verification needs a second full traversal after coverage.
            scan.assert_called_once()
            g.replay()
            self.assertTrue(torch.equal(y, gelu_tanh_and_mul(x).neg()))
        finally:
            self.step.updater.undo(receipt)
        g.replay()
        self.assertTrue(torch.equal(y, silu_and_mul(x).neg()))

    def test_partial_patch_restores_templates_and_replay(self):
        graphs = [self.capture(2), self.capture(3)]
        swap = rpc._verify_activations(self.step, self.swap, PARAMS)
        gp = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(gp.action, GraphAction.PATCH)
        original = driver.set_params
        calls = 0

        def fail_once(*args):
            nonlocal calls
            original(*args)
            calls += 1
            if calls == 2:
                raise RuntimeError("interrupted patch")

        with patch.object(driver, "set_params", fail_once):
            with self.assertRaisesRegex(RuntimeError, "interrupted patch"):
                self.step.updater.apply(gp)
        self.assertEqual(
            self.step.updater.inventory([swap]).kernel_nodes[swap.old.name], 2
        )
        for g, x, y in graphs:
            g.replay()
            self.assertTrue(torch.equal(y, silu_and_mul(x).neg()))

    def test_captured_shapes_and_late_same_grid(self):
        self.capture(2)
        self.capture(2)
        self.capture(5)
        swap = rpc._verify_activations(self.step, self.swap, PARAMS)
        self.assertEqual(
            [(r, c) for r, c, _ in swap.verified_activations], [(2, 128), (5, 128)]
        )
        plan = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(plan.action, GraphAction.PATCH, plan.reasons)
        self.assertEqual(msgspec.convert(msgspec.to_builtins(plan), GraphPlan), plan)
        # 2, 3 and 5 rows fit in one block. Matching grid sizes do not prove coverage.
        self.capture(3)
        with self.assertRaisesRegex(GraphUpdateRefused, "activation shape"):
            self.step.rebuild()
        self.assertTrue(self.step.decide(plan=PLAN, swaps=[swap]).release_graphs)

    def test_pdl_needs_evidence_at_every_shape_and_matching_live_ports(self):
        from sglang.kernels.jit.utils import is_arch_support_pdl

        if not is_arch_support_pdl():
            self.skipTest("requires programmatic dependent launch")
        x = torch.randn(7, 256, dtype=torch.bfloat16, device="cuda")
        g = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(g):
            y = silu_and_mul(silu_and_mul(x))
        self.addCleanup(g.reset)
        entry = next(e for e in get_registry().entries() if e.graph() is g)

        def edges():
            return [
                driver.pdl_signature(d)
                for _, _, d in driver.edges(entry.template)
                if driver.is_programmatic(d)
            ]

        swap = rpc._verify_activations(self.step, self.swap, PARAMS)
        self.assertTrue(swap.pdl_safe)
        self.assertEqual(edges(), [swap.verified_pdl])
        plan = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(plan.action, GraphAction.PATCH, plan.reasons)
        self.step.rebuild()
        try:
            self.assertEqual(edges(), [swap.verified_pdl])
            g.replay()
            self.assertTrue(torch.equal(y, gelu_tanh_and_mul(gelu_tanh_and_mul(x))))
        finally:
            self.step.undo()
        kind, src_port, dst_port = swap.verified_pdl
        stale = msgspec.structs.replace(
            swap, verified_pdl=(kind, src_port, dst_port + 1)
        )
        with self.assertRaisesRegex(GraphUpdateRefused, "PDL dependency"):
            self.step.updater.apply(msgspec.structs.replace(plan, swaps=(stale,)))
        self.assertTrue(self.step.decide(plan=PLAN, swaps=[stale]).release_graphs)

        # A later missing witness invalidates the earlier successful one.
        with patch.object(
            rpc, "activation_pdl_canary", side_effect=[swap.verified_pdl, None]
        ):
            fallback = rpc._verify_activations(self.step, self.swap, PARAMS)
        self.assertFalse(fallback.pdl_safe)
        self.assertIsNone(fallback.verified_pdl)
        plan = self.step.decide(plan=PLAN, swaps=[fallback])
        self.assertIs(plan.action, GraphAction.REINSTANTIATE, plan.reasons)
        self.step.rebuild()
        try:
            self.assertEqual(edges(), [])
            g.replay()
            self.assertTrue(torch.equal(y, gelu_tanh_and_mul(gelu_tanh_and_mul(x))))
        finally:
            self.step.undo()
        self.assertEqual(edges(), [swap.verified_pdl])
        g.replay()
        self.assertTrue(torch.equal(y, silu_and_mul(silu_and_mul(x))))

    def test_op_internal_pdl_requires_serialization(self):
        from sglang.kernels.jit.utils import is_arch_support_pdl

        if not is_arch_support_pdl():
            self.skipTest("requires programmatic dependent launch")

        def chain(x, tmp, out):
            silu_and_mul(x, tmp)
            silu_and_mul(tmp, out)

        x = torch.randn(7, 256, dtype=torch.bfloat16, device="cuda")
        tmp = silu_and_mul(x)
        out = silu_and_mul(tmp)
        op = verify_op_swap(
            OpSwap(op="chain", pdl_safe=False, communication=KernelCommunication.LOCAL),
            chain,
            chain,
            [((x, tmp, out), {}, lambda a, k, r: a[2])],
        )
        g = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(g):
            get_registry().record_op("chain", chain, x, tmp, out)
        self.addCleanup(g.reset)
        upd = self.step.updater
        inv = upd.inventory([op])
        self.assertEqual(inv.op_sites, {"chain": 1})
        self.assertEqual(inv.op_pdl_in_edges, {"chain": 1})
        gp = self.step.decide(plan=PLAN, swaps=[op])
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        with self.assertRaisesRegex(GraphUpdateRefused, "PDL"):
            upd.apply(
                msgspec.structs.replace(gp, action=GraphAction.PATCH),
                op_impls={"chain": chain},
            )
        self.step.rebuild(op_impls={"chain": chain})
        try:
            self.assertFalse(upd.inventory([op]).op_pdl_in_edges)
            x.normal_()
            g.replay()
            self.assertTrue(torch.equal(out, silu_and_mul(silu_and_mul(x))))
        finally:
            self.step.undo()
        self.assertEqual(upd.inventory([op]).op_pdl_in_edges, {"chain": 1})

    def test_missing_dependent_replay_requires_recapture(self):
        from sglang.kernels.jit.utils import is_arch_support_pdl

        if not is_arch_support_pdl():
            self.skipTest("requires programmatic dependent launch")
        g, x, y = self.capture(3)
        # Leave the poisoned scratch output untouched. The ordinary ABI canary
        # launches through the driver and should still pass.
        with patch.object(torch.cuda.CUDAGraph, "replay", return_value=None):
            result = rpc._swap(self.step, dict(PARAMS, pdl_safe=True))
        self.assertFalse(result["applied"])
        self.assertEqual(result["plan"]["action"], "recapture")
        self.assertIn(
            "dependent activation replay mismatch", result["plan"]["reasons"][0]
        )
        g.replay()
        self.assertTrue(torch.equal(y, silu_and_mul(x).neg()))

    def test_disabling_canary_cannot_authorize_pdl(self):
        g, x, y = self.capture(3)
        result = rpc._swap(self.step, dict(PARAMS, canary=False, pdl_safe=True))
        self.assertTrue(result["applied"], result["plan"]["reasons"])
        try:
            self.assertFalse(result["plan"]["swaps"][0]["pdl_safe"])
            g.replay()
            self.assertTrue(torch.equal(y, gelu_tanh_and_mul(x).neg()))
        finally:
            rpc._undo(self.step, {})

    def test_event_node_does_not_hide_an_activation(self):
        event = torch.cuda.Event(external=True)
        x = torch.randn(3, 128, dtype=torch.bfloat16, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(graph):
            y = silu_and_mul(x)
            event.record()
        swap = rpc._verify_activations(self.step, self.swap, PARAMS)
        plan = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(plan.action, GraphAction.PATCH, plan.reasons)
        self.step.rebuild()
        try:
            graph.replay()
            self.assertTrue(torch.equal(y, gelu_tanh_and_mul(x)))
        finally:
            self.step.undo()
            graph.reset()

    def build_swaps(self, *swaps, refs=None):
        adapter = SimpleNamespace(
            family="jit",
            graph_communication=lambda build: KernelCommunication.LOCAL,
            graph_kernels=Mock(return_value=[self.swap.old] if refs is None else refs),
            graph_swaps=Mock(return_value=swaps),
        )
        old = KernelBuild(
            name="act", family="jit", path="", digest="old", is_baseline=True
        )
        new = msgspec.structs.replace(
            old, path="new.so", digest="new", is_baseline=False
        )
        return graph_swaps([adapter], [old], [new])

    def test_adapter_must_declare_both_builds_before_probing(self):
        old = KernelBuild(name="opaque", family="jit", path="", digest="old")
        new = msgspec.structs.replace(old, digest="new")
        adapter = SimpleNamespace(
            family="jit", graph_kernels=Mock(), graph_swaps=Mock()
        )
        self.assertIsNone(graph_swaps([adapter], [old], [new]))
        for mode in (KernelCommunication.UNKNOWN, KernelCommunication.COLLECTIVE):
            adapter.graph_communication = Mock(
                side_effect=[KernelCommunication.LOCAL, mode]
            )
            self.assertIsNone(graph_swaps([adapter], [old], [new]))
        adapter.graph_kernels.assert_not_called()
        adapter.graph_swaps.assert_not_called()
        self.assertIsNone(
            self.build_swaps(
                msgspec.structs.replace(
                    self.swap, communication=KernelCommunication.COLLECTIVE
                )
            )
        )

    def test_build_covers_sibling_even_on_keep(self):
        swaps = self.build_swaps(self.swap)
        self.assertIsNotNone(swaps)
        self.assertEqual(
            swaps[0].source_modules, (driver.func_module(self.swap.old.func),)
        )
        plan = self.step.decide(plan=PLAN, swaps=swaps)
        self.assertIs(plan.action, GraphAction.KEEP)
        self.capture(2, gelu_tanh_and_mul)
        with self.assertRaisesRegex(GraphUpdateRefused, "source coverage"):
            self.step.rebuild()
        self.assertTrue(self.step.decide(plan=PLAN, swaps=swaps).release_graphs)
        self.capture(2)
        self.assertTrue(self.step.decide(plan=PLAN, swaps=swaps).release_graphs)
        self.assertIsNone(self.build_swaps(self.swap, refs=[]))

    def test_build_op_covers_exact_sites_before_plan_and_apply(self):
        x = torch.randn(2, 128, dtype=torch.bfloat16, device="cuda")
        y = torch.empty_like(x[:, :64], memory_format=torch.contiguous_format)
        op = OpSwap(op="act", communication=KernelCommunication.LOCAL)
        self.assertIsNone(self.build_swaps(op))
        op = verify_op_swap(
            op, silu_and_mul, gelu_tanh_and_mul, [((x, y), {}, lambda a, k, r: a[1])]
        )
        self.assertFalse(op.mismatches)
        swaps = self.build_swaps(op)
        g = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(g):
            get_registry().record_op("act", silu_and_mul, x, y)
        self.addCleanup(g.reset)
        foreign, _ = probe(lambda: x.neg(), communication=KernelCommunication.LOCAL)[0]
        for invalid in (
            self.build_swaps(op, self.swap),
            self.build_swaps(op, refs=[foreign]),
        ):
            self.assertIsNotNone(invalid)
            refused = self.step.decide(plan=PLAN, swaps=invalid)
            self.assertTrue(refused.release_graphs)
            self.assertIn("source coverage", refused.reasons[0])
        gp = self.step.decide(plan=PLAN, swaps=swaps)
        self.assertIs(gp.action, GraphAction.PATCH, gp.reasons)
        impls = {"act": gelu_tanh_and_mul}
        self.step.rebuild(op_impls=impls)
        g.replay()
        self.assertTrue(torch.equal(y, gelu_tanh_and_mul(x)))
        self.step.undo()
        g.replay()
        self.assertTrue(torch.equal(y, silu_and_mul(x)))
        self.step.decide(plan=PLAN, swaps=swaps)
        self.capture(2)  # Same kernel and module, but outside the recorded op.
        with self.assertRaisesRegex(GraphUpdateRefused, "source coverage"):
            self.step.rebuild(op_impls=impls)
        self.assertTrue(self.step.decide(plan=PLAN, swaps=swaps).release_graphs)

    def test_mixed_region_kernel_replay_and_undo(self):
        def launch(x, *, out):
            torch.tanh(x, out=out[0])
            out[0].neg_()

        x = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16)
        original = silu_and_mul(x).neg()
        expected = gelu_tanh_and_mul(x).tanh().neg()
        sample = silu_and_mul(x)
        launch(sample, out=(torch.empty_like(sample),))
        region = verify_region_swap(
            RegionSwap(region="neg", communication=KernelCommunication.LOCAL),
            lambda t: t.tanh().neg(),
            launch,
            [(sample,)],
        )
        self.assertFalse(region.mismatches, region.mismatches)
        reg = get_registry()
        g = torch.cuda.CUDAGraph()
        self.addCleanup(g.reset)
        with reg.scope("decode"), torch.cuda.graph(g):
            y = reg.record_region("neg", torch.neg, silu_and_mul(x))
        entry = next(e for e in reg.entries() if e.graph() is g)
        checked = rpc._verify_activations(self.step, self.swap, PARAMS)
        kernel = msgspec.structs.replace(
            checked,
            verified_launches=tuple(s[2] for s in checked.verified_activations),
            covered_kernel_paths=PLAN.kernel_paths,
            # Direct mappings must be checked even without module metadata.
            source_modules=(),
        )
        swaps = [region, kernel]
        gp = self.step.decide(plan=PLAN, swaps=swaps)
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        (node,) = (
            k.node
            for k in driver.kernel_nodes(entry.template)
            if k.func == kernel.old.func
        )
        (site,) = (s for s in entry.sites if s.op == "neg")
        with patch.object(entry, "sites", [replace(site, nodes=(node,))]):
            self.assertTrue(
                self.step.updater.plan(plan=PLAN, swaps=swaps).release_graphs
            )
            with self.assertRaisesRegex(GraphUpdateRefused, "overlapping source"):
                self.step.updater.apply(gp, op_impls={"neg": self.fail})
        stale = msgspec.structs.replace(kernel, verified_launches=())
        with self.assertRaises(GraphUpdateRefused):
            self.step.updater.apply(
                msgspec.structs.replace(gp, swaps=(stale,)), op_impls={"neg": self.fail}
            )
        g.replay()
        self.assertTrue(torch.equal(y, original))
        self.step.rebuild(op_impls={"neg": launch})
        try:
            g.replay()
            self.assertTrue(torch.equal(y, expected))
            self.assertFalse(torch.equal(y, sample.tanh().neg()))
        finally:
            self.step.undo()
        g.replay()
        self.assertTrue(torch.equal(y, original))

    def test_build_region_uses_only_its_own_module(self):
        def launch(x, *, out):
            torch.mul(x, -1, out=out[0])

        x = torch.randn(64, device="cuda")
        ref, _ = probe(lambda: x.neg(), communication=KernelCommunication.LOCAL)[0]
        region = RegionSwap(
            region="neg",
            covered_kernel_paths=PLAN.kernel_paths,
            communication=KernelCommunication.LOCAL,
        )
        self.assertIsNone(self.build_swaps(region, refs=[ref]))
        launch(x, out=(torch.empty_like(x),))
        region = verify_region_swap(region, torch.neg, launch, [(x,)])
        self.assertFalse(region.mismatches, region.mismatches)
        g = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(g):
            y = get_registry().record_region("neg", torch.neg, x)
        self.addCleanup(g.reset)
        self.assertTrue(
            self.step.decide(plan=PLAN, swaps=self.build_swaps(region)).release_graphs
        )
        gp = self.step.decide(plan=PLAN, swaps=self.build_swaps(region, refs=[ref]))
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        self.assertEqual(msgspec.convert(msgspec.to_builtins(gp), GraphPlan), gp)
        self.step.rebuild(op_impls={"neg": launch})
        g.replay()
        self.assertTrue(torch.equal(y, -x))
        self.step.undo()

    def test_finalize_pins_eager_bindings_and_checks_budget_after_release(self):
        old = KernelBuild(name="act", family="jit", path="a.so", digest="a")
        new = msgspec.structs.replace(old, path="b.so", digest="b")
        # No graph references either binding. Only the receipt protects eager undo.
        self.step.graph_plan = GraphPlan(action=GraphAction.KEEP)
        self.step.rebuild(previous_builds=[old])
        adapter = SimpleNamespace(
            family="jit",
            graph_kernels=Mock(return_value=[self.swap.new]),
            release=Mock(side_effect=lambda builds: builds),
        )
        args = dict(adapters=[adapter], active=[new], loaded={old: 10, new: 20})
        with self.assertRaises(ValueError):
            self.step.finalize(**args, keep=-1)
        with self.assertRaises(ValueError):
            self.step.finalize(**args, keep=0, max_bytes=-1)
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.step.finalize(**dict(args, loaded={new: 20}), keep=0)
        result = self.step.finalize(**args, max_builds=1, max_bytes=29)
        self.assertEqual((result.pending, result.loaded_bytes), (1, 30))
        self.assertEqual(len(result.restart_reasons), 2)
        adapter.graph_kernels.assert_not_called()
        with self.assertRaisesRegex(GraphUpdateRefused, "rollback"):
            self.step.release([self.swap.new], adapter.release)
        adapter.release.assert_not_called()
        self.assertEqual(self.step.undo().previous_builds, (old,))

        # Independently named builds aliasing the same module cannot be unloaded.
        result = self.step.finalize(**args, keep=0)
        self.assertFalse(result.released)
        adapter.release.assert_not_called()
        args.update(active=[], loaded={new: None})
        adapter.graph_kernels.return_value = []
        self.assertTrue(self.step.finalize(**args, max_bytes=20).restart_reasons)
        adapter.release.assert_not_called()
        adapter.graph_kernels.return_value = [self.swap.new]
        g, _, _ = self.capture(3)
        with patch.object(driver, "node_kind", return_value="child"):
            self.assertFalse(self.step.finalize(**args).released)
        # Sibling kernels in one module must also block release.
        self.assertFalse(self.step.finalize(**args).released)
        adapter.release.assert_not_called()
        g.reset()
        result = self.step.finalize(**args, max_builds=0, max_bytes=0)
        self.assertEqual(result.released, (new,))
        self.assertFalse(result.restart_reasons)
        adapter.release.assert_called_once_with([new])

    def test_retire_rejects_rank_history_mismatch_before_mutation(self):
        self.capture(3)
        result = rpc._swap(self.step, PARAMS)
        self.assertTrue(result["applied"])
        try:
            with patch.object(rpc, "_gather", return_value=[(1, 1, 0), (0, 0, 0)]):
                with self.assertRaisesRegex(GraphUpdateRefused, "rollback history"):
                    rpc._retire(self.step, {"keep": 0})
            self.assertEqual(self.step.pending, 1)
        finally:
            rpc._undo(self.step, {})

    def test_full_replay_and_atomic_rollback(self):
        graphs = [self.capture(rows) for rows in (2, 5)]
        checks = {
            g: ReplayCheck(
                lambda: None,
                lambda x=x: (gelu_tanh_and_mul(x).neg(),),
                (y,),
                communication=KernelCommunication.LOCAL,
            )
            for g, x, y in graphs
        }
        self.step.decide(plan=PLAN, swaps=[self.swap])
        with self.assertRaisesRegex(GraphUpdateRefused, "one replay check"):
            self.step.rebuild(replay_checks={})
        self.step.rebuild(replay_checks=checks)
        self.step.undo()
        # The replacement activation is correct; the downstream negation is missing in eager.
        g, x, y = graphs[-1]
        checks[g] = ReplayCheck(
            lambda: None,
            lambda: (gelu_tanh_and_mul(x),),
            (y,),
            communication=KernelCommunication.LOCAL,
        )
        with self.assertRaisesRegex(GraphUpdateRefused, "differs from eager"):
            self.step.rebuild(replay_checks=checks)
        self.assertEqual(self.step.retire(), 0)
        for graph, src, out in graphs:
            graph.replay()
            self.assertTrue(torch.equal(out, silu_and_mul(src).neg()))


if __name__ == "__main__":
    unittest.main()
