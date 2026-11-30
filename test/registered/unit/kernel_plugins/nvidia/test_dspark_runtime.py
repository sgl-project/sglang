"""CPU contracts for the DSpark round, capture owners, and stock fallback."""

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.kernel_plugins.nvidia import binding
from sglang.srt.kernel_plugins.nvidia import dspark_runtime_binding as mod
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, publish, reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fakes  # noqa: E402
from _fakes import FakeDSparkRuntime, Lm, server_args  # noqa: E402

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class _Worker:
    gamma = 4
    device = "cpu"

    def __getattr__(self, name):
        return f"target worker's {name}"


class TestDSparkRuntime(CustomTestCase):
    def setUp(self):
        publish(server_args(enable_nvidia_megakernel=True), role="test")
        self.addCleanup(reset_context)
        rank = get_parallel().override(tp_rank=0)
        rank.__enter__()
        self.addCleanup(rank.__exit__, None, None, None)
        gather = patch.object(binding, "_gather_tp", side_effect=lambda x, **kw: [x])
        gather.start()
        self.addCleanup(gather.stop)

    def _bind(self, *, built=None, runtime=FakeDSparkRuntime, worker=None):
        built = built or SimpleNamespace(dspark_runtime="_fakes:FakeDSparkRuntime")
        with (
            patch.object(mod, "built_megakernel", return_value=built),
            patch.object(_fakes, "FakeDSparkRuntime", runtime),
        ):
            return mod.bind_dspark_runtime(worker or _Worker(), Lm())

    def _worker(self, dispatch):
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        worker = object.__new__(DSparkWorkerV2)
        worker._hosts_draft = True
        worker._dspark_runtime = dispatch
        worker._draft_is_moe = False
        worker._observers = Mock()
        worker._verify_planner = Mock()
        worker.device = "cpu"
        return worker

    def test_only_a_build_offer_selects_the_runtime(self):
        for built in (None, SimpleNamespace(), SimpleNamespace(dspark_runtime="")):
            with (
                self.subTest(built=built),
                patch.object(mod, "built_megakernel", return_value=built),
            ):
                self.assertIsNone(mod.bind_dspark_runtime(_Worker(), Lm()))
        dispatch = self._bind()
        self.assertIsInstance(dispatch.runtime, FakeDSparkRuntime)
        self.assertEqual(dispatch.binding.pull("gamma"), 4)
        publish(server_args(enable_nvidia_megakernel=False), role="test")
        self.assertIsNone(self._bind())

    def test_unknown_undeclared_and_wrong_type_bindings_fail(self):
        with self.assertRaisesRegex(RuntimeError, "has no name"):
            mod.DSparkBinding(_Worker(), frozenset({"unknown"}))
        bound = mod.DSparkBinding(_Worker(), frozenset({"gamma", "device"}))
        with self.assertRaisesRegex(KeyError, "without declaring it"):
            bound.pull("graph_owners")
        worker = _Worker()
        worker.gamma = "4"
        with self.assertRaisesRegex(TypeError, "gamma"):
            mod.DSparkBinding(worker, frozenset({"gamma"})).pull("gamma")
        with self.assertRaises(AttributeError):
            mod.DSparkBinding(_Worker(), frozenset({"mask_token_id"})).pull(
                "mask_token_id"
            )
        for attrs in ({"bindings": {"unknown"}}, {"guards": {"unknown": True}}):
            runtime = type("UnknownDeclaration", (FakeDSparkRuntime,), attrs)
            with (
                self.subTest(attrs=attrs),
                self.assertRaisesRegex(RuntimeError, "has no"),
            ):
                self._bind(runtime=runtime)

    def test_exported_worker_members_exist(self):
        from sglang.srt.speculative.dspark_components import dspark_worker_v2

        tree = ast.parse(Path(dspark_worker_v2.__file__).read_text())
        worker = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "DSparkWorkerV2"
        )
        assigned = {
            node.attr
            for node in ast.walk(worker)
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
        }
        missing = {
            name: member.attr
            for name, member in mod.BINDINGS.items()
            if member.attr is not None
            and member.attr.split(".")[0] not in assigned
            and not hasattr(dspark_worker_v2.DSparkWorkerV2, member.attr.split(".")[0])
        }
        self.assertEqual(missing, {})

    def test_offer_and_admission_disagreement_fail_on_every_rank(self):
        for rank in (0, 1):
            with (
                self.subTest(rank=rank),
                get_parallel().override(tp_rank=rank),
                patch.object(binding, "_gather_tp", return_value=["one", "two"]),
                self.assertRaisesRegex(RuntimeError, "differ"),
            ):
                self._bind()
        dispatch = self._bind()
        for rank in (0, 1):
            for serve in (False, True):
                with (
                    self.subTest(rank=rank, serve=serve),
                    get_parallel().override(tp_rank=rank),
                    patch.object(binding, "_gather_tp", return_value=[True, False]),
                    self.assertRaisesRegex(RuntimeError, "differ"),
                ):
                    dispatch.decode_round(
                        SimpleNamespace(serve=serve),
                        on_publish=None,
                        grammar_barrier=None,
                    )
        self.assertEqual(dispatch.runtime.events, [])

    def test_decline_has_no_rng_draw_mutation_or_launch(self):
        dispatch = self._bind()
        batch = SimpleNamespace(serve=False, seq_lens=torch.tensor([7, 11]))
        rng = torch.random.get_rng_state().clone()
        seq_lens = batch.seq_lens.clone()
        publish_result, barrier = Mock(), Mock()
        with patch.object(torch.cuda, "_lazy_init") as launch:
            self.assertIsNone(
                dispatch.decode_round(
                    batch, on_publish=publish_result, grammar_barrier=barrier
                )
            )
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(seq_lens, batch.seq_lens))
        self.assertEqual(dispatch.runtime.events, [])
        launch.assert_not_called()
        publish_result.assert_not_called()
        barrier.assert_not_called()

    def test_decline_after_launch_is_a_contract_error(self):
        launches = []

        class LaunchThenDecline(FakeDSparkRuntime):
            def decode_round(self, batch, **kwargs):
                self.binding.start_round()
                launches.append("launch")
                return None

        dispatch = self._bind(runtime=LaunchThenDecline)
        with self.assertRaisesRegex(RuntimeError, "declin|None"):
            dispatch.decode_round(None, on_publish=None, grammar_barrier=None)
        self.assertEqual(launches, ["launch"])

    def test_stock_phase_call_requires_admission_but_a_pull_does_not(self):
        class StockPhase(FakeDSparkRuntime):
            bindings = FakeDSparkRuntime.bindings | {"propose"}

            def decode_round(self, batch, **kwargs):
                propose = self.binding.pull("propose")
                if batch.serve:
                    propose(batch)
                return None

        worker = _Worker()
        worker._proposer = SimpleNamespace(propose=Mock())
        dispatch = self._bind(runtime=StockPhase, worker=worker)
        self.assertIsNone(dispatch.decode_round(SimpleNamespace(serve=False)))
        worker._proposer.propose.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "declined"):
            dispatch.decode_round(SimpleNamespace(serve=True))
        worker._proposer.propose.assert_called_once()

    def test_capture_replay_commit_join_then_pure_decline(self):
        key = mod.GraphKey(1, "target_verify", 2, "static")
        dispatch = self._bind(
            built=SimpleNamespace(
                dspark_runtime="_fakes:FakeDSparkRuntime", graph_keys=(key,)
            )
        )
        runtime = dispatch.runtime
        hidden = torch.zeros(2, 4)

        def capture_stock(*, capture_decode_cuda_graph):
            self.assertTrue(capture_decode_cuda_graph)
            owner = runtime.graphs.select(key)
            self.assertEqual(owner.name, "plugin")
            self.assertIs(owner.metadata, runtime.metadata)
            owner.tail()
            runtime.graphs.captured(key, hidden)
            runtime.events.append("capture")

        dispatch.capture_draft_graphs(capture_stock, capture_decode_cuda_graph=True)
        result = GenerationBatchResult(next_token_ids=torch.tensor([3, 5]))
        batch = SimpleNamespace(
            serve=True,
            graph_key=key,
            hidden=hidden,
            result=result,
            forward_mode=ForwardMode.IDLE,
            is_extend_in_batch=False,
            spec_info=None,
        )
        worker = self._worker(dispatch)
        self.assertIs(worker.forward_batch_generation(batch), result)
        self.assertEqual(
            runtime.events, ["attach", "tail", "capture", "disarm", "commit"]
        )
        stock_result = GenerationBatchResult()
        worker._decode_idle_result = Mock(
            side_effect=lambda **kwargs: runtime.events.append("stock") or stock_result
        )
        batch.serve = False
        self.assertIs(worker.forward_batch_generation(batch), stock_result)
        worker._decode_idle_result.assert_called_once_with(on_publish=None)
        worker._observers.note_idle_decode_step.assert_called_once_with()
        dispatch.finish_previous_round()
        self.assertEqual(runtime.events.count("join"), 1)
        self.assertEqual(runtime.events.count("commit"), 1)
        self.assertEqual(runtime.events[-2:], ["join", "stock"])

    def test_prefill_and_cache_reset_join_before_stock_work(self):
        dispatch = self._bind()
        worker = self._worker(dispatch)
        runtime = dispatch.runtime
        runtime.pending = True
        result = GenerationBatchResult()
        worker._forward_prefill = Mock(
            side_effect=lambda *args: runtime.events.append("prefill") or result
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, is_extend_in_batch=False
        )
        self.assertIs(worker.forward_batch_generation(batch), result)
        self.assertEqual(runtime.events, ["join", "prefill"])
        runtime.pending = True
        worker._deferred_draft_kv = SimpleNamespace(
            disarm=lambda: runtime.events.append("stock_reset")
        )
        worker.clear_cache_pool()
        self.assertEqual(runtime.events[-3:], ["join", "reset", "stock_reset"])

    def test_dp_coordination_uses_the_same_round_dispatch(self):
        seen = []
        result = GenerationBatchResult()

        class Coordinated(FakeDSparkRuntime):
            def decode_round(self, batch, **kwargs):
                self.binding.start_round()
                seen.append(kwargs["coordination_plan"])
                return result

        worker = self._worker(self._bind(runtime=Coordinated))
        plan = object()
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        self.assertIs(
            worker._forward_dp_spec_prefill_coordination(batch, plan, None, None, None),
            result,
        )
        self.assertEqual(seen, [plan])

    def test_capture_disarms_on_failure_and_reset_joins_before_discard(self):
        dispatch = self._bind()
        with self.assertRaisesRegex(ValueError, "capture failed"):
            dispatch.capture_draft_graphs(
                Mock(side_effect=ValueError("capture failed")),
                capture_decode_cuda_graph=True,
            )
        self.assertEqual(dispatch.runtime.events, ["attach", "disarm"])
        dispatch.runtime.pending = True
        dispatch.reset_cache()
        self.assertEqual(dispatch.runtime.events[-2:], ["join", "reset"])


class TestDSparkGraphOwners(CustomTestCase):
    def setUp(self):
        self.graphs = mod.GraphOwnerRegistry()
        self.key = mod.GraphKey(1, "target_verify", 2, "static")
        self.metadata = mod.GraphMetadataPhaseAdapter()
        self.owner = mod.GraphOwner("plugin", Mock(), self.metadata)
        self.hidden = torch.zeros(2, 4)

    def _capture(self):
        self.graphs.register(self.key, self.owner)
        self.assertIs(self.graphs.select(self.key), self.owner)
        self.graphs.captured(self.key, self.hidden)
        self.graphs.active_owner = "plugin"

    def test_each_key_selects_one_tail_and_one_metadata_owner(self):
        self.graphs.register(self.key, self.owner)
        with self.assertRaisesRegex(RuntimeError, "owner|register"):
            self.graphs.register(self.key, self.owner)
        self.assertIs(self.graphs.select(self.key), self.owner)
        with self.assertRaisesRegex(RuntimeError, "owner|select|captur|register"):
            self.graphs.register(
                self.key, mod.GraphOwner("other", Mock(), self.metadata)
            )
        other = mod.GraphKey(2, "target_verify", 2, "static")
        stock_tail = Mock()
        selected = self.graphs.select(
            other, stock_tail=stock_tail, stock_metadata=self.metadata
        )
        self.assertEqual(selected.name, "stock")
        self.assertIs(selected.tail, stock_tail)
        self.assertIs(selected.metadata, self.metadata)

    def test_factory_selects_once_and_falls_back_per_key(self):
        stock_tail = Mock()
        factory = Mock(side_effect=lambda key: self.owner if key.key == 2 else None)
        self.graphs.set_stock_tail("target_verify", stock_tail)
        self.graphs.set_owner_factory("target_verify", factory)
        self.assertIs(self.graphs.select(self.key), self.owner)
        self.assertIs(self.graphs.select(self.key), self.owner)
        factory.assert_called_once_with(self.key)
        stock_key = mod.GraphKey(1, "target_verify", 4, "static")
        owner = self.graphs.select(stock_key)
        self.assertEqual(owner.name, "stock")
        self.assertIs(owner.tail, stock_tail)
        with self.assertRaises(RuntimeError):
            self.graphs.set_owner_factory("target_verify", lambda key: self.owner)

    def test_owner_disagreement_fails_before_capture_on_every_rank(self):
        for rank in (0, 1):
            graphs = mod.GraphOwnerRegistry(agree=binding.megakernel_agree)
            owner = mod.GraphOwner(
                "plugin" if rank == 0 else "stock", Mock(), self.metadata
            )
            graphs.register(self.key, owner)
            with (
                self.subTest(rank=rank),
                patch.object(
                    binding,
                    "_gather_tp",
                    return_value=[
                        ("target_verify", 2, "static", "plugin"),
                        ("target_verify", 2, "static", "stock"),
                    ],
                ),
                self.assertRaisesRegex(RuntimeError, "graph owner.*differ"),
            ):
                graphs.select(self.key)
            owner.tail.assert_not_called()

    def test_graph_owner_types_are_checked(self):
        for owner in (
            object(),
            mod.GraphOwner("plugin", "tail", self.metadata),
            mod.GraphOwner("plugin", None, object()),
        ):
            with self.subTest(owner=owner), self.assertRaises(TypeError):
                self.graphs.register(self.key, owner)

    def test_replay_matches_runner_variant_hidden_and_owner(self):
        self._capture()
        self.assertIs(self.graphs.replay(self.key, self.hidden), self.owner)
        for key, hidden, owner in (
            (mod.GraphKey(2, "target_verify", 2, "static"), self.hidden, "plugin"),
            (mod.GraphKey(1, "target_verify", 2, "compact"), self.hidden, "plugin"),
            (self.key, self.hidden.clone(), "plugin"),
            (self.key, self.hidden, "stock"),
        ):
            with self.subTest(key=key, owner=owner), self.assertRaises(RuntimeError):
                self.graphs.replay(key, hidden, owner=owner)

    def test_commit_once_per_round_requires_a_matching_replay(self):
        self._capture()
        commit = Mock(return_value="committed")
        with self.assertRaises(RuntimeError):
            self.graphs.commit(self.key, self.hidden, commit)
        self.graphs.replay(self.key, self.hidden)
        self.assertEqual(self.graphs.commit(self.key, self.hidden, commit), "committed")
        with self.assertRaises(RuntimeError):
            self.graphs.commit(self.key, self.hidden, commit)
        commit.assert_called_once_with()
        self.graphs.begin_round()
        self.graphs.active_owner = "plugin"
        self.graphs.replay(self.key, self.hidden)
        self.graphs.commit(self.key, self.hidden, commit)
        self.assertEqual(commit.call_count, 2)

    def test_same_size_variants_have_distinct_hidden_and_commit_ledgers(self):
        self._capture()
        other = mod.GraphKey(1, "target_verify", 2, "compact")
        other_hidden = self.hidden.clone()
        self.graphs.register(other, self.owner)
        self.graphs.select(other)
        self.graphs.captured(other, other_hidden)
        commit = Mock()
        for key, hidden in ((self.key, self.hidden), (other, other_hidden)):
            self.graphs.replay(key, hidden)
            self.graphs.commit(key, hidden, commit)
        self.assertEqual(commit.call_count, 2)
        with self.assertRaises(RuntimeError):
            self.graphs.replay(self.key, other_hidden)

    def test_reset_clears_round_state_and_resets_shared_adapter_once(self):
        self.metadata.reset = Mock()
        self._capture()
        other = mod.GraphKey(1, "target_verify", 4)
        self.graphs.register(other, self.owner)
        self.graphs.select(other)
        self.graphs.captured(other, torch.zeros(4, 4))
        self.graphs.replay(self.key, self.hidden)
        self.graphs.commit(self.key, self.hidden, Mock())
        self.graphs.reset()
        self.metadata.reset.assert_called_once_with()
        self.assertFalse(self.graphs.can_replay(self.key))
        self.assertTrue(self.graphs.can_replay(self.key, owner="plugin"))
        with self.assertRaises(RuntimeError):
            self.graphs.commit(self.key, self.hidden, Mock())

    def test_default_metadata_adapter_runs_each_stock_phase_once(self):
        backend, batch, installed = object(), object(), []
        phase = mod.GraphMetadataPhase(self.key, backend, batch, installed.append)
        events = []
        for name in ("capture", "record", "post_warmup", "replay_prepare"):
            callback = Mock(side_effect=lambda: events.append(name) or name)
            self.assertEqual(getattr(self.metadata, name)(phase, callback), name)
            callback.assert_called_once_with()
        self.assertEqual(events, ["capture", "record", "post_warmup", "replay_prepare"])
        self.assertEqual(installed, [])


if __name__ == "__main__":
    unittest.main()
